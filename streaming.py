"""
streaming.py — the low-latency streaming path for the Accenture Payments Fraud Agent.

Production shape: Kafka topics (partitioned by account) -> a Flink job that keeps per-account
state and derives features -> a low-latency online feature store -> a stateless scoring API
behind a load balancer -> a decision sink (payment rail / case management). This sandbox
has no Kafka/Flink/Redis, so this module is a *working in-process reference* of that path:

  * FeatureServer  — the online feature store: O(1) per-transaction updates, point-in-time
                     serving of the same windowed features the batch store computes.
  * StreamProcessor — the Flink-style keyed stream job: for each event it serves features
                     *as of* that moment, scores it (realtime decisioning), emits a decision,
                     then folds the event into state. Order (score-then-update) preserves
                     point-in-time correctness — no label/feature leakage.
  * StreamSource / StreamSink — pluggable I/O. InMemory implementations run here; Kafka
                     adapters (KafkaSource / KafkaSink) show the exact wiring and activate
                     when confluent-kafka is installed.

`demo()` replays a feed through the pipeline and measures real throughput and latency. The
architecture notes (horizontal scale, HA) are described for the target deployment; the
numbers here are measured on this machine, single process.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
import realtime


class FeatureServer:
    """Online feature store: incremental per-account state, point-in-time serving."""

    def __init__(self):
        self.acct = {}

    def _blank(self):
        return {"amts": [], "payees": set(), "last_in": 0.0, "n": 0}

    def serve(self, acct):
        s = self.acct.get(acct)
        if not s or not s["amts"]:
            return {"median": 0.0, "payees": set(), "last_in": s["last_in"] if s else 0.0, "n": 0}
        return {"median": float(np.median(s["amts"])), "payees": s["payees"],
                "last_in": s["last_in"], "n": s["n"]}

    def update(self, txn):
        a = str(txn["sender_acct"])
        s = self.acct.setdefault(a, self._blank())
        s["amts"].append(float(txn["value"]))
        if len(s["amts"]) > 200:
            s["amts"] = s["amts"][-200:]
        s["payees"].add(str(txn["recipient_acct"]))
        s["n"] += 1
        d = str(txn["recipient_acct"])
        self.acct.setdefault(d, self._blank())["last_in"] = float(txn["value"])

    def size(self):
        return len(self.acct)


class InMemorySource:
    def __init__(self, txns):
        self._txns = txns

    def __iter__(self):
        return iter(self._txns)


class InMemorySink:
    def __init__(self):
        self.decisions = []

    def emit(self, event, decision):
        self.decisions.append((event, decision))


class KafkaSource:
    """Adapter interface for a Kafka topic (activates with confluent-kafka installed)."""

    def __init__(self, topic, bootstrap_servers, group_id="apf-scorer"):
        from confluent_kafka import Consumer   # raises if not installed
        self.topic = topic
        self._c = Consumer({"bootstrap.servers": bootstrap_servers, "group.id": group_id,
                            "auto.offset.reset": "latest"})
        self._c.subscribe([topic])

    def __iter__(self):
        import json
        while True:
            msg = self._c.poll(1.0)
            if msg is None or msg.error():
                continue
            yield json.loads(msg.value())


class KafkaSink:
    """Adapter interface for emitting decisions to a Kafka topic."""

    def __init__(self, topic, bootstrap_servers):
        from confluent_kafka import Producer   # raises if not installed
        self.topic = topic
        self._p = Producer({"bootstrap.servers": bootstrap_servers})

    def emit(self, event, decision):
        import json
        self._p.produce(self.topic, json.dumps({"txn": event, "decision": decision}).encode())


class StreamProcessor:
    """Flink-style keyed job: serve features as-of the event, score, emit, then fold in."""

    def __init__(self, feature_server=None, scorer=None):
        self.fs = feature_server or FeatureServer()
        self.scorer = scorer or realtime.score_transaction

    def process(self, event):
        acct = str(event.get("sender_acct", ""))
        ctx = {acct: self.fs.serve(acct)}          # point-in-time features
        decision = self.scorer(event, ctx)         # score before updating state
        self.fs.update(event)                      # fold the event into state
        return decision

    def run(self, source, sink):
        latencies = []
        for event in source:
            t0 = time.perf_counter()
            decision = self.process(event)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            sink.emit(event, decision)
        return np.array(latencies)


def _events_from_df(df):
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values("ts")
    for c, d in (("channel", "TRANSFER"), ("device_new", 0), ("cross_border", 0)):
        if c not in df.columns:
            df[c] = d
    ev = []
    for r in df.itertuples(index=False):
        ev.append({"sender_acct": str(r.sender_acct), "recipient_acct": str(r.recipient_acct),
                   "value": float(r.value), "channel": r.channel,
                   "device_new": int(r.device_new), "cross_border": int(r.cross_border)})
    return ev


def demo(df, max_events=4000):
    """Replay the feed through the streaming pipeline and measure throughput + latency."""
    events = _events_from_df(df)[:max_events]
    sp = StreamProcessor()
    src, sink = InMemorySource(events), InMemorySink()
    t0 = time.perf_counter()
    lat = sp.run(src, sink)
    elapsed = time.perf_counter() - t0
    from collections import Counter
    actions = Counter(d["action"] for _, d in sink.decisions)
    return {
        "events": len(events),
        "throughput_tps": round(len(events) / elapsed, 0) if elapsed > 0 else 0,
        "latency": {"p50": round(float(np.percentile(lat, 50)), 4),
                    "p95": round(float(np.percentile(lat, 95)), 4),
                    "p99": round(float(np.percentile(lat, 99)), 4)},
        "decisions": {k: int(actions.get(k, 0)) for k in ("APPROVE", "STEP_UP", "HOLD", "DECLINE")},
        "accounts_tracked": sp.fs.size(),
        "note": "Measured single-process on this machine. In production the stream is partitioned "
                "across Kafka topics and Flink task slots, the feature store is a replicated "
                "low-latency KV layer, and stateless scorers scale horizontally behind a load balancer.",
    }


# deployment metadata surfaced in the Platform view (target architecture, not this sandbox)
ARCHITECTURE = [
    {"stage": "Ingest", "tech": "Kafka", "detail": "Transactions published to partitioned topics (keyed by account) with replication factor 3."},
    {"stage": "Stream processing", "tech": "Flink", "detail": "Keyed stateful job derives windowed features and applies the decisioning contract; checkpointed state."},
    {"stage": "Feature serving", "tech": "Online store (Redis-class)", "detail": "Point-in-time features served in single-digit ms; replicated and sharded by account."},
    {"stage": "Scoring API", "tech": "Stateless service", "detail": "REST/gRPC scorers behind a load balancer; the rules + calibrated models are the same artifacts as the batch path."},
    {"stage": "Decision sink", "tech": "Kafka / case mgmt", "detail": "APPROVE / STEP_UP / HOLD / DECLINE emitted inline to the rail and to the case queue."},
]
SCALE = [
    "Partition Kafka topics by account key; add partitions and Flink task slots to scale ingest linearly.",
    "Scorers are stateless — scale horizontally under a load balancer; no sticky sessions.",
    "The feature store is sharded by account and read-replicated for hot keys.",
    "Batch (this engine) and stream share one feature definition and one model artifact — no train/serve skew.",
]
HA = [
    "Multi-AZ deployment; Kafka replication factor 3 with min-in-sync-replicas 2.",
    "Flink checkpointing + savepoints for exactly-once state recovery.",
    "Feature-store replication with automatic failover; scorers behind health-checked load balancing.",
    "Graceful degradation: if a model member is unavailable the scorer falls back to the rules + interpretable floor.",
]
API = [
    {"method": "POST", "path": "/api/score", "detail": "Score a single transaction; returns score, band, action, reason codes, latency."},
    {"method": "POST", "path": "/api/score/batch", "detail": "Score a batch of transactions in one call."},
    {"method": "POST", "path": "/api/disposition", "detail": "Record an analyst outcome (feeds the retraining loop)."},
    {"method": "GET", "path": "/health", "detail": "Liveness probe."},
    {"method": "GET", "path": "/ready", "detail": "Readiness probe (models + feature store loaded)."},
]


if __name__ == "__main__":
    import fraud_engine as fe
    df = fe.load_transactions("transactions.csv")
    r = demo(df)
    print(f"streamed {r['events']} events | throughput {r['throughput_tps']:,.0f} txn/s | "
          f"latency p50 {r['latency']['p50']}ms p95 {r['latency']['p95']}ms p99 {r['latency']['p99']}ms")
    print("decisions:", r["decisions"], "| accounts tracked:", r["accounts_tracked"])
