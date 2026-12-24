"""
realtime.py — inline, per-transaction scoring and decisioning for the Agent.

The batch pipeline profiles a whole portfolio; card and instant-payment rails
(FedNow / RTP / UPI / PIX) need a decision on a *single* transaction in milliseconds,
inline, before it settles. This module is that path: a fast, deterministic scorer that
reads the acting account's context from a lightweight in-memory feature state and returns
a score, reason codes and a decision under an explicit contract:

    APPROVE   score < 25          let it through
    STEP_UP   25 - 45             challenge (3-D Secure / OTP / out-of-band confirmation)
    HOLD      45 - 70             delay settlement, queue for review
    DECLINE   score >= 70         block
    plus hard overrides (e.g. an account-takeover card signature declines outright).

It is intentionally the deterministic layer; the calibrated model score attaches through
the same interface as an additional signal. Latency is measured so the sub-100ms claim is
demonstrated, not asserted. In production the state store is a low-latency key-value layer
updated by the stream; here it is built once from the loaded ledger.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd

CARD_FLOOR = 200.0
STR_LO, STR_HI = 49500.0, 55000.0
ACTIONS = [
    {"band": "Low", "range": "< 25", "action": "APPROVE", "meaning": "Let the payment through."},
    {"band": "Medium", "range": "25 – 45", "action": "STEP_UP", "meaning": "Challenge: 3-D Secure / OTP / out-of-band confirmation."},
    {"band": "High", "range": "45 – 70", "action": "HOLD", "meaning": "Delay settlement and queue for analyst review."},
    {"band": "Critical", "range": "\u2265 70", "action": "DECLINE", "meaning": "Block the payment."},
]


def build_state(df: pd.DataFrame):
    """Per-account context the online scorer reads at decision time."""
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    for c, d in (("channel", "TRANSFER"), ("device_new", 0), ("cross_border", 0)):
        if c not in df.columns:
            df[c] = d
    st = {}
    for r in df.itertuples(index=False):
        s, dd = str(r.sender_acct), str(r.recipient_acct)
        a = st.setdefault(s, {"amts": [], "payees": set(), "night": 0, "n": 0,
                              "in_sum": 0.0, "last_in": 0.0})
        a["amts"].append(float(r.value)); a["payees"].add(dd); a["n"] += 1
        if r.ts.hour < 6 or r.ts.hour >= 22:
            a["night"] += 1
        b = st.setdefault(dd, {"amts": [], "payees": set(), "night": 0, "n": 0,
                               "in_sum": 0.0, "last_in": 0.0})
        b["in_sum"] += float(r.value); b["last_in"] = float(r.value)
    for a in st.values():
        a["median"] = float(np.median(a["amts"])) if a["amts"] else 0.0
    return st


def score_transaction(txn: dict, state: dict):
    """Return {score, band, action, reasons, latency_ms} for one transaction."""
    t0 = time.perf_counter()
    acct = str(txn.get("sender_acct", ""))
    recip = str(txn.get("recipient_acct", ""))
    val = float(txn.get("value", 0.0))
    chan = txn.get("channel", "TRANSFER")
    dev_new = int(txn.get("device_new", 0))
    xborder = int(txn.get("cross_border", 0))
    ctx = state.get(acct, {"amts": [], "payees": set(), "median": 0.0, "n": 0, "in_sum": 0.0, "last_in": 0.0})
    med = ctx.get("median", 0.0)

    score = 0.0
    reasons = []
    hard_decline = False
    if chan == "CARD" and dev_new and xborder and val >= CARD_FLOOR:
        score += 55; hard_decline = True
        reasons.append("Card authorisation from a new device, cross-border \u2014 takeover signature")
    if med > 0 and val >= 6 * med and val >= 5000:
        score += 30
        reasons.append(f"Amount {val/med:.0f}\u00d7 the account's baseline")
    new_payee = bool(recip) and recip not in ctx.get("payees", set())
    if new_payee and val >= 20000:
        score += 35
        reasons.append("Large payment to a first-time payee")
    elif new_payee and val >= 3000:
        score += 10
        reasons.append("Payment to a first-time payee")
    if STR_LO <= val < STR_HI:
        score += 25
        reasons.append("Amount just below the reporting threshold")
    if chan == "ACH" and ctx.get("last_in", 0) > 0 and val >= 0.85 * ctx["last_in"] and val >= 3000:
        score += 30
        reasons.append("ACH forwarding most of a just-received credit")
    if val >= 10000 and val % 1000 == 0:
        score += 6
        reasons.append("Large round-number amount")

    score = min(score, 100.0)
    if hard_decline or score >= 70:
        action, band = "DECLINE", "Critical"
    elif score >= 45:
        action, band = "HOLD", "High"
    elif score >= 25:
        action, band = "STEP_UP", "Medium"
    else:
        action, band = "APPROVE", "Low"
    lat = (time.perf_counter() - t0) * 1000.0
    return {"score": round(score, 1), "band": band, "action": action,
            "reasons": reasons[:3], "latency_ms": round(lat, 4)}


def demo(df: pd.DataFrame, n_latency=800):
    """Score illustrative transactions across the decision tiers and measure latency."""
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    for c, d in (("channel", "TRANSFER"), ("device_new", 0), ("cross_border", 0)):
        if c not in df.columns:
            df[c] = d
    state = build_state(df)

    # illustrative transactions with explicit context, chosen to demonstrate the contract
    spec = [
        ("Account takeover \u2014 card, new device, abroad",
         {"value": 920, "channel": "CARD", "device_new": 1, "cross_border": 1, "recipient_acct": "MERCH"},
         {"median": 70.0, "payees": {"MERCH"}, "last_in": 0.0}),
        ("APP scam \u2014 large payment to a new payee",
         {"value": 42000, "channel": "TRANSFER", "recipient_acct": "NEW_BEN"},
         {"median": 850.0, "payees": {"UTILITY", "LANDLORD"}, "last_in": 0.0}),
        ("Structuring \u2014 just below the threshold",
         {"value": 52400, "channel": "TRANSFER", "recipient_acct": "HUB"},
         {"median": 24000.0, "payees": {"HUB"}, "last_in": 0.0}),
        ("ACH \u2014 receive and forward",
         {"value": 9400, "channel": "ACH", "recipient_acct": "NEW_2"},
         {"median": 9000.0, "payees": {"PAYROLL"}, "last_in": 10000.0}),
        ("Everyday card purchase",
         {"value": 58, "channel": "CARD", "recipient_acct": "SHOP"},
         {"median": 60.0, "payees": {"SHOP", "CAFE"}, "last_in": 0.0}),
        ("Routine transfer to a known payee",
         {"value": 2600, "channel": "TRANSFER", "recipient_acct": "LANDLORD"},
         {"median": 2600.0, "payees": {"LANDLORD"}, "last_in": 0.0}),
    ]
    examples = []
    for i, (label, txn, ctx) in enumerate(spec):
        acct = f"__EX{i}"
        state[acct] = {"amts": [ctx["median"]], "payees": ctx["payees"], "median": ctx["median"],
                       "n": 5, "in_sum": ctx["last_in"], "last_in": ctx["last_in"]}
        t = dict(txn); t["sender_acct"] = acct
        res = score_transaction(t, state)
        examples.append({"label": label, "amount": float(txn["value"]),
                         "channel": txn["channel"], **res})

    sample = df.sample(min(n_latency, len(df)), random_state=7)
    lats = []
    for r in sample.itertuples(index=False):
        t = {"sender_acct": r.sender_acct, "recipient_acct": r.recipient_acct,
             "value": float(r.value), "channel": r.channel,
             "device_new": int(r.device_new), "cross_border": int(r.cross_border)}
        lats.append(score_transaction(t, state)["latency_ms"])
    lats = np.array(lats)
    latency = {"p50": round(float(np.percentile(lats, 50)), 4),
               "p95": round(float(np.percentile(lats, 95)), 4),
               "p99": round(float(np.percentile(lats, 99)), 4),
               "n": int(len(lats))}
    return {"contract": ACTIONS, "examples": examples, "latency": latency,
            "note": "Deterministic real-time layer; the calibrated model score attaches as an "
                    "additional signal. Latency is measured on this machine over a live sample."}


if __name__ == "__main__":
    import fraud_engine as fe
    df = fe.load_transactions("transactions.csv")
    r = demo(df)
    print(f"latency  p50 {r['latency']['p50']}ms  p95 {r['latency']['p95']}ms  p99 {r['latency']['p99']}ms  (n={r['latency']['n']})")
    print(f"\n{'transaction':34s} {'amount':>10s}  {'score':>5s}  {'action':8s}  reason")
    for e in r["examples"]:
        print(f"  {e['label']:32s} {e['amount']:10.0f}  {e['score']:5.0f}  {e['action']:8s}  {e['reasons'][0] if e['reasons'] else '\u2014'}")
