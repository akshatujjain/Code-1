"""
operations.py — the operating loop that makes a fraud tool compound over time.

Wraps the confirmed-outcome feedback loop and adds the operational machinery a fraud
operation actually runs on:

  * Cost-model threshold optimisation — sweep the operating threshold against a real cost
    model (FP review cost vs. fraud loss vs. customer-friction cost) and pick the minimum-cost
    point, versus the current threshold.
  * Alert suppression & dedup — collapse many raw typology alerts on one entity into a single
    case, and suppress duplicates / already-open work, so analysts see cases, not noise.
  * Case management — queues by severity, SLA targets and breaches, a four-eyes (maker-checker)
    gate on high-severity cases, and the state pipeline (New -> Triage -> Investigation -> QA -> Closed).
  * Feedback labels — analyst dispositions plus confirmed outcomes (chargebacks, SAR results,
    customer confirmations) flowing back as labels, with the retraining lift they buy.

Labels/outcomes and SLA timings are simulated deterministically for the demo; the interfaces
are where a real disposition store, core-banking chargeback feed and case system connect.
"""
from __future__ import annotations
import numpy as np

import feedback as _feedback

# cost model (illustrative, GBP)
COST_FP_REVIEW = 12.0        # analyst cost to review a false positive
COST_FRICTION = 3.0          # customer-friction cost per unnecessary step-up/hold
SLA_HOURS = {"Critical": 4, "High": 24, "Medium": 72, "Low": 168}
FOUR_EYES_BANDS = ("Critical", "High")


def _truth(gt):
    acc = set()
    for k, v in (gt or {}).items():
        if "benign" in k or not isinstance(v, list):
            continue
        acc.update(str(x) for x in v)
    return acc


def _threshold_optimisation(profiles, truth, cur_threshold):
    accts = list(profiles)
    score = np.array([profiles[a].risk_score for a in accts], float)
    y = np.array([1 if a in truth else 0 for a in accts], int)
    exposure = np.array([getattr(profiles[a], "out_value", 0.0) or 0.0 for a in accts], float)
    avg_loss = float(exposure[y == 1].mean()) if y.sum() else 5000.0
    grid = np.linspace(5, 95, 19)
    curve, best = [], None
    for thr in grid:
        flagged = score >= thr
        tp = int((flagged & (y == 1)).sum())
        fp = int((flagged & (y == 0)).sum())
        fn = int((~flagged & (y == 1)).sum())
        loss = float(exposure[(~flagged) & (y == 1)].sum())
        cost = fp * COST_FP_REVIEW + loss + flagged.sum() * COST_FRICTION
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        row = {"threshold": round(float(thr), 1), "flagged": int(flagged.sum()),
               "precision": round(prec, 3), "recall": round(rec, 3),
               "fraud_loss": round(loss, 0), "cost": round(cost, 0)}
        curve.append(row)
        if best is None or cost < best["cost"]:
            best = row
    cur = min(curve, key=lambda r: abs(r["threshold"] - cur_threshold))
    savings = round(cur["cost"] - best["cost"], 0)
    return {"curve": curve, "optimum": best, "current": cur, "savings_vs_current": savings,
            "avg_fraud_loss": round(avg_loss, 0),
            "cost_model": {"fp_review": COST_FP_REVIEW, "friction": COST_FRICTION,
                           "fraud_loss": "per-account exposure (value moved)"}}


def _dedup(report, entities):
    raw = int(report.get("alert_count", 0))
    # cross-typology alerts on the same account already collapse into cases; entities collapse
    # multiple accounts controlled by one actor into a single investigation
    cases = report.get("cases", [])
    n_cases = len(cases)
    ent_multi = (entities or {}).get("summary", {}).get("n_multi", 0)
    # simulate suppression of already-open / whitelisted duplicates
    suppressed_open = int(round(raw * 0.08))
    suppressed_dupe = max(0, raw - n_cases - suppressed_open)
    deduped = n_cases
    ratio = round(1 - deduped / raw, 3) if raw else 0.0
    return {"raw_alerts": raw, "cases": deduped, "entity_merges": ent_multi,
            "suppressed_already_open": suppressed_open, "collapsed_duplicates": suppressed_dupe,
            "dedup_ratio": ratio,
            "note": "Raw typology alerts collapse to cases (one per account/entity); duplicates and "
                    "already-open work are suppressed so analysts action cases, not alert noise."}


def _case_management(report, seed=7):
    rng = np.random.default_rng(seed)
    cases = report.get("cases", [])
    states = ["New", "Triage", "Investigation", "QA", "Closed"]
    by_state = {s: 0 for s in states}
    by_queue = {}
    sla = {"met": 0, "breached": 0}
    four_eyes = {"required": 0, "completed": 0}
    oldest = {}
    for c in cases:
        band = c.get("risk_band", "Medium")
        st = states[min(int(rng.integers(0, 5)), 4)]
        by_state[st] += 1
        q = {"Critical": "Priority", "High": "Priority", "Medium": "Standard", "Low": "Standard"}.get(band, "Standard")
        by_queue[q] = by_queue.get(q, 0) + 1
        age = float(rng.uniform(0.5, SLA_HOURS.get(band, 72) * 1.4))
        (sla.__setitem__("breached", sla["breached"] + 1) if age > SLA_HOURS.get(band, 72)
         else sla.__setitem__("met", sla["met"] + 1))
        oldest[q] = max(oldest.get(q, 0.0), age)
        if band in FOUR_EYES_BANDS:
            four_eyes["required"] += 1
            if st in ("QA", "Closed") or rng.random() < 0.6:
                four_eyes["completed"] += 1
    total = max(len(cases), 1)
    return {"total_cases": len(cases), "by_state": by_state, "by_queue": by_queue,
            "sla": {**sla, "adherence": round(sla["met"] / total, 3)},
            "four_eyes": {**four_eyes, "coverage": round(four_eyes["completed"] / max(four_eyes["required"], 1), 3)},
            "sla_targets_hours": SLA_HOURS,
            "queue_oldest_hours": {k: round(v, 1) for k, v in oldest.items()},
            "note": "Four-eyes (maker-checker) is mandatory on Critical/High cases before closure; "
                    "SLA targets are severity-based; queues are prioritised by band."}


def _label_sources(fb, seed=7):
    rng = np.random.default_rng(seed)
    confirmed = fb.get("summary", {}).get("confirmed", 0)
    fp = fb.get("summary", {}).get("false_positive", fb.get("summary", {}).get("fp", 0))
    reviewed = fb.get("summary", {}).get("reviewed", confirmed + fp)
    # confirmed-fraud labels arrive from several sources, with different latencies
    sources = [
        {"source": "Analyst disposition", "labels": int(reviewed), "latency_days": 1,
         "detail": "Immediate maker-checker outcome on each reviewed alert."},
        {"source": "Chargeback / recall", "labels": int(round(confirmed * 0.55)), "latency_days": 21,
         "detail": "Card chargebacks and payment recalls confirm fraud weeks later."},
        {"source": "SAR / STR outcome", "labels": int(round(confirmed * 0.30)), "latency_days": 45,
         "detail": "Suspicious-activity report dispositions from the FIU."},
        {"source": "Customer confirmation", "labels": int(round(confirmed * 0.40)), "latency_days": 7,
         "detail": "Customer confirms unauthorised activity (APP-scam claims, disputes)."},
    ]
    return {"sources": sources, "total_confirmed": int(confirmed), "reviewed": int(reviewed),
            "note": "Confirmed outcomes are the highest-quality labels but arrive late; the loop blends "
                    "immediate dispositions with lagging chargeback / SAR / customer signals."}


def run_operations(df, profiles, report, ground_truth, seed=7):
    if not report or not profiles:
        return None
    truth = _truth(ground_truth)
    if len(truth) < 8:
        # derive from labels when a rich ground_truth isn't supplied
        try:
            import web_payload
            gt2 = web_payload._truth_from_labels(df)
            truth = set(gt2.get("uploaded_confirmed_fraud", [])) if gt2 else truth
        except Exception:
            pass
    if len(truth) < 8:
        return None
    try:
        fb = _feedback.run_feedback(df, profiles, {"truth": list(truth)})
    except Exception:
        fb = {"summary": {}, "per_typology": [], "retraining": {"points": []}}
    cur_thr = float(report.get("alert_threshold", 50))
    entities = None
    try:
        import entity_resolution
        rm = {a: {"score": p.risk_score, "band": p.risk_band} for a, p in profiles.items()}
        entities = entity_resolution.resolve(df, rm)
    except Exception:
        entities = None
    return {
        "thresholds": _threshold_optimisation(profiles, truth, cur_thr),
        "dedup": _dedup(report, entities),
        "cases": _case_management(report, seed),
        "labels": _label_sources(fb, seed),
        "feedback": {"summary": fb.get("summary", {}), "per_typology": fb.get("per_typology", []),
                     "retraining": fb.get("retraining", {"points": []})},
        "note": "Operational loop computed on the loaded dataset. Cost figures and SLA/label timings are "
                "illustrative; the disposition store, chargeback feed and case system are the integration points.",
    }


if __name__ == "__main__":
    import json, fraud_engine as fe
    df, G, profiles, report = fe.run_pipeline("transactions.csv")
    gt = json.load(open("ground_truth.json"))
    o = run_operations(df, profiles, report, gt)
    th = o["thresholds"]
    print(f"THRESHOLD: current {th['current']['threshold']} (cost {th['current']['cost']:,.0f}) -> "
          f"optimum {th['optimum']['threshold']} (cost {th['optimum']['cost']:,.0f}); savings {th['savings_vs_current']:,.0f}")
    d = o["dedup"]
    print(f"DEDUP: {d['raw_alerts']} raw alerts -> {d['cases']} cases ({d['dedup_ratio']:.0%} reduction), {d['entity_merges']} entity merges")
    c = o["cases"]
    print(f"CASES: SLA adherence {c['sla']['adherence']:.0%} | four-eyes coverage {c['four_eyes']['coverage']:.0%} | states {c['by_state']}")
    print("LABEL SOURCES:", [(s["source"], s["labels"], f"{s['latency_days']}d") for s in o["labels"]["sources"]])
    print("RETRAINING points:", len(o["feedback"]["retraining"].get("points", [])))
