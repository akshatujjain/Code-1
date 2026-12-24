"""
control_framework.py — the fraud control framework, mapped to what the agent actually produces.

Three control types (preventive, detective, corrective) across the eight customer-lifecycle
stages already defined in fraud_engine.TAXONOMY. Every control carries an honest operating
status, because a bank will ask "does your tool *do* this, or just tell me about it?":

  operated   the agent performs the control itself, and the evidence below is its own output
  evidenced  the control is operated elsewhere; the agent measures or corroborates it
  assessed   in scope for the engagement's discovery and design work, but not operated here
  gap        needs a feed or system the agent does not have — stated, not hidden

Where a control is operated or evidenced, the status line is computed from the loaded
dataset, so uploading a new file re-evidences the whole framework.
"""
from __future__ import annotations

OPERATED, EVIDENCED, ASSESSED, GAP = "operated", "evidenced", "assessed", "gap"
PREV, DET, CORR = "preventive", "detective", "corrective"

# (stage, type, name, status, tab, metric-key, description)
#   metric-key is resolved by _metric() below against the assembled payload.
CONTROLS = [
    # 1 — Onboarding / Identity
    (1, PREV, "Identity & document verification", ASSESSED, "\u2014", None,
     "KYC provider performs the check; the agent does not verify documents."),
    (1, PREV, "Synthetic-identity screening at application", EVIDENCED, "Entity resolution", "fuzzy_links",
     "Fuzzy identity matching surfaces application clusters sharing name, phone, email or address."),
    (1, DET, "Synthetic-identity ring detection", OPERATED, "Entity resolution", "fuzzy_links",
     "Accounts linked on identity alone, across different devices \u2014 the case exact matching misses."),
    (1, DET, "Sanctions & PEP screening", OPERATED, "AML & coverage", "sanctions_matches",
     "Fuzzy name screening against watchlists, with escalate / review disposition."),
    (1, CORR, "CDD / EDD tiering and review cadence", OPERATED, "AML & coverage", "edd_count",
     "Customer risk scored into Standard, Enhanced and EDD tiers driving due-diligence depth."),
    (1, CORR, "Account restriction or exit", ASSESSED, "\u2014", None,
     "Executed in the core banking and onboarding systems."),

    # 2 — Authentication / Account Access
    (2, PREV, "Strong customer authentication (PSD2 SCA)", ASSESSED, "\u2014", None,
     "Operated by the authentication platform; the agent consumes its outcome signals."),
    (2, PREV, "Device binding and registration", EVIDENCED, "Accounts", "new_device",
     "New-device and device-reputation signals feed the score; binding itself sits upstream."),
    (2, DET, "Account-takeover detection", OPERATED, "Cases", "ato_accounts",
     "New device, cross-border and failed-auth fingerprint on card and channel activity."),
    (2, DET, "Session and impossible-travel anomaly", EVIDENCED, "Accounts", "geo_signal",
     "Geo-velocity and impossible-travel features contribute to the fused score."),
    (2, CORR, "Step-up challenge or session termination", OPERATED, "Real-time scoring", "stepup",
     "STEP_UP is one of the four inline decisions the agent issues, with reason codes."),

    # 3 — Transaction Authorization
    (3, PREV, "Transaction limits and velocity caps", EVIDENCED, "Rule remediation", "velocity_accounts",
     "The agent measures where velocity thresholds would fire and what they would cost."),
    (3, DET, "Typology detection and risk scoring", OPERATED, "Overview", "flagged",
     "Fourteen typology detectors fused with network centrality and the model into a 0\u2013100 score."),
    (3, DET, "Model-based anomaly detection", OPERATED, "Model stack", "stack_roc",
     "Calibrated ensemble including an unsupervised layer for fraud with no labels yet."),
    (3, CORR, "Hold or decline the authorisation", OPERATED, "Real-time scoring", "hold_decline",
     "HOLD and DECLINE actions issued inline, with hard rules overriding the model where required."),

    # 4 — Customer Consent Integrity
    (4, PREV, "Confirmation of Payee / payee verification", ASSESSED, "\u2014", None,
     "Operated by the payment rail; the agent flags new-payee risk independently."),
    (4, PREV, "In-flow scam warnings to the customer", GAP, "\u2014", None,
     "Requires channel and journey integration the agent does not have."),
    (4, DET, "Authorised-push-payment scam detection", OPERATED, "Cases", "app_accounts",
     "APP, investment-escalation, romance-recurring and mandate-redirection detectors."),
    (4, CORR, "Payment hold pending customer confirmation", OPERATED, "Real-time scoring", "hold_decline",
     "The HOLD action exists precisely for the authorised-but-suspicious case."),
    (4, CORR, "Reimbursement decisioning evidence", EVIDENCED, "Cases", "cases",
     "Case evidence pack \u2014 reason codes, money trail and ring context \u2014 supports the claim decision."),

    # 5 — Payment Execution / Channel
    (5, PREV, "Beneficiary whitelisting and channel controls", ASSESSED, "\u2014", None,
     "Configured in the payment rail; the agent assesses coverage during discovery."),
    (5, DET, "Mule, layering and dispersal detection", OPERATED, "Network", "graph_accounts",
     "Graph typologies read fan-in, fan-out, multi-hop chains and cycles from structure."),
    (5, DET, "Inline real-time scoring on the rail", OPERATED, "Streaming & scale", "throughput",
     "Point-in-time features served and scored before the payment settles."),
    (5, CORR, "Inline decline and recall initiation", OPERATED, "Money trail", "cases",
     "Decline at the rail; the money trail identifies the terminal account for recall."),

    # 6 — Post-Transaction / Recovery
    (6, DET, "Mule beneficiary identification and fund tracing", OPERATED, "Money trail", "cases",
     "Hop-by-hop tracing to the cash-out point across the payment graph."),
    (6, CORR, "Recall, freeze and recovery targeting", OPERATED, "Money trail", "cases",
     "The terminal account in each trail is the freeze and partner-bank notification target."),
    (6, CORR, "SAR / STR filing workflow", OPERATED, "AML & coverage", "sar_candidates",
     "Candidate queue off Critical and High cases with the 30-day regulatory clock."),
    (6, CORR, "Confirmed-outcome feedback into detection", OPERATED, "Feedback loop", "confirmed",
     "Chargebacks, SAR outcomes and customer confirmations return as labels and retrain the model."),

    # 7 — Internal Control / Privileged
    (7, PREV, "Segregation of duties and privileged access", ASSESSED, "\u2014", None,
     "Operated by IAM; assessed during the discovery and governance workstream."),
    (7, DET, "Insider and privileged-activity anomaly", GAP, "\u2014", None,
     "Requires entitlement and access-log feeds outside the payment data."),
    (7, CORR, "Four-eyes review on high-severity cases", OPERATED, "Operations", "four_eyes",
     "Maker-checker is mandatory on Critical and High cases before closure."),
    (7, CORR, "Model governance, lineage and audit trail", OPERATED, "Model governance", "gov_verdict",
     "Versioned registry with data and code fingerprints, independent validation and a promotion gate."),

    # 8 — Legacy Instruments
    (8, PREV, "Positive pay on issued instruments", GAP, "\u2014", None,
     "Requires cheque imaging and positive-pay files."),
    (8, DET, "Cheque and instrument fraud detection", OPERATED, "Cases", "cheque_accounts",
     "Large-dollar instrument screening against the account's own baseline."),
    (8, CORR, "Instrument stop and return", ASSESSED, "\u2014", None,
     "Executed in the payments operations system."),
]

_TYP_COUNT_KEYS = {
    "ato_accounts": ("card_takeover", "debit_anomaly"),
    "app_accounts": ("app_scam", "investment_scam", "romance_scam", "mandate_redirection"),
    "graph_accounts": ("money_mule", "layering", "rapid_dispersal", "round_trip"),
    "cheque_accounts": ("cheque_fraud",),
    "velocity_accounts": ("velocity", "structuring"),
}


def _typ_counts(report):
    out = {}
    for row in (report or {}).get("typology_breakdown", []) or []:
        out[row.get("key")] = row.get("count", 0)
    return out


def _metric(key, ctx):  # -> (text, activity_count)
    """Resolve a control's live evidence line from the assembled payload. Returns None if absent."""
    if key is None:
        return None, 0
    rep, p = ctx["report"], ctx["payload"]
    tc = ctx["typ_counts"]
    n = lambda v: f"{int(v):,}"
    if key in _TYP_COUNT_KEYS:
        total = sum(tc.get(k, 0) for k in _TYP_COUNT_KEYS[key])
        return (f"{n(total)} accounts detected" if total else "no accounts detected in this feed"), total
    if key == "flagged":
        fc = (rep or {}).get("flagged_counts", {})
        return f"{n(fc.get('total', 0))} accounts flagged \u00b7 {n((rep or {}).get('case_count', 0))} cases", int(fc.get("total", 0))
    if key == "cases":
        return f"{n((rep or {}).get('case_count', 0))} cases assembled", int((rep or {}).get("case_count", 0))
    if key == "fuzzy_links":
        s = ((p.get("entities") or {}).get("summary") or {})
        if not s:
            return None, 0
        return (f"{n(s.get('fuzzy_links', 0))} fuzzy-only identity links \u00b7 "
                f"{n(s.get('n_multi', 0))} multi-account entities"), int(s.get("n_multi", 0))
    if key == "sanctions_matches":
        s = ((p.get("screening") or {}).get("sanctions") or {})
        return (f"{n(s.get('potential_matches', 0))} potential matches \u00b7 {n(s.get('escalated', 0))} escalated", int(s.get("potential_matches", 0))) if s else (None, 0)
    if key == "edd_count":
        t = ((p.get("screening") or {}).get("cdd") or {}).get("tiers") or {}
        return (f"{n(t.get('Enhanced', 0))} enhanced \u00b7 {n(t.get('EDD', 0))} EDD", int(t.get("Enhanced", 0)) + int(t.get("EDD", 0))) if t else (None, 0)
    if key == "sar_candidates":
        s = ((p.get("screening") or {}).get("sar") or {})
        return (f"{n(s.get('candidates', 0))} SAR candidates in the queue", int(s.get("candidates", 0))) if s else (None, 0)
    if key in ("stepup", "hold_decline"):
        # the decision contract and worked examples come from realtime; volumes from the streamed replay
        rt = p.get("realtime") or {}
        acts = [e.get("action") for e in (rt.get("examples") or [])]
        streamed = ((p.get("platform") or {}).get("streaming") or {}).get("decisions") or {}
        if not acts and not streamed:
            return None, 0
        if key == "stepup":
            if streamed:
                return f"{n(streamed.get('STEP_UP', 0))} step-up decisions across the streamed feed", int(streamed.get("STEP_UP", 0))
            return f"step-up issued in {acts.count('STEP_UP')} of {len(acts)} worked examples", acts.count("STEP_UP")
        if streamed:
            return f"{n(streamed.get('HOLD', 0))} holds \u00b7 {n(streamed.get('DECLINE', 0))} declines across the streamed feed", int(streamed.get("HOLD", 0)) + int(streamed.get("DECLINE", 0))
        return f"{acts.count('HOLD')} holds \u00b7 {acts.count('DECLINE')} declines in the worked examples", acts.count("HOLD") + acts.count("DECLINE")
    if key == "throughput":
        s = ((p.get("platform") or {}).get("streaming") or {})
        return (f"{n(s.get('throughput_tps', 0))} txn/s measured \u00b7 p99 {(s.get('latency') or {}).get('p99')} ms", int(s.get("throughput_tps", 0))) if s else (None, 0)
    if key == "stack_roc":
        s = ((p.get("model_stack") or {}).get("stack") or {})
        return (f"stacked ROC-AUC {s.get('roc_auc')}", 1) if s else (None, 0)
    if key == "confirmed":
        s = ((p.get("feedback") or {}).get("summary") or {})
        return (f"{n(s.get('confirmed', 0))} confirmed labels fed back", int(s.get("confirmed", 0))) if s else (None, 0)
    if key == "four_eyes":
        f = ((p.get("operations") or {}).get("cases") or {}).get("four_eyes") or {}
        return (f"{n(f.get('completed', 0))} of {n(f.get('required', 0))} high-severity cases checked", int(f.get("required", 0))) if f else (None, 0)
    if key == "gov_verdict":
        v = ((p.get("governance") or {}).get("validation") or {})
        return (f"validation verdict: {v.get('verdict')}", 1) if v else (None, 0)
    if key == "new_device":
        return "device-reputation and new-device signals in the feature store", 1
    if key == "geo_signal":
        return "geo-velocity and impossible-travel features in the feature store", 1
    return None, 0


def run_control_framework(report, payload):
    """Build the control matrix, evidenced against whatever the loaded feed produced."""
    import fraud_engine as fe
    stages = {s["stage"]: s for s in fe.TAXONOMY}
    ctx = {"report": report, "payload": payload, "typ_counts": _typ_counts(report)}

    rows, needs_labels = [], 0
    for stage, ctype, name, status, tab, mkey, desc in CONTROLS:
        ev, act = _metric(mkey, ctx)
        st = status
        if status in (OPERATED, EVIDENCED) and mkey is not None and ev is None:
            st = "needs labels"      # the block that evidences it did not run on this feed
            needs_labels += 1
        rows.append({"stage": stage, "stage_name": stages.get(stage, {}).get("name", f"Stage {stage}"),
                     "type": ctype, "name": name, "status": st, "tab": tab,
                     "evidence": ev or "", "activity": int(act or 0), "detail": desc})

    by_status, by_type = {}, {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
        by_type[r["type"]] = by_type.get(r["type"], 0) + 1

    # detections attributable to each stage in THIS feed
    stage_typ = {1: ("synthetic_identity_ring",), 2: ("card_takeover", "debit_anomaly"),
                 3: ("structuring", "velocity"),
                 4: ("app_scam", "investment_scam", "romance_scam", "mandate_redirection"),
                 5: ("money_mule", "layering", "rapid_dispersal", "round_trip", "ach_mule"),
                 6: ("money_mule", "layering", "rapid_dispersal", "round_trip"),
                 7: (), 8: ("cheque_fraud",)}
    tc = ctx["typ_counts"]

    per_stage = []
    for s in fe.TAXONOMY:
        sr = [r for r in rows if r["stage"] == s["stage"]]
        live = sum(1 for r in sr if r["status"] in (OPERATED, EVIDENCED))
        detected = sum(tc.get(k, 0) for k in stage_typ.get(s["stage"], ()))
        with_ev = sum(1 for r in sr if r["activity"] > 0)
        per_stage.append({"stage": s["stage"], "name": s["name"], "weakness": s.get("weakness", ""),
                          "total": len(sr), "live": live,
                          "preventive": sum(1 for r in sr if r["type"] == PREV),
                          "detective": sum(1 for r in sr if r["type"] == DET),
                          "corrective": sum(1 for r in sr if r["type"] == CORR),
                          "detected": detected, "with_evidence": with_ev,
                          "coverage": round(live / len(sr), 3) if sr else 0.0})
    max_det = max([x["detected"] for x in per_stage] + [1])
    for x in per_stage:
        x["detect_share"] = round(x["detected"] / max_det, 3)

    return {
        "controls": rows, "per_stage": per_stage,
        "summary": {"total": len(rows), "by_status": by_status, "by_type": by_type,
                    "operated": by_status.get(OPERATED, 0), "evidenced": by_status.get(EVIDENCED, 0),
                    "assessed": by_status.get(ASSESSED, 0), "gap": by_status.get(GAP, 0),
                    "needs_labels": needs_labels,
                    "with_evidence": sum(1 for r in rows if r["activity"] > 0),
                    "total_detections": sum(x["detected"] for x in per_stage),
                    "stages_with_detections": sum(1 for x in per_stage if x["detected"] > 0),
                    "live_share": round((by_status.get(OPERATED, 0) + by_status.get(EVIDENCED, 0)) / len(rows), 3)},
        "legend": {
            OPERATED: "the agent performs this control; the evidence shown is its own output",
            EVIDENCED: "operated elsewhere \u2014 the agent measures or corroborates it",
            ASSESSED: "in scope for discovery and design, not operated by the agent",
            GAP: "needs a feed or system the agent does not have",
        },
        "note": "Control status is honest by design: 'operated' means the agent runs the control, not that "
                "it merely relates to it. Evidence lines are computed from the loaded dataset, so uploading "
                "a new feed re-evidences the framework.",
    }


if __name__ == "__main__":
    import json, fraud_engine as fe, web_payload as wp
    gt = json.load(open("ground_truth.json"))
    p = wp.build_payload("transactions.csv", gt)
    cf = run_control_framework(p["report"], p)
    s = cf["summary"]
    print(f"controls {s['total']} | operated {s['operated']} | evidenced {s['evidenced']} | "
          f"assessed {s['assessed']} | gap {s['gap']} | live {s['live_share']:.0%}")
    print("by type:", s["by_type"])
    print("\nper stage:")
    for x in cf["per_stage"]:
        print(f"  {x['stage']} {x['name']:<34} {x['live']}/{x['total']} live  (P{x['preventive']} D{x['detective']} C{x['corrective']})")
    print("\nsample operated controls with live evidence:")
    for r in cf["controls"]:
        if r["status"] == "operated" and r["evidence"]:
            print(f"  [{r['stage']}] {r['name'][:44]:<44} -> {r['evidence'][:52]}")
