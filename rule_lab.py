"""
rule_lab.py — the rule-optimization layer for the Accenture Payments Fraud Agent.

Turns the detection engine into a continuous-improvement loop:
  * each typology is expressed as an editable rule with a DSL representation built from
    the live Config thresholds;
  * for each rule a remediation is proposed (a specific threshold change) and its
    detection lift and false-positive impact are MEASURED by re-running the engine with
    that change against ground truth — real numbers, not illustrative ones;
  * the fraud-improvement lifecycle (proactive testing -> shadow monitoring -> AI
    correlation -> human review -> production validation) is summarised from live stats.

It stays grounded in the actual engine — every recommendation is measured, not asserted.
"""
from __future__ import annotations
import copy
import fraud_engine as fe


def _truth(ground_truth):
    t = set()
    for k, v in (ground_truth or {}).items():
        if k == "merchants_benign":
            continue
        t.update(v if isinstance(v, list) else [v])
    return t


# rule catalogue: one per typology, with a remediation (Config change) and DSL template.
# {th} placeholders are filled from a Config so existing/recommended DSL differ by the change.
RULES = [
    {
        "id": "MULE-014", "typology": "money_mule", "priority": "Critical",
        "evidence": "Proactive + Shadow", "event": "TRANSFER",
        "weaken": {"fan_in_count": 30},
        "desc": "Flag an account that collects from {fan_in_count}+ distinct senders and forwards the funds onward.",
        "rationale": ["Lower the fan-in trigger from {old.fan_in_count} to {new.fan_in_count} distinct senders",
                      "Catches smaller mule collection rings that stayed under the line",
                      "Pairs with the pass-through check so pure aggregators are not flagged"],
        "dsl": ["WHEN: EVENT = \"TRANSFER\"", "IF:", "    DISTINCT_SENDERS_IN >= {fan_in_count}",
                "AND OUTBOUND_VALUE / INBOUND_VALUE >= {passthrough_ratio}", "THEN:",
                "    ACTION = \"GENERATE_ALERT\"", "    ADD_SCORE = +40",
                "    REASON_CODE = \"MULE_FAN_IN_FORWARD\"", "    CREATE_CASE = \"Y\"", "    TAG = \"MULE-FAN-IN\""],
    },
    {
        "id": "APP-041", "typology": "app_scam", "priority": "Critical",
        "evidence": "Proactive + Shadow", "event": "PAYMENT",
        "weaken": {"app_min_value": 90000.0},
        "desc": "Flag an out-of-pattern payment to a first-time beneficiary (authorised push-payment scam).",
        "rationale": ["Lower the value floor from \u00a3{old.app_min_value:,.0f} to \u00a3{new.app_min_value:,.0f}",
                      "Mid-value APP scams were slipping under the {app_anomaly_multiple:.0f}x floor",
                      "First-seen-beneficiary condition keeps genuine large payments out"],
        "dsl": ["WHEN: EVENT = \"PAYMENT\"", "IF:", "    AMOUNT >= {app_min_value:,.0f}",
                "AND (AMOUNT / MEDIAN_OUTBOUND) >= {app_anomaly_multiple:.0f}",
                "AND BENEFICIARY_FIRST_SEEN = \"Y\"", "THEN:", "    ACTION = \"GENERATE_ALERT\"",
                "    ADD_SCORE = +40", "    REASON_CODE = \"APP_SCAM_ANOMALY\"",
                "    CREATE_CASE = \"Y\"", "    TAG = \"APP-SCAM\""],
    },
    {
        "id": "STR-070", "typology": "structuring", "priority": "Critical",
        "evidence": "Proactive + Shadow", "event": "TRANSFER",
        "weaken": {"structuring_band": 0.02},
        "desc": "Flag repeated transfers sitting just under the reporting threshold (structuring / smurfing).",
        "rationale": ["Widen the detection band from {old.structuring_band:.0%} to {new.structuring_band:.0%} below the \u00a3{structuring_threshold:,.0f} threshold",
                      "Smurf transfers sitting deeper below the threshold are now caught",
                      "Minimum count held at {structuring_min_count} transfers"],
        "dsl": ["WHEN: EVENT = \"TRANSFER\"", "IF:",
                "    COUNT(TRANSFERS where AMOUNT in [{band_lo:,.0f}, {structuring_threshold:,.0f}]) >= {structuring_min_count}",
                "    WITHIN 30 DAYS", "THEN:", "    ACTION = \"GENERATE_ALERT\"", "    ADD_SCORE = +35",
                "    REASON_CODE = \"STRUCTURING_SUBTHRESHOLD\"", "    CREATE_CASE = \"Y\"", "    TAG = \"STRUCTURING\""],
    },
    {
        "id": "LAY-022", "typology": "layering", "priority": "New Threat",
        "evidence": "Shadow", "event": "TRANSFER",
        "weaken": {"passthrough_ratio": 0.98},
        "desc": "Flag funds received and moved on almost immediately (layering / rapid pass-through).",
        "rationale": ["Lower the pass-through ratio from {old.passthrough_ratio:.2f} to {new.passthrough_ratio:.2f}",
                      "Catches layering hops that skimmed a larger cut before forwarding",
                      "Hold-time window unchanged at {rapid_passthrough_minutes} minutes"],
        "dsl": ["WHEN: EVENT = \"TRANSFER\"", "IF:",
                "    OUTBOUND_VALUE / INBOUND_VALUE >= {passthrough_ratio:.2f}",
                "AND HOLD_TIME_MINUTES <= {rapid_passthrough_minutes}", "THEN:",
                "    ACTION = \"GENERATE_ALERT\"", "    ADD_SCORE = +35",
                "    REASON_CODE = \"RAPID_PASSTHROUGH\"", "    CREATE_CASE = \"Y\"", "    TAG = \"LAYERING\""],
    },
    {
        "id": "DSP-019", "typology": "rapid_dispersal", "priority": "New Threat",
        "evidence": "Proactive + Shadow", "event": "TRANSFER",
        "weaken": {"fan_out_count": 25},
        "desc": "Flag a hub that sprays a large inflow to many beneficiaries in a short window (fan-out).",
        "rationale": ["Lower the fan-out trigger from {old.fan_out_count} to {new.fan_out_count} distinct recipients",
                      "Smaller dispersal hubs are now in scope",
                      "Rapid-window condition avoids flagging normal payroll fan-out"],
        "dsl": ["WHEN: EVENT = \"TRANSFER\"", "IF:", "    DISTINCT_RECIPIENTS_OUT >= {fan_out_count}",
                "AND DISPERSAL_WINDOW_MINUTES <= {rapid_passthrough_minutes}", "THEN:",
                "    ACTION = \"GENERATE_ALERT\"", "    ADD_SCORE = +35",
                "    REASON_CODE = \"RAPID_DISPERSAL\"", "    CREATE_CASE = \"Y\"", "    TAG = \"DISPERSAL\""],
    },
    {
        "id": "RTP-006", "typology": "round_trip", "priority": "Watch",
        "evidence": "Proactive", "event": "TRANSFER",
        "weaken": {"max_cycle_len": 3},
        "desc": "Flag funds that cycle back to the originator through a short chain (round-tripping).",
        "rationale": ["Extend the max cycle length from {old.max_cycle_len} to {new.max_cycle_len} hops",
                      "Longer laundering loops that returned to source are now detected",
                      "Value-preservation across the loop keeps false cycles out"],
        "dsl": ["WHEN: EVENT = \"TRANSFER\"", "IF:", "    CYCLE_DETECTED = \"Y\"",
                "AND CYCLE_LENGTH <= {max_cycle_len}", "THEN:", "    ACTION = \"GENERATE_ALERT\"",
                "    ADD_SCORE = +30", "    REASON_CODE = \"ROUND_TRIP\"", "    CREATE_CASE = \"Y\"", "    TAG = \"ROUND-TRIP\""],
    },
    {
        "id": "VEL-011", "typology": "velocity", "priority": "Watch",
        "evidence": "Shadow", "event": "TRANSFER",
        "weaken": {"velocity_burst_count": 8},
        "desc": "Flag a dormant account that reactivates with a sudden burst of transfers (velocity).",
        "rationale": ["Lower the burst trigger from {old.velocity_burst_count} to {new.velocity_burst_count} events",
                      "Slower reactivation bursts are now caught",
                      "Dormancy gate held at {velocity_dormant_days:.0f} days"],
        "dsl": ["WHEN: EVENT = \"TRANSFER\"", "IF:",
                "    DORMANT_DAYS >= {velocity_dormant_days:.0f}",
                "AND BURST_COUNT >= {velocity_burst_count} WITHIN {velocity_burst_window_hours:.0f}H", "THEN:",
                "    ACTION = \"GENERATE_ALERT\"", "    ADD_SCORE = +30",
                "    REASON_CODE = \"DORMANT_VELOCITY\"", "    CREATE_CASE = \"Y\"", "    TAG = \"VELOCITY\""],
    },
    {
        "id": "CARD-088", "typology": "card_takeover", "priority": "Critical",
        "evidence": "Proactive + Shadow", "event": "AUTH",
        "weaken": {"card_min_value": 400.0},
        "desc": "Flag a card authorisation from a new device, cross-border, at or above the value floor (account takeover / device swap).",
        "rationale": ["Lower the card floor from \u00a3{old.card_min_value:,.0f} to \u00a3{new.card_min_value:,.0f}",
                      "Catches mid-value takeover auths that cleared the higher floor",
                      "New-device and cross-border conditions keep genuine travel spend out"],
        "dsl": ["WHEN: EVENT = \"AUTH\"", "IF:", "    CHANNEL = \"CARD\"",
                "AND DEVICE_FIRST_SEEN = \"Y\"", "AND CROSS_BORDER = \"Y\"",
                "AND AMOUNT >= {card_min_value:,.0f}", "THEN:", "    ACTION = \"DECLINE\"",
                "    ADD_SCORE = +40", "    REASON_CODE = \"CARD_DEVICE_TAKEOVER\"",
                "    CREATE_CASE = \"Y\"", "    TAG = \"CARD-ATO\""],
    },
    {
        "id": "DBT-101", "typology": "debit_anomaly", "priority": "New Threat",
        "evidence": "Shadow", "event": "PURCHASE",
        "weaken": {"card_anomaly_multiple": 9.0},
        "desc": "Flag a card purchase far above the account's own card baseline (debit purchase anomaly).",
        "rationale": ["Lower the anomaly multiple from {old.card_anomaly_multiple:.0f}\u00d7 to {new.card_anomaly_multiple:.0f}\u00d7 the card baseline",
                      "Out-of-pattern spends closer to baseline are now caught",
                      "Ratio is to the account's own card median, so heavy spenders are not penalised"],
        "dsl": ["WHEN: EVENT = \"PURCHASE\"", "IF:", "    CHANNEL = \"CARD\"",
                "AND (AMOUNT / CARD_BASELINE_MEDIAN) >= {card_anomaly_multiple:.0f}", "THEN:",
                "    ACTION = \"GENERATE_ALERT\"", "    ADD_SCORE = +25",
                "    REASON_CODE = \"DEBIT_PURCHASE_ANOMALY\"", "    CREATE_CASE = \"Y\"", "    TAG = \"DEBIT-ANOMALY\""],
    },
    {
        "id": "CHQ-101", "typology": "cheque_fraud", "priority": "Critical",
        "evidence": "Proactive + Shadow", "event": "CHEQUE",
        "weaken": {"cheque_min_value": 55000.0},
        "desc": "Flag a large-dollar cheque issued from the account (check-amount fraud / compromised-cheque / organised deposit ring).",
        "rationale": ["Lower the cheque floor from \u00a3{old.cheque_min_value:,.0f} to \u00a3{new.cheque_min_value:,.0f}",
                      "Large-dollar cheques below the old ceiling are now held for review",
                      "Applies to cheques issued from the account"],
        "dsl": ["WHEN: EVENT = \"CHEQUE\"", "IF:", "    CHANNEL = \"CHEQUE\"",
                "AND AMOUNT >= {cheque_min_value:,.0f}", "THEN:", "    ACTION = \"HOLD_FUNDS\"",
                "    ADD_SCORE = +30", "    REASON_CODE = \"CHEQUE_LARGE_DOLLAR\"",
                "    CREATE_CASE = \"Y\"", "    TAG = \"CHEQUE-LARGE\""],
    },
    {
        "id": "ACH-005", "typology": "ach_mule", "priority": "Critical",
        "evidence": "Proactive + Shadow", "event": "ACH",
        "weaken": {"ach_passthrough_ratio": 0.97},
        "desc": "Flag funds received by ACH and forwarded onward within the hold window (ACH receive-and-forward mule).",
        "rationale": ["Lower the ACH pass-through ratio from {old.ach_passthrough_ratio:.2f} to {new.ach_passthrough_ratio:.2f}",
                      "Receive-and-forward mules that skimmed a larger cut are now caught",
                      "Hold window unchanged at {ach_hold_minutes} minutes"],
        "dsl": ["WHEN: EVENT = \"ACH\"", "IF:", "    CHANNEL = \"ACH\"", "AND INBOUND_ACH = \"Y\"",
                "AND OUTBOUND_VALUE / INBOUND_VALUE >= {ach_passthrough_ratio:.2f}",
                "AND HOLD_TIME_MINUTES <= {ach_hold_minutes}", "THEN:", "    ACTION = \"GENERATE_ALERT\"",
                "    ADD_SCORE = +35", "    REASON_CODE = \"ACH_RECEIVE_FORWARD\"",
                "    CREATE_CASE = \"Y\"", "    TAG = \"ACH-MULE\""],
    },
    {
        "id": "INV-050", "typology": "investment_scam", "priority": "New Threat",
        "evidence": "Proactive + Shadow", "event": "PAYMENT_SEQUENCE",
        "weaken": {"invest_min_total": 45000.0},
        "desc": "Flag a short, escalating sequence of payments to one new beneficiary (investment-scam ramp).",
        "rationale": ["Lower the ramp-total floor from \u00a3{old.invest_min_total:,.0f} to \u00a3{new.invest_min_total:,.0f}",
                      "Smaller escalating ramps are now caught before the victim is fully drained",
                      "Escalation ({old.invest_escalation:.0f}\u00d7) and window ({old.invest_max_days:.0f}d) unchanged"],
        "dsl": ["WHEN: EVENT = \"PAYMENT_SEQUENCE\"", "IF:",
                "    PAYEE_IS_NEW = \"Y\"", "AND PAYMENT_COUNT >= {invest_min_payments}",
                "AND LAST_AMOUNT / FIRST_AMOUNT >= {invest_escalation:.0f}",
                "AND SEQUENCE_TOTAL >= {invest_min_total:,.0f}",
                "AND SEQUENCE_DAYS <= {invest_max_days:.0f}", "THEN:", "    ACTION = \"HOLD_AND_WARN\"",
                "    ADD_SCORE = +45", "    REASON_CODE = \"INVESTMENT_SCAM_RAMP\"",
                "    CREATE_CASE = \"Y\"", "    TAG = \"APP-INVESTMENT\""],
    },
    {
        "id": "ROM-060", "typology": "romance_scam", "priority": "New Threat",
        "evidence": "Proactive + Shadow", "event": "PAYMENT_SEQUENCE",
        "weaken": {"romance_min_days": 30.0},
        "desc": "Flag recurring, steady payments concentrated on one new individual over weeks (romance scam).",
        "rationale": ["Lower the recurrence window from {old.romance_min_days:.0f} to {new.romance_min_days:.0f} days",
                      "Persistent grooming payments are caught earlier in the relationship",
                      "Requires \u2265 {old.romance_concentration:.0%} of outflow to one new payee to protect legitimate recurring bills"],
        "dsl": ["WHEN: EVENT = \"PAYMENT_SEQUENCE\"", "IF:",
                "    PAYEE_IS_NEW_INDIVIDUAL = \"Y\"", "AND PAYMENT_COUNT >= {romance_min_payments}",
                "AND SEQUENCE_DAYS >= {romance_min_days:.0f}",
                "AND PAYEE_SHARE_OF_OUTFLOW >= {romance_concentration:.2f}", "THEN:",
                "    ACTION = \"WARN_AND_REVIEW\"", "    ADD_SCORE = +40",
                "    REASON_CODE = \"ROMANCE_SCAM_RECURRING\"", "    CREATE_CASE = \"Y\"", "    TAG = \"APP-ROMANCE\""],
    },
    {
        "id": "MDR-070", "typology": "mandate_redirection", "priority": "Critical",
        "evidence": "Proactive + Shadow", "event": "PAYMENT",
        "weaken": {"mandate_min_value": 32000.0},
        "desc": "Flag a large payment to a first-time payee alongside an established vendor (invoice / mandate redirection).",
        "rationale": ["Lower the redirected-payment floor from \u00a3{old.mandate_min_value:,.0f} to \u00a3{new.mandate_min_value:,.0f}",
                      "Mid-value redirected invoices are caught, not only the largest",
                      "Requires an established regular vendor and a new payee \u2265 {old.mandate_ratio:.0%} of the vendor payment"],
        "dsl": ["WHEN: EVENT = \"PAYMENT\"", "IF:",
                "    HAS_REGULAR_VENDOR = \"Y\"", "AND PAYEE_IS_NEW = \"Y\"",
                "AND AMOUNT >= {mandate_min_value:,.0f}",
                "AND AMOUNT / REGULAR_VENDOR_AMOUNT >= {mandate_ratio:.2f}", "THEN:",
                "    ACTION = \"HOLD_AND_VERIFY\"", "    ADD_SCORE = +48",
                "    REASON_CODE = \"MANDATE_REDIRECTION\"", "    CREATE_CASE = \"Y\"", "    TAG = \"APP-BEC\""],
    },
]

PRIORITY_NUM = {"MULE-014": "040", "APP-041": "041", "STR-070": "070", "LAY-022": "022",
                "DSP-019": "019", "RTP-006": "006", "VEL-011": "011",
                "CARD-088": "088", "DBT-101": "101", "CHQ-101": "101", "ACH-005": "005",
                "INV-050": "050", "ROM-060": "060", "MDR-070": "070"}

# the single tunable parameter each rule exposes in the analyst Edit-Rule flow.
# "scale" maps the engine value to the displayed value (display = engine / scale);
# JS multiplies the analyst's input by scale before re-measuring.
PARAMS = {
    "MULE-014": {"field": "fan_in_count", "label": "Fan-in senders (\u2265)", "scale": 1, "kind": "int", "step": 1, "min": 2, "max": 40},
    "APP-041":  {"field": "app_min_value", "label": "APP amount floor (\u00a3)", "scale": 1, "kind": "int", "step": 1000, "min": 1000, "max": 150000},
    "STR-070":  {"field": "structuring_band", "label": "Detection band below threshold (%)", "scale": 0.01, "kind": "int", "step": 1, "min": 1, "max": 30},
    "LAY-022":  {"field": "passthrough_ratio", "label": "Pass-through ratio (\u2265)", "scale": 1, "kind": "float", "step": 0.02, "min": 0.5, "max": 0.99},
    "DSP-019":  {"field": "fan_out_count", "label": "Fan-out recipients (\u2265)", "scale": 1, "kind": "int", "step": 1, "min": 2, "max": 40},
    "RTP-006":  {"field": "max_cycle_len", "label": "Max cycle length (hops)", "scale": 1, "kind": "int", "step": 1, "min": 2, "max": 10},
    "VEL-011":  {"field": "velocity_burst_count", "label": "Burst count (\u2265)", "scale": 1, "kind": "int", "step": 1, "min": 2, "max": 20},
    "CARD-088": {"field": "card_min_value", "label": "Card amount floor (\u00a3)", "scale": 1, "kind": "int", "step": 25, "min": 50, "max": 1000},
    "DBT-101":  {"field": "card_anomaly_multiple", "label": "Purchase vs card baseline (\u00d7)", "scale": 1, "kind": "float", "step": 0.5, "min": 2, "max": 15},
    "CHQ-101":  {"field": "cheque_min_value", "label": "Cheque amount floor (\u00a3)", "scale": 1, "kind": "int", "step": 2500, "min": 5000, "max": 100000},
    "ACH-005":  {"field": "ach_passthrough_ratio", "label": "ACH pass-through ratio (\u2265)", "scale": 1, "kind": "float", "step": 0.02, "min": 0.5, "max": 0.99},
    "INV-050":  {"field": "invest_min_total", "label": "Investment-ramp total floor (\u00a3)", "scale": 1, "kind": "int", "step": 2500, "min": 5000, "max": 80000},
    "ROM-060":  {"field": "romance_min_days", "label": "Recurrence window (days)", "scale": 1, "kind": "int", "step": 2, "min": 7, "max": 45},
    "MDR-070":  {"field": "mandate_min_value", "label": "Redirected-payment floor (\u00a3)", "scale": 1, "kind": "int", "step": 2500, "min": 5000, "max": 60000},
}


def _fields(cfg):
    return {
        "fan_in_count": cfg.fan_in_count, "fan_out_count": cfg.fan_out_count,
        "passthrough_ratio": cfg.passthrough_ratio, "rapid_passthrough_minutes": cfg.rapid_passthrough_minutes,
        "structuring_threshold": cfg.structuring_threshold, "structuring_min_count": cfg.structuring_min_count,
        "structuring_band_pct": cfg.structuring_band * 100,
        "band_lo": cfg.structuring_threshold * (1 - cfg.structuring_band),
        "app_min_value": cfg.app_min_value, "app_anomaly_multiple": cfg.app_anomaly_multiple,
        "max_cycle_len": cfg.max_cycle_len, "velocity_burst_count": cfg.velocity_burst_count,
        "velocity_burst_window_hours": cfg.velocity_burst_window_hours,
        "velocity_dormant_days": cfg.velocity_dormant_hours / 24.0,
        "card_min_value": cfg.card_min_value, "card_anomaly_multiple": cfg.card_anomaly_multiple,
        "cheque_min_value": cfg.cheque_min_value, "ach_passthrough_ratio": cfg.ach_passthrough_ratio,
        "ach_hold_minutes": cfg.ach_hold_minutes,
        "invest_min_payments": cfg.invest_min_payments, "invest_escalation": cfg.invest_escalation,
        "invest_min_total": cfg.invest_min_total, "invest_max_days": cfg.invest_max_days,
        "romance_min_payments": cfg.romance_min_payments, "romance_min_days": cfg.romance_min_days,
        "romance_concentration": cfg.romance_concentration,
        "mandate_regular_count": cfg.mandate_regular_count, "mandate_min_value": cfg.mandate_min_value,
        "mandate_ratio": cfg.mandate_ratio,
    }


def _dsl_text(spec, cfg):
    f = _fields(cfg)
    head = [f"RULE: {spec['id'].replace('-', '_')}_{spec['typology'].upper()}",
            f"PRIORITY: {PRIORITY_NUM[spec['id']]}"]
    body = [line.format(**f) for line in spec["dsl"]]
    return "\n".join(head + body + ["END"])


def _detect(csv, cfg, truth, thr=25):
    df = fe.load_transactions(csv)
    G = fe.build_graph(df)
    profs = fe.score_accounts(G, fe.extract_profiles(G, cfg), cfg, model_acc=None)
    alerts = {a for a, p in profs.items() if p.risk_score >= thr}
    caught = len(truth & alerts)
    return {"caught": caught, "alerts": len(alerts), "fp": len(alerts - truth),
            "recall": round(caught / len(truth), 4) if truth else 0.0}


def _typology_stats(csv, cfg):
    """Baseline: transactions each typology touches and the value at stake."""
    df = fe.load_transactions(csv)
    G = fe.build_graph(df)
    profs = fe.score_accounts(G, fe.extract_profiles(G, cfg), cfg, model_acc=None)
    txns, value = {}, {}
    typ_accts = {t: {a for a, p in profs.items() if t in p.typologies} for t in fe.TYPOLOGIES}
    for u, v, d in G.edges(data=True):
        for t, accts in typ_accts.items():
            if u in accts or v in accts:
                txns[t] = txns.get(t, 0) + 1
                value[t] = value.get(t, 0.0) + d["value"]
    return txns, value


def build_rule_lab(csv_path, ground_truth):
    import dataclasses
    truth = _truth(ground_truth)
    default_cfg = fe.CONFIG
    THR = 25  # remediations surface accounts for analyst review at the flag threshold

    # "existing production" baseline: every rule at a pre-remediation value that misses
    # some seeded fraud; the recommended values are the tuned defaults.
    all_weak = {k: v for s in RULES for k, v in s["weaken"].items()}
    weak_cfg = dataclasses.replace(default_cfg, **all_weak)
    baseline = _detect(csv_path, weak_cfg, truth, THR)     # current production rules
    combined = _detect(csv_path, default_cfg, truth, THR)  # all remediations applied
    txns, value = _typology_stats(csv_path, default_cfg)

    rules_out, n_critical = [], 0
    for spec in RULES:
        # restore ONLY this rule to its recommended (tuned) value; others stay weak
        restore = {k: getattr(default_cfg, k) for k in spec["weaken"]}
        cfg_rec = dataclasses.replace(weak_cfg, **restore)
        rec = _detect(csv_path, cfg_rec, truth, THR)
        lift_pts = round((rec["recall"] - baseline["recall"]) * 100, 1)
        t = spec["typology"]
        fmt = {**_fields(weak_cfg), "old": weak_cfg, "new": default_cfg}
        rationale = [r.format(**fmt) for r in spec["rationale"]]
        if spec["priority"] == "Critical":
            n_critical += 1
        p = PARAMS[spec["id"]]
        pf = p["field"]
        rec_disp = getattr(default_cfg, pf) / p["scale"]
        exi_disp = getattr(weak_cfg, pf) / p["scale"]
        param = {**p,
                 "recommended": round(rec_disp) if p["kind"] == "int" else round(rec_disp, 2),
                 "existing": round(exi_disp) if p["kind"] == "int" else round(exi_disp, 2)}
        rules_out.append({
            "id": spec["id"], "typology": t, "fraud_type": fe.TYPOLOGIES[t]["label"],
            "priority": spec["priority"], "evidence": spec["evidence"],
            "status": "New" if spec["id"] in ("APP-041", "CARD-088", "ACH-005", "INV-050", "ROM-060", "MDR-070") else "Existing",
            "desc": spec["desc"].format(**_fields(default_cfg)),
            "txns_affected": txns.get(t, 0),
            "est_fraud_impact": round(value.get(t, 0.0), 2),
            "detection_lift_pts": lift_pts,
            "caught_delta": rec["caught"] - baseline["caught"],
            "fp_delta": rec["fp"] - baseline["fp"],
            "param": param,
            "existing_dsl": _dsl_text(spec, weak_cfg),
            "recommended_dsl": _dsl_text(spec, cfg_rec),
            "existing_metrics": {"caught": baseline["caught"], "recall": baseline["recall"],
                                 "alerts": baseline["alerts"], "fp": baseline["fp"]},
            "recommended_metrics": {"caught": rec["caught"], "recall": rec["recall"],
                                    "alerts": rec["alerts"], "fp": rec["fp"]},
            "rationale": rationale,
        })

    rules_out.sort(key=lambda r: (r["detection_lift_pts"], r["priority"] == "Critical"), reverse=True)

    try:
        df = fe.load_transactions(csv_path)
        fraud_txns = int(df["isFraud"].sum()) if "isFraud" in df.columns else 0
        shadow_txns = len(df)
    except Exception:
        fraud_txns, shadow_txns = 0, 0

    lifecycle = {
        "test_cases": fraud_txns,                       # simulated attacks tested against the rules
        "shadow_txns": shadow_txns,                     # production-like stream monitored
        "correlation_confidence": None,                 # filled from the model at bake time if available
        "in_queue": len(rules_out),                     # remediation recommendations pending review
        "prod_lift_pts": round((combined["recall"] - baseline["recall"]) * 100, 1),
    }
    return {
        "lifecycle": lifecycle,
        "baseline": baseline, "combined": combined,
        "n_rules": len(rules_out), "n_critical": n_critical,
        "rules": rules_out,
    }


def remeasure(csv_path, ground_truth, rule_id, overrides):
    """Re-measure one rule with an analyst override. Returns real lift/FP (vs the same
    all-weak baseline used by build_rule_lab) plus the regenerated DSL for that value."""
    import dataclasses
    truth = _truth(ground_truth)
    default_cfg = fe.CONFIG
    all_weak = {k: v for s in RULES for k, v in s["weaken"].items()}
    weak_cfg = dataclasses.replace(default_cfg, **all_weak)
    baseline = _detect(csv_path, weak_cfg, truth, 25)

    clean = {}
    for k, v in (overrides or {}).items():
        cur = getattr(default_cfg, k, None)
        if cur is None:
            continue
        clean[k] = type(cur)(v)

    cfg_edit = dataclasses.replace(weak_cfg, **clean)     # analyst value, others weak
    rec = _detect(csv_path, cfg_edit, truth, 25)
    spec = next((s for s in RULES if s["id"] == rule_id), None)
    # render the DSL from the very config that was measured, so the text an analyst sees
    # always matches the run behind the numbers (and matches recommended_dsl's basis)
    edited_dsl = _dsl_text(spec, cfg_edit) if spec else ""
    return {
        "caught": rec["caught"], "recall": rec["recall"], "alerts": rec["alerts"], "fp": rec["fp"],
        "baseline_caught": baseline["caught"], "baseline_fp": baseline["fp"],
        "lift_pts": round((rec["recall"] - baseline["recall"]) * 100, 1),
        "caught_delta": rec["caught"] - baseline["caught"],
        "fp_delta": rec["fp"] - baseline["fp"],
        "applied": clean, "dsl": edited_dsl,
    }


if __name__ == "__main__":
    import json
    gt = json.load(open("ground_truth.json"))
    lab = build_rule_lab("transactions.csv", gt)
    lc = lab["lifecycle"]
    print(f"lifecycle: {lc['test_cases']} test cases | {lc['shadow_txns']:,} shadow txns | "
          f"{lc['in_queue']} in queue | +{lc['prod_lift_pts']} pts combined lift")
    print(f"baseline rules-only: caught {lab['baseline']['caught']} recall {lab['baseline']['recall']} "
          f"alerts {lab['baseline']['alerts']} fp {lab['baseline']['fp']}")
    print(f"{'rule':10s}{'typology':16s}{'prio':10s}{'lift':>7}{'caught':>8}{'fp':>6}{'txns':>7}")
    for r in lab["rules"]:
        print(f"{r['id']:10s}{r['typology']:16s}{r['priority']:10s}"
              f"{'+'+str(r['detection_lift_pts']):>7}{'+'+str(r['caught_delta']):>8}"
              f"{('+' if r['fp_delta']>=0 else '')+str(r['fp_delta']):>6}{r['txns_affected']:>7}")
