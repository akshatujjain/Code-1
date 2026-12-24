"""
Accenture Payments Fraud Agent — web application.

Serves the multi-view dashboard and a JSON API over the detection engine.

Run:
    pip install flask networkx pandas
    python app.py                 # uses transactions.csv in the working dir
    python app.py path/to/file.csv

Then open http://127.0.0.1:5000

Endpoints
---------
GET  /                     dashboard (single page, multi-view)
POST /api/upload           upload a CSV, re-run the pipeline
GET  /api/payload          full payload the dashboard needs (report+graph+alerts+typologies)
GET  /api/report           collated report JSON
GET  /api/account/<acct>   incident alert (money trail) for one account
"""

from __future__ import annotations

import io
import os

import pandas as pd
from flask import Flask, jsonify, request, render_template

from fraud_engine import (
    run_pipeline,
    build_incident_alert,
    load_transactions,
    TYPOLOGIES,
)
from intelligence import build_intelligence_block
from showcase import detection_funnel, paysim_benchmark
import json as _json

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("PFA_MAX_UPLOAD_MB", "32")) * 1024 * 1024
STATE: dict = {"df": None, "G": None, "profiles": None, "report": None}


import threading
_PAYLOAD = {"version": 0, "built_for": -1, "data": None}
_PAYLOAD_LOCK = threading.Lock()


def _load(path_or_df):
    _PAYLOAD["version"] += 1          # invalidate the cached payload for the previous dataset
    df, G, profiles, report = run_pipeline(path_or_df)
    STATE.update(df=df, G=G, profiles=profiles, report=report, _rt_state=None,
                 is_demo=(isinstance(path_or_df, str) and path_or_df == "transactions.csv"))


def _graph_payload():
    G, profiles = STATE["G"], STATE["profiles"]
    flagged = {a for a, p in profiles.items() if p.risk_band in ("Critical", "High", "Medium")}
    keep = set(flagged)
    for a in flagged:
        keep.update(v for _, v in G.out_edges(a))
        keep.update(u for u, _ in G.in_edges(a))
    nodes = [
        {"id": a, "label": a[-6:], "bic": profiles[a].bic, "risk": profiles[a].risk_score,
         "band": profiles[a].risk_band, "typologies": profiles[a].typologies}
        for a in sorted(keep)
    ]
    agg: dict = {}
    for u, v, d in G.edges(data=True):
        if u in keep and v in keep:
            k = (u, v)
            agg.setdefault(k, {"source": u, "target": v, "value": 0.0, "count": 0})
            agg[k]["value"] += d["value"]
            agg[k]["count"] += 1
    edges = [{**e, "value": round(e["value"], 2)} for e in agg.values()]
    return {"nodes": nodes, "edges": edges}


def _payload():
    G, profiles = STATE["G"], STATE["profiles"]
    flagged = {a for a, p in profiles.items() if p.risk_band in ("Critical", "High", "Medium")}
    alerts = {a: build_incident_alert(G, profiles, a) for a in sorted(flagged)}
    intelligence = build_intelligence_block(profiles, STATE["report"], None)
    funnel = None
    rule_lab_block = None
    model_lab_block = None
    if STATE.get("is_demo") and os.path.exists("ground_truth.json"):
        gt = _json.load(open("ground_truth.json"))
        try:
            funnel = detection_funnel("transactions.csv", gt)
        except Exception:
            funnel = None
        try:
            import rule_lab
            rule_lab_block = rule_lab.build_rule_lab("transactions.csv", gt)
            _m = STATE["report"].get("model", {})
            if _m.get("enabled"):
                rule_lab_block["lifecycle"]["correlation_confidence"] = round(_m["metrics"]["roc_auc"] * 100, 1)
        except Exception:
            rule_lab_block = None
        try:
            import model_lab
            model_lab_block = model_lab.run_model_lab(load_transactions("transactions.csv"), gt)
        except Exception:
            model_lab_block = None
    elif STATE.get("df") is not None:
        # uploaded feed (not the demo): derive ground truth from an isFraud column and
        # compute the label-dependent labs live, exactly like the offline build
        try:
            import web_payload as _wp
            _gt = _wp._truth_from_labels(STATE["df"])
        except Exception:
            _gt = None
        if _gt:
            try:
                import rule_lab
                rule_lab_block = rule_lab.build_rule_lab(STATE["df"], _gt)
                _m = STATE["report"].get("model", {})
                if _m.get("enabled") and _m.get("metrics"):
                    rule_lab_block["lifecycle"]["correlation_confidence"] = round(_m["metrics"]["roc_auc"] * 100, 1)
            except Exception:
                rule_lab_block = None
            try:
                import model_lab
                model_lab_block = model_lab.run_model_lab(STATE["df"], _gt)
            except Exception:
                model_lab_block = None
    try:
        benchmark = {"paysim": paysim_benchmark()}
    except Exception:
        benchmark = {"paysim": {"available": False}}
    try:
        import entity_resolution
        risk_map = {a: {"score": p.risk_score, "band": p.risk_band} for a, p in STATE["profiles"].items()}
        entities_block = entity_resolution.resolve(STATE["df"], risk_map)
        try:
            entities_block["persistence"] = entity_resolution.persistence_demo(STATE["df"], "entity_store.json")
        except Exception:
            pass
    except Exception:
        entities_block = None
    platform_block = None
    try:
        import streaming
        platform_block = {"streaming": streaming.demo(STATE["df"]), "architecture": streaming.ARCHITECTURE,
                          "scale": streaming.SCALE, "ha": streaming.HA, "api": streaming.API}
    except Exception:
        platform_block = None
    governance_block = None
    try:
        import model_governance as _mg
        if STATE.get("is_demo") and os.path.exists("ground_truth.json"):
            governance_block = _mg.run_governance(STATE["df"], _json.load(open("ground_truth.json")))
        elif STATE.get("df") is not None and len(STATE["profiles"]) <= 500:
            import web_payload as _wp4
            _gg = _wp4._truth_from_labels(STATE["df"])
            if _gg:
                governance_block = _mg.run_governance(STATE["df"], _gg)
    except Exception:
        governance_block = None
    operations_block = screening_block = evaluation_block = None
    _gt_for_ops = None
    if STATE.get("is_demo") and os.path.exists("ground_truth.json"):
        _gt_for_ops = _json.load(open("ground_truth.json"))
    elif STATE.get("df") is not None:
        try:
            import web_payload as _wp5
            _gt_for_ops = _wp5._truth_from_labels(STATE["df"])
        except Exception:
            _gt_for_ops = None
    try:
        import screening as _sc
        screening_block = _sc.run_screening(STATE["df"], STATE["report"], STATE["profiles"])
    except Exception:
        screening_block = None
    if _gt_for_ops:
        try:
            import operations as _op
            operations_block = _op.run_operations(STATE["df"], STATE["profiles"], STATE["report"], _gt_for_ops)
        except Exception:
            operations_block = None
        try:
            import evaluation as _ev
            if len(STATE["profiles"]) <= 400 or STATE.get("is_demo"):
                evaluation_block = (_ev.run_evaluation(STATE["df"], _gt_for_ops, None, model_lab_result=model_lab_block)
                                    if model_lab_block is not None else _ev.run_evaluation(STATE["df"], _gt_for_ops, None))
        except Exception:
            evaluation_block = None
    try:
        import realtime
        realtime_block = realtime.demo(STATE["df"])
    except Exception:
        realtime_block = None
    feedback_block = None
    if STATE.get("is_demo") and os.path.exists("ground_truth.json"):
        try:
            import feedback
            gt2 = _json.load(open("ground_truth.json"))
            feedback_block = feedback.run_feedback(STATE["df"], STATE["profiles"], gt2)
        except Exception:
            feedback_block = None
    elif STATE.get("df") is not None:
        try:
            import web_payload as _wp2, feedback as _fb2
            _gtf = _wp2._truth_from_labels(STATE["df"])
            if _gtf:
                feedback_block = _fb2.run_feedback(STATE["df"], STATE["profiles"], _gtf)
        except Exception:
            feedback_block = None
    try:
        import web_payload as _wp
        dataset_block = _wp._dataset_block(STATE["df"])
    except Exception:
        dataset_block = None
    model_stack_block = None
    try:
        import model_stack as _ms
        if STATE.get("is_demo") and os.path.exists("ground_truth.json"):
            model_stack_block = _ms.run_model_stack(STATE["df"], _json.load(open("ground_truth.json")))
        elif STATE.get("df") is not None:
            import web_payload as _wp3
            _gm = _wp3._truth_from_labels(STATE["df"])
            if _gm and len(STATE["profiles"]) <= 400:
                model_stack_block = _ms.run_model_stack(STATE["df"], _gm)
    except Exception:
        model_stack_block = None
    controls_block = None
    try:
        import control_framework as _cf
        _pre = {"entities": entities_block, "screening": screening_block, "realtime": realtime_block,
                "platform": platform_block, "model_stack": model_stack_block, "feedback": feedback_block,
                "operations": operations_block, "governance": governance_block}
        controls_block = _cf.run_control_framework(STATE["report"], _pre)
    except Exception:
        controls_block = None
    return {"report": STATE["report"], "graph": _graph_payload(), "alerts": alerts,
            "typologies": TYPOLOGIES, "intelligence": intelligence,
            "funnel": funnel, "benchmark": benchmark, "rule_lab": rule_lab_block,
            "model_lab": model_lab_block, "entities": entities_block, "realtime": realtime_block,
            "feedback": feedback_block, "dataset": dataset_block, "model_stack": model_stack_block,
            "platform": platform_block, "governance": governance_block,
            "operations": operations_block, "screening": screening_block, "evaluation": evaluation_block,
            "controls": controls_block}


def _payload_cached():
    """The full payload is expensive (~40s: model lab, governance, model stack, evaluation...).
    Build it once per loaded dataset and serve it from memory until the next upload."""
    if _PAYLOAD["built_for"] == _PAYLOAD["version"] and _PAYLOAD["data"] is not None:
        return _PAYLOAD["data"]
    with _PAYLOAD_LOCK:                # concurrent requests wait for one build, not start their own
        if _PAYLOAD["built_for"] != _PAYLOAD["version"] or _PAYLOAD["data"] is None:
            v = _PAYLOAD["version"]
            data = _payload()
            data["data_mode"] = "reference" if STATE.get("is_demo") else "uploaded"   # tells the page which label to show
            if v == _PAYLOAD["version"]:   # still the current dataset
                _PAYLOAD.update(data=data, built_for=v)
            return data
        return _PAYLOAD["data"]


def _no_data_message():
    if os.environ.get("PFA_ALLOW_UPLOAD", "1") != "1":
        return ("No data loaded, and uploads are disabled on this deployment. "
                "The dataset is loaded at start-up from PFA_CSV.")
    return "No data loaded. Start the server with a CSV, or upload one."


def _ls(path):
    try:
        return ", ".join(sorted(os.listdir(path))[:20]) or "(empty)"
    except Exception as e:  # noqa: BLE001
        return f"(cannot list: {e.__class__.__name__})"


_default = os.environ.get("PFA_CSV", "transactions.csv")
if os.path.exists(_default):
    _load(_default)
    import sys as _sys
    print(f"[startup] dataset loaded from {_default}: {len(STATE['df']):,} transactions", file=_sys.stderr, flush=True)
    if os.environ.get("PFA_PRECOMPUTE", "1") == "1":
        _payload_cached()              # warm the cache at start-up so the first user doesn't wait
elif "PFA_CSV" in os.environ:
    # A deployment that names its dataset must not start without it. Fail loudly, so the deploy reports
    # the problem and the logs show what the container can see, instead of serving an empty dashboard.
    import sys as _sys
    _parent = os.path.dirname(_default) or "."
    _grand = os.path.dirname(_parent) or "/"
    _msg = (f"[startup] PFA_CSV={_default} was not found. {_parent} contains: {_ls(_parent)}. "
            f"{_grand} contains: {_ls(_grand)}. Upload the extract to the bucket path in EXTRACT_OBJECT "
            "(./deploy/02_data_bucket.sh path/to/extract.csv), then restart the service.")
    print(_msg, file=_sys.stderr, flush=True)
    raise SystemExit(_msg)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/payload")
def api_payload():
    if STATE["report"] is None:
        return jsonify({"error": _no_data_message()}), 400
    return jsonify(_payload_cached())


@app.route("/api/report")
def api_report():
    if STATE["report"] is None:
        return jsonify({"error": _no_data_message()}), 400
    return jsonify(STATE["report"])


@app.route("/api/account/<path:acct>")
def api_account(acct):
    if STATE["G"] is None:
        return jsonify({"error": _no_data_message()}), 400
    if acct not in STATE["profiles"]:
        return jsonify({"error": "Unknown account."}), 404
    return jsonify(build_incident_alert(STATE["G"], STATE["profiles"], acct))


@app.route("/api/disposition", methods=["POST"])
def api_disposition():
    if STATE["df"] is None:
        return jsonify({"error": _no_data_message()}), 400
    body = request.get_json(force=True, silent=True) or {}
    acct, decision = body.get("account"), body.get("disposition")
    if acct not in STATE["profiles"] or decision not in ("confirmed_fraud", "false_positive", "pending"):
        return jsonify({"error": "Provide a valid account and disposition."}), 400
    log = STATE.setdefault("_dispositions", {})
    log[acct] = decision
    # confirmed labels accumulated so far become the retraining set
    labels = {a: (1 if d == "confirmed_fraud" else 0) for a, d in log.items() if d != "pending"}
    return jsonify({"recorded": True, "account": acct, "disposition": decision,
                    "confirmed_labels": len(labels)})


@app.route("/api/score", methods=["POST"])
def api_score():
    if STATE["df"] is None:
        return jsonify({"error": _no_data_message()}), 400
    import realtime
    if STATE.get("_rt_state") is None:
        STATE["_rt_state"] = realtime.build_state(STATE["df"])
    txn = request.get_json(force=True, silent=True) or {}
    return jsonify(realtime.score_transaction(txn, STATE["_rt_state"]))


@app.route("/api/score/batch", methods=["POST"])
def api_score_batch():
    if STATE["df"] is None:
        return jsonify({"error": _no_data_message()}), 400
    import realtime
    if STATE.get("_rt_state") is None:
        STATE["_rt_state"] = realtime.build_state(STATE["df"])
    body = request.get_json(force=True, silent=True) or {}
    txns = body.get("transactions", body if isinstance(body, list) else [])
    results = [realtime.score_transaction(t, STATE["_rt_state"]) for t in txns]
    return jsonify({"count": len(results), "results": results})


@app.route("/health")
def api_health():
    return jsonify({"status": "ok"})


@app.route("/ready")
def api_ready():
    ready = (STATE.get("df") is not None and STATE.get("report") is not None and
             (os.environ.get("PFA_PRECOMPUTE", "1") != "1" or _PAYLOAD["built_for"] == _PAYLOAD["version"]))
    return (jsonify({"status": "ready" if ready else "not-ready",
                     "models_loaded": ((STATE.get("report") or {}).get("model") or {}).get("enabled", False)}),
            200 if ready else 503)


_CASE_ACTIONS = {}


@app.route("/api/case-actions", methods=["GET", "POST"])
def api_case_actions():
    """Shared analyst dispositions. In production this is the case-management system."""
    global _CASE_ACTIONS
    if request.method == "POST":
        body = request.get_json(force=True, silent=True) or {}
        if isinstance(body, dict):
            _CASE_ACTIONS.update(body)
        return jsonify({"saved": len(_CASE_ACTIONS)})
    return jsonify(_CASE_ACTIONS)


@app.route("/api/overrides", methods=["GET", "POST"])
def api_overrides():
    path = "rule_overrides.json"
    if request.method == "POST":
        body = request.get_json(force=True, silent=True) or {}
        try:
            with open(path, "w") as fh:
                _json.dump(body, fh, indent=2)
            return jsonify({"saved": True, "count": len(body)})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    if os.path.exists(path):
        try:
            return jsonify(_json.load(open(path)))
        except Exception:
            return jsonify({})
    return jsonify({})


@app.route("/api/rule_remeasure", methods=["POST"])
def api_rule_remeasure():
    if not (STATE.get("is_demo") and os.path.exists("ground_truth.json")):
        return jsonify({"error": "Re-measure runs on the reference dataset with ground truth."}), 400
    body = request.get_json(force=True, silent=True) or {}
    rule_id, overrides = body.get("rule_id"), body.get("overrides") or {}
    try:
        import rule_lab
        gt = _json.load(open("ground_truth.json"))
        return jsonify(rule_lab.remeasure("transactions.csv", gt, rule_id, overrides))
    except Exception as e:
        return jsonify({"error": f"Re-measure failed: {e}"}), 500


@app.route("/api/upload", methods=["POST"])
def api_upload():
    # an upload replaces the dataset for every user of this instance, so production pilots turn it
    # off and load the client extract at start-up from a protected bucket instead (PFA_CSV)
    if os.environ.get("PFA_ALLOW_UPLOAD", "1") != "1":
        return jsonify({"error": "Uploads are disabled on this deployment. The dataset is loaded at start-up."}), 403
    if "file" not in request.files:
        return jsonify({"error": "No file part."}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "No file selected."}), 400
    try:
        raw = f.read().decode("utf-8")
        df = pd.read_csv(io.StringIO(raw))
        _load(df)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"Could not parse CSV: {e}"}), 400
    return jsonify(_payload_cached())


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        _load(sys.argv[1])
    # local use only. In production run behind gunicorn (see the deploy kit); debug must stay off
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")),
            debug=os.environ.get("FLASK_DEBUG") == "1")
