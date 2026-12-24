"""
web_payload.py — assemble the dashboard payload from a CSV, shared by the offline
build (build_standalone.py) and the in-browser Pyodide analysis, so both paths produce
an identical structure (report + graph + incident alerts + intelligence).

The funnel and benchmark blocks are demo/benchmark extras and are added by the caller;
this builds the core payload that works for any uploaded native or PaySim CSV.
"""
import fraud_engine as fe
import pandas as pd
from fraud_engine import build_incident_alert, TYPOLOGIES
from intelligence import build_intelligence_block


def _truth_from_labels(df):
    """Derive account-level ground truth from an uploaded isFraud label column.

    An account is treated as fraud if it SENT at least one labelled-fraud transaction
    (victims, mules, structurers, ATO accounts all send), or if it ONLY ever received
    fraud (a dedicated collector / payout account). Accounts that also received clean
    money are excluded, so legitimate counterparties of a fraud account aren't mislabelled.
    """
    if "isFraud" not in df.columns:
        return None
    y = pd.to_numeric(df["isFraud"], errors="coerce").fillna(0).astype(int)
    if y.nunique() < 2:
        return None
    fr = df[y == 1]
    senders = set(fr["sender_acct"].astype(str))
    fraud_recips = set(fr["recipient_acct"].astype(str))
    legit_recips = set(df[y == 0]["recipient_acct"].astype(str))
    truth = sorted(senders | (fraud_recips - legit_recips))
    return {"uploaded_confirmed_fraud": truth} if len(truth) >= 8 else None


def _dataset_block(df, max_rows=250):
    """A raw-transaction sample for on-screen inspection in the Dataset tab."""
    import pandas as pd
    cols = [c for c in ["txn_id", "ts", "sender_acct", "recipient_acct", "value", "channel",
                        "device_new", "cross_border", "bio_match", "device_rep_bad",
                        "recip_shared_mule", "cross_inst_fraud", "isFraud"] if c in df.columns]
    d = df[cols].head(max_rows).copy()
    if "ts" in d:
        d["ts"] = d["ts"].astype(str)
    if "value" in d:
        d["value"] = d["value"].round(2)
    d = d.where(pd.notnull(d), "")
    rows = []
    for row in d.itertuples(index=False):
        rows.append([(x.item() if hasattr(x, "item") else x) for x in row])
    return {"columns": cols, "rows": rows, "total": int(len(df)), "shown": int(len(d))}


class StagedRun:
    """Runs the payload build one stage at a time.

    build_payload() below simply drives every stage in order, so this class is the single
    source of truth: there is no separate "staged" code path that could drift from the
    normal one. A UI can instead call the stages one by one (see staged_* helpers) and
    paint progress between them, because control returns to the caller after each stage.
    """

    STAGES = [
        ("ingest", "Ingest & validation"),
        ("graph", "Graph builder"),
        ("typo", "Account profiling"),
        ("model", "Feature store & model"),
        ("score", "Typology detection & scoring"),
        ("report", "Report & case assembly"),
        ("intel", "Intelligence layer"),
        ("alerts", "Alert & graph assembly"),
        ("entity", "Entity resolution"),
        ("stream", "Streaming reference"),
        ("rlab", "Rule lab"),
        ("mlab", "Model lab"),
        ("fb", "Feedback loop"),
        ("stack", "Model stack"),
        ("gov", "Model governance"),
        ("ops", "Operations"),
        ("evalr", "Evaluation"),
        ("rtime", "Real-time decisioning"),
        ("screen", "AML screening"),
        ("dataset", "Dataset sample"),
        ("customrules", "Declarative rules"),
        ("controls", "Control framework"),
    ]

    def __init__(self, csv_path_or_df, ground_truth=None, overrides=None):
        self.src = csv_path_or_df
        self.gt = ground_truth
        self.overrides = overrides or {}
        self.applied = {}
        self.cfg = self._edited_config()
        self.out = {}
        self._gt2 = False          # False = not yet derived
        self.df = self.G = self.profiles = self.report = None
        self.model_acc = self.model_block = None

    def _edited_config(self):
        """Apply analyst rule overrides to the engine config for the duration of this run.

        Overrides are CONFIG field names -> values, the same contract rule_lab.remeasure uses,
        so a threshold an analyst tunes in the Rule remediation tab re-scores the whole
        pipeline rather than only re-measuring that rule in isolation.
        """
        import dataclasses
        clean = {}
        for k, v in (self.overrides or {}).items():
            cur = getattr(fe.CONFIG, k, None)
            if cur is None:
                continue
            try:
                clean[k] = type(cur)(v)
            except Exception:
                continue
        self.applied = clean
        return dataclasses.replace(fe.CONFIG, **clean) if clean else fe.CONFIG

    # ---- helpers ----
    def _labels(self):
        """Derive truth from an uploaded isFraud column (once). None on the bake path."""
        if self._gt2 is False:
            self._gt2 = None if self.gt is not None else (_truth_from_labels(self.df) or None)
        return self._gt2

    def _skip_labs(self):
        return self._labels() is None

    def _n(self):
        return len(self.profiles or {})

    # ---- stages ----
    def st_ingest(self):
        self.df = fe.load_transactions(self.src)
        return {"rows": int(len(self.df)), "cols": int(self.df.shape[1]),
                "labelled": bool("isFraud" in self.df.columns and self.df["isFraud"].nunique() > 1)}

    def st_graph(self):
        self.G = fe.build_graph(self.df)
        return {"nodes": int(self.G.number_of_nodes()), "edges": int(self.G.number_of_edges())}

    def st_typo(self):
        # behavioural / graph profile per account; typology flags are assigned during scoring
        self.profiles = fe.extract_profiles(self.G, self.cfg)
        return {"accounts": len(self.profiles)}

    def st_model(self):
        self.model_acc, self.model_block = None, None
        if "isFraud" in self.df.columns and self.df["isFraud"].nunique() > 1:
            try:
                import model as fraud_model
                bundle = fraud_model.train_and_score(self.df, self.df["isFraud"].astype(int).values)
                self.model_acc = fraud_model.account_scores(bundle)
                self.model_block = {
                    "enabled": True, "algorithm": bundle["algorithm"], "metrics": bundle["metrics"],
                    "importance": bundle["importance"], "pr_curve": bundle["pr_curve"],
                    "baseline_pr": round(float(self.df["isFraud"].mean()), 4),
                    "naive_rule": fe._naive_rule_contrast(self.df),
                    "chain": {"weights": {"rules": 0.45, "network": 0.15, "model": 0.40},
                              "agreement_bonus": 8,
                              "note": "Final risk score blends the typology rule score, the network-centrality "
                                      "score and the learned model score; when strong rule triggers and a high "
                                      "model probability agree, a corroboration bonus is added."}}
            except Exception as e:
                self.model_block = {"enabled": False, "error": str(e)}
        m = self.model_block or {}
        return {"trained": bool(m.get("enabled")),
                "roc_auc": (m.get("metrics") or {}).get("roc_auc"),
                "algorithm": m.get("algorithm")}

    def st_score(self):
        self.profiles = fe.score_accounts(self.G, self.profiles, self.cfg, model_acc=self.model_acc)
        bands, hits = {}, set()
        for p in self.profiles.values():
            bands[p.risk_band] = bands.get(p.risk_band, 0) + 1
            for typ in (getattr(p, "typologies", []) or []):
                hits.add(typ)
        return {"patterns": len(hits), "critical": bands.get("Critical", 0), "high": bands.get("High", 0),
                "medium": bands.get("Medium", 0), "low": bands.get("Low", 0)}

    def st_report(self):
        self.report = fe.build_report(self.df, self.G, self.profiles)
        self.report["model"] = self.model_block or {"enabled": False}
        self.out["report"] = self.report
        fc = self.report.get("flagged_counts", {})
        return {"flagged": fc.get("total"), "cases": self.report.get("case_count"),
                "alerts": self.report.get("alert_count")}

    def st_intel(self):
        self.out["intelligence"] = build_intelligence_block(self.profiles, self.report, self.gt)
        i = self.out["intelligence"] or {}
        return {"stages_unlocked": len(i.get("stages_unlocked") or []), "sources": len(i.get("sources") or [])}

    def st_alerts(self):
        G, profiles = self.G, self.profiles
        flagged = {a for a, p in profiles.items() if p.risk_band in ("Critical", "High", "Medium")}
        keep = set(flagged)
        for a in flagged:
            keep.update(v for _, v in G.out_edges(a))
            keep.update(u for u, _ in G.in_edges(a))
        nodes = [{"id": a, "label": a[-6:], "bic": profiles[a].bic, "risk": profiles[a].risk_score,
                  "band": profiles[a].risk_band, "typologies": profiles[a].typologies} for a in sorted(keep)]
        agg = {}
        for u, v, d in G.edges(data=True):
            if u in keep and v in keep:
                k = (u, v)
                agg.setdefault(k, {"source": u, "target": v, "value": 0.0, "count": 0})
                agg[k]["value"] += d["value"]
                agg[k]["count"] += 1
        edges = [{**e, "value": round(e["value"], 2)} for e in agg.values()]
        self.out["graph"] = {"nodes": nodes, "edges": edges}
        self.out["alerts"] = {a: build_incident_alert(G, profiles, a) for a in sorted(flagged)}
        return {"nodes": len(nodes), "edges": len(edges), "alerts": len(self.out["alerts"])}

    def st_entity(self):
        try:
            import entity_resolution
            risk_map = {a: {"score": p.risk_score, "band": p.risk_band} for a, p in self.profiles.items()}
            ent = entity_resolution.resolve(self.df, risk_map)
            try:
                ent["persistence"] = entity_resolution.persistence_demo(self.df, "entity_store.json")
            except Exception:
                pass
            self.out["entities"] = ent
        except Exception:
            self.out["entities"] = None
        s = (self.out.get("entities") or {}).get("summary", {})
        return {"entities": s.get("n_entities"), "rings": s.get("n_multi"), "fuzzy": s.get("fuzzy_links")}

    def st_stream(self):
        try:
            import streaming
            self.out["platform"] = {"streaming": streaming.demo(self.df), "architecture": streaming.ARCHITECTURE,
                                    "scale": streaming.SCALE, "ha": streaming.HA, "api": streaming.API}
        except Exception:
            self.out["platform"] = None
        s = ((self.out.get("platform") or {}).get("streaming") or {})
        return {"tps": s.get("throughput_tps"), "p99": (s.get("latency") or {}).get("p99")}

    def st_rlab(self):
        self.out["rule_lab"] = None
        if not self._skip_labs():
            try:
                import rule_lab as _rl
                b = _rl.build_rule_lab(self.src, self._labels())
                _m = self.report.get("model", {})
                if _m.get("enabled") and _m.get("metrics"):
                    b["lifecycle"]["correlation_confidence"] = round(_m["metrics"]["roc_auc"] * 100, 1)
                self.out["rule_lab"] = b
            except Exception:
                self.out["rule_lab"] = None
        return {"rules": len(((self.out.get("rule_lab") or {}).get("rules") or []))}

    def st_mlab(self):
        self.out["model_lab"] = None
        if not self._skip_labs():
            try:
                import model_lab as _ml
                self.out["model_lab"] = _ml.run_model_lab(self.df, self._labels())
            except Exception:
                self.out["model_lab"] = None
        c = ((self.out.get("model_lab") or {}).get("challenger") or {})
        return {"challenger_roc": c.get("roc_auc")}

    def st_fb(self):
        self.out["feedback"] = None
        if not self._skip_labs():
            try:
                import feedback as _fb
                self.out["feedback"] = _fb.run_feedback(self.df, self.profiles, self._labels())
            except Exception:
                self.out["feedback"] = None
        s = ((self.out.get("feedback") or {}).get("summary") or {})
        return {"confirmed": s.get("confirmed"), "reviewed": s.get("reviewed")}

    def st_stack(self):
        self.out["model_stack"] = None
        if not self._skip_labs():
            try:
                import model_stack as _ms
                self.out["model_stack"] = _ms.run_model_stack(self.df, self._labels()) if self._n() <= 400 else None
            except Exception:
                self.out["model_stack"] = None
        s = ((self.out.get("model_stack") or {}).get("stack") or {})
        return {"roc_auc": s.get("roc_auc"), "members": len(((self.out.get("model_stack") or {}).get("members") or []))}

    def st_gov(self):
        self.out["governance"] = None
        if not self._skip_labs():
            try:
                import model_governance as _mg
                self.out["governance"] = _mg.run_governance(self.df, self._labels()) if self._n() <= 500 else None
            except Exception:
                self.out["governance"] = None
        return {"verdict": ((self.out.get("governance") or {}).get("validation") or {}).get("verdict")}

    def st_ops(self):
        self.out["operations"] = None
        if not self._skip_labs():
            try:
                import operations as _op
                self.out["operations"] = _op.run_operations(self.df, self.profiles, self.report, self._labels()) if self._n() <= 600 else None
            except Exception:
                self.out["operations"] = None
        th = ((self.out.get("operations") or {}).get("thresholds") or {})
        return {"optimum": (th.get("optimum") or {}).get("threshold")}

    def st_evalr(self):
        self.out["evaluation"] = None
        if not self._skip_labs():
            try:
                import evaluation as _ev
                self.out["evaluation"] = (_ev.run_evaluation(self.df, self._labels(), None,
                                                              model_lab_result=self.out.get("model_lab"))
                                           if self._n() <= 400 else None)
            except Exception:
                self.out["evaluation"] = None
        m = ((self.out.get("evaluation") or {}).get("summary") or {})
        return {"precision": m.get("precision"), "recall": m.get("recall")}

    def st_rtime(self):
        try:
            import realtime as _rt
            self.out["realtime"] = _rt.demo(self.df)
        except Exception:
            self.out["realtime"] = None
        return {"p50": ((self.out.get("realtime") or {}).get("latency") or {}).get("p50")}

    def st_screen(self):
        try:
            import screening as _sc
            self.out["screening"] = _sc.run_screening(self.df, self.report, self.profiles)
        except Exception:
            self.out["screening"] = None
        s = ((self.out.get("screening") or {}).get("sanctions") or {})
        return {"matches": s.get("potential_matches"), "escalated": s.get("escalated")}

    def st_dataset(self):
        self.out["dataset"] = _dataset_block(self.df)
        return {"rows": len(((self.out.get("dataset") or {}).get("rows") or []))}

    def st_customrules(self):
        try:
            import rule_spec as _rs
            rules = _rs.load_rules("custom_rules.json")
            if not rules:
                self.out["custom_rules"] = None
            else:
                truth = None
                gt = self._labels() if self.gt is None else self.gt
                if gt:
                    truth = {str(x) for k, v in gt.items() if isinstance(v, list) and "benign" not in k for x in v}
                self.out["custom_rules"] = _rs.run_rules(self.df, rules, truth)
        except Exception:
            self.out["custom_rules"] = None
        s = ((self.out.get("custom_rules") or {}).get("summary") or {})
        return {"defined": s.get("defined"), "ready": s.get("ready"), "flagged": s.get("accounts_flagged")}

    def st_controls(self):
        try:
            import control_framework as _cf
            self.out["controls"] = _cf.run_control_framework(self.report, self.out)
        except Exception:
            self.out["controls"] = None
        s = ((self.out.get("controls") or {}).get("summary") or {})
        return {"controls": s.get("total"), "operated": s.get("operated"), "evidenced": s.get("evidenced")}

    # ---- driver ----
    def run(self, stage_id):
        meta = getattr(self, "st_" + stage_id)()
        return {} if meta is None else meta

    def skipped(self, stage_id):
        """True when this stage will produce nothing because the feed has no labels."""
        return stage_id in ("rlab", "mlab", "fb", "stack", "gov", "ops", "evalr") and self._skip_labs()

    def payload(self):
        p = dict(self.out)
        p.setdefault("typologies", TYPOLOGIES)
        p["typologies"] = TYPOLOGIES
        p["overrides"] = {"applied": dict(self.applied), "count": len(self.applied),
                          "note": "The whole pipeline was re-scored with these analyst overrides."} if self.applied else None
        p["funnel"] = None
        p["benchmark"] = {"paysim": {"available": False}}
        return p


# ---- helpers so a browser UI can drive the stages one at a time ----
_RUN = {}


def staged_stages():
    return [[sid, label] for sid, label in StagedRun.STAGES]


def staged_begin(csv_path_or_df, ground_truth=None, overrides=None):
    _RUN["r"] = StagedRun(csv_path_or_df, ground_truth, overrides)
    return {"stages": len(StagedRun.STAGES)}


def staged_run(stage_id):
    r = _RUN.get("r")
    if r is None:
        raise RuntimeError("staged_begin() must be called first")
    meta = r.run(stage_id)
    meta = dict(meta)
    meta["_skipped"] = bool(r.skipped(stage_id))
    return meta


def staged_payload():
    return _RUN["r"].payload()


def build_payload(csv_path_or_df, ground_truth=None, overrides=None):
    """Assemble the full UI payload by running every stage in order."""
    r = StagedRun(csv_path_or_df, ground_truth, overrides)
    for sid, _label in StagedRun.STAGES:
        r.run(sid)
    return r.payload()
