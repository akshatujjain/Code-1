"""
showcase.py — build-time analytics that don't belong in the live engine:

  * detection_funnel(): the layered story — rules only vs +model vs +intelligence,
    measured at the alert threshold against ground truth. Shows each layer's lift.
  * paysim_benchmark(): runs the pipeline on the PaySim benchmark sample and returns the
    model's performance + a couple of worked reason-code examples, as the explainability
    exemplar (human-readable balance / type fields).
"""
import json
import fraud_engine as fe
import intelligence as intel_mod


def _truth(ground_truth):
    t = set()
    for k, v in (ground_truth or {}).items():
        if k == "merchants_benign":
            continue
        t.update(v if isinstance(v, list) else [v])
    return t


def detection_funnel(csv_path, ground_truth, alert_threshold=45):
    truth = _truth(ground_truth)
    gtn = len(truth)
    df = fe.load_transactions(csv_path)
    G = fe.build_graph(df)

    def stats(profiles):
        al = {a for a, p in profiles.items() if p.risk_score >= alert_threshold}
        caught = len(truth & al)
        return {"alerts": len(al), "caught": caught,
                "recall": round(caught / gtn, 4) if gtn else 0.0,
                "precision": round(caught / len(al), 4) if al else 0.0}

    rules_only = stats(fe.score_accounts(G, fe.extract_profiles(G), fe.CONFIG, model_acc=None))

    model_acc = None
    if "isFraud" in df.columns and df["isFraud"].nunique() > 1:
        import model as fm
        b = fm.train_and_score(df, df["isFraud"].astype(int).values)
        model_acc = fm.account_scores(b)
    plus_model_profiles = fe.score_accounts(G, fe.extract_profiles(G), fe.CONFIG, model_acc=model_acc)
    plus_model = stats(plus_model_profiles)

    report = fe.build_report(df, G, plus_model_profiles)
    intel = intel_mod.build_intelligence_block(plus_model_profiles, report, ground_truth)
    e = intel["uplift"]["enriched"]
    plus_intel = {"alerts": e["alerts"], "caught": e["caught_alerts"],
                  "recall": round(e["caught_alerts"] / gtn, 4) if gtn else 0.0,
                  "precision": round(e.get("alert_precision", 0.0), 4)}

    return {
        "ground_truth_total": gtn, "alert_threshold": alert_threshold,
        "stages": [
            {"name": "Rules only", "desc": "Typology + network scoring alone", **rules_only},
            {"name": "+ Model (chained)", "desc": "Learned model score fused with the rules", **plus_model},
            {"name": "+ Consortium intelligence", "desc": "External data enrichment on top", **plus_intel},
        ],
    }


def paysim_benchmark(csv_path="paysim_sample.csv", n_features=7, n_samples=3):
    """Run the pipeline on the PaySim benchmark and return the model showcase."""
    try:
        df, G, profiles, report = fe.run_pipeline(csv_path)
    except Exception as e:
        return {"available": False, "error": str(e)}
    m = report.get("model") or {}
    if not m.get("enabled"):
        return {"available": False}

    # a few worked reason-code examples: highest-probability accounts that are truly fraud
    fraud_actors = set(df.loc[df["isFraud"] == 1, "sender_acct"]) | \
        set(a for a in df.loc[df["isFraud"] == 1, "recipient_acct"] if not str(a).startswith("M"))
    ranked = sorted(report["top_suspects"], key=lambda s: s.get("model_prob", 0), reverse=True)
    samples = []
    for s in ranked:
        if s["account"] in fraud_actors and s.get("model_drivers"):
            samples.append({
                "account": s["account"], "lfi": s["lfi"],
                "model_prob": s["model_prob"], "risk_score": s["risk_score"],
                "typologies": s["typologies"],
                "drivers": s["model_drivers"][:4],
            })
        if len(samples) >= n_samples:
            break

    return {
        "available": True,
        "dataset": "PaySim (synthetic mobile-money benchmark)",
        "n_txns": report["total_transactions"], "n_accounts": report["total_accounts"],
        "fraud_txns": int(df["isFraud"].sum()),
        "baseline_pr": m.get("baseline_pr"),
        "algorithm": m["algorithm"],
        "metrics": m["metrics"],
        "importance": m["importance"][:n_features],
        "pr_curve": m["pr_curve"],
        "naive_rule": m["naive_rule"],
        "samples": samples,
    }


if __name__ == "__main__":
    gt = json.load(open("ground_truth.json"))
    f = detection_funnel("transactions.csv", gt)
    print("FUNNEL:")
    for s in f["stages"]:
        print(f"  {s['name']:28s} alerts={s['alerts']:>3} recall={s['recall']*100:5.1f}% precision={s['precision']*100:5.1f}%")
    b = paysim_benchmark()
    print("\nPAYSIM BENCHMARK available:", b.get("available"),
          "| ROC-AUC", b.get("metrics", {}).get("roc_auc"),
          "| samples", len(b.get("samples", [])))
