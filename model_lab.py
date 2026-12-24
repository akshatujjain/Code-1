"""
model_lab.py — the champion / challenger evaluation harness for the Agent.

This is the "prove it" layer for the model, mirroring what rule_lab.py does for the rules.
It builds the account feature store, holds out a stratified account sample that neither
model sees in training, and compares two models head-to-head on that unseen data:

  * Champion  — an interpretable, class-balanced logistic regression on the feature store
                (the transparent baseline the business already trusts).
  * Challenger — the anomaly-augmented, calibrated gradient-boosting model.

For each it reports discrimination (ROC-AUC, PR-AUC), calibration (Brier) and — crucially —
the operating point chosen by a cost model rather than by an arbitrary 0.5 cut: it sweeps
the threshold to minimise expected cost = false-positive review cost + missed-fraud loss.
That turns "we tuned it" into "we picked the point that costs the business least, and here
is the challenger's saving over the champion."
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

import feature_store as fsm
import advanced_model as am

# illustrative unit economics (GBP) — the point is the method, not the exact figures.
COST_FP = 12.0       # analyst time to review a false alert
COST_FN = 600.0      # expected loss from a missed fraudulent account
COST_REVIEW = 12.0   # a true positive is still reviewed before action


def _cost_opt(y, prob):
    """Sweep the threshold; return the operating point that minimises expected cost."""
    y = np.asarray(y)
    grid = np.unique(np.concatenate([[0.0], np.round(prob, 4), [1.0]]))
    best = None
    for t in grid:
        yhat = (prob >= t).astype(int)
        tp = int(((yhat == 1) & (y == 1)).sum())
        fp = int(((yhat == 1) & (y == 0)).sum())
        fn = int(((yhat == 0) & (y == 1)).sum())
        cost = fp * COST_FP + fn * COST_FN + tp * COST_REVIEW
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        if best is None or cost < best["expected_cost"]:
            best = {"threshold": round(float(t), 4), "precision": round(prec, 4),
                    "recall": round(rec, 4), "alerts": tp + fp, "tp": tp, "fp": fp, "fn": fn,
                    "expected_cost": round(float(cost), 2)}
    return best


def _eval(name, algo, prob_te, yte):
    return {
        "name": name, "algorithm": algo,
        "roc_auc": round(float(roc_auc_score(yte, prob_te)), 4),
        "pr_auc": round(float(average_precision_score(yte, prob_te)), 4),
        "brier": round(float(brier_score_loss(yte, prob_te)), 4),
        "op": _cost_opt(yte, prob_te),
    }


def run_model_lab(df, ground_truth, seed=7):
    fsb = fsm.build_features(df, ground_truth)
    X, y = fsb["X"], fsb["y"]
    if y is None or int(y.sum()) < 8:
        return None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=seed, stratify=y)

    champ = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)).fit(Xtr, ytr)
    p_champ = champ.predict_proba(Xte)[:, 1]

    chal = am.AdvancedModel().fit(Xtr, ytr)
    p_chal = chal.predict_proba(Xte)

    champ_r = _eval("Champion", "Logistic regression (balanced) on the feature store", p_champ, yte)
    chal_r = _eval("Challenger", getattr(chal, "algorithm", "gradient boosting").capitalize(), p_chal, yte)

    base, imp = am.permutation_importance_auc(chal, Xte, yte, repeats=5, seed=seed)
    lab = {c["name"]: c["label"] for c in fsb["catalog"]}
    importance = [{"feature": f, "label": lab.get(f, f), "importance": round(v, 4)} for f, v in imp[:8]]
    calibration = am.reliability_bins(yte, p_chal, bins=10)

    # example SHAP-style reason codes on the highest-risk accounts (challenger refit on all)
    chal_all = am.AdvancedModel().fit(X, y)
    p_all = chal_all.predict_proba(X)
    order = np.argsort(p_all)[::-1][:3]
    lab2 = dict(lab); lab2["anomaly_score"] = am.ANOMALY_META["label"]
    examples = []
    for i in order:
        acct = X.index[int(i)]
        bp, dr = chal_all.explain(X.loc[acct], k=4)
        examples.append({"account": str(acct), "prob": round(float(bp), 4),
                         "drivers": [{"label": lab2.get(f, f), "delta": round(float(d), 3)} for f, d in dr if d > 0]})

    csave = champ_r["op"]["expected_cost"] - chal_r["op"]["expected_cost"]
    delta = {
        "roc_auc": round(chal_r["roc_auc"] - champ_r["roc_auc"], 4),
        "pr_auc": round(chal_r["pr_auc"] - champ_r["pr_auc"], 4),
        "brier": round(chal_r["brier"] - champ_r["brier"], 4),
        "recall_gain": round(chal_r["op"]["recall"] - champ_r["op"]["recall"], 4),
        "cost_saving": round(csave, 2),
        "cost_saving_pct": round(100.0 * csave / champ_r["op"]["expected_cost"], 1) if champ_r["op"]["expected_cost"] else 0.0,
    }
    return {
        "champion": champ_r, "challenger": chal_r, "delta": delta,
        "cost_model": {"cost_fp": COST_FP, "cost_fn": COST_FN, "cost_review": COST_REVIEW},
        "calibration": calibration, "importance": importance, "examples": examples,
        "feature_store": {"n_features": X.shape[1], "categories": fsb["categories"],
                          "catalog": fsb["catalog"], "top_features": importance[:6]},
        "anomaly": {"contamination": am.AdvancedModel().contamination,
                    "note": "IsolationForest novelty score fed to the classifier as a feature "
                            "to catch out-of-distribution behaviour without labels."},
        "n_train": int(len(ytr)), "n_test": int(len(yte)), "n_test_pos": int(yte.sum()),
        "note": "Champion and challenger are trained on the same feature store and scored on the "
                "same held-out accounts. Operating points minimise expected cost, not an arbitrary cut.",
    }


if __name__ == "__main__":
    import json
    import fraud_engine as fe
    df = fe.load_transactions("transactions.csv")
    gt = json.load(open("ground_truth.json"))
    r = run_model_lab(df, gt)
    c, ch, d = r["champion"], r["challenger"], r["delta"]
    print(f"feature store: {r['feature_store']['n_features']} features | train {r['n_train']} / test {r['n_test']} ({r['n_test_pos']} fraud)")
    print(f"\n{'model':11s} {'ROC':>6s} {'PR':>6s} {'Brier':>6s} | {'thr':>5s} {'prec':>5s} {'rec':>5s} {'alerts':>6s} {'cost £':>8s}")
    for m in (c, ch):
        o = m["op"]
        print(f"{m['name']:11s} {m['roc_auc']:6.3f} {m['pr_auc']:6.3f} {m['brier']:6.3f} | {o['threshold']:5.2f} {o['precision']:5.2f} {o['recall']:5.2f} {o['alerts']:6d} {o['expected_cost']:8.0f}")
    print(f"\nchallenger vs champion: ROC {d['roc_auc']:+.3f}, PR {d['pr_auc']:+.3f}, recall {d['recall_gain']:+.3f}, cost saving £{d['cost_saving']:.0f} ({d['cost_saving_pct']:+.1f}%)")
    print("top challenger features:", ", ".join(f"{i['label']}" for i in r["importance"][:5]))
    print("example reason codes:", r["examples"][0]["account"], "->", ", ".join(f"{x['label']} ({x['delta']:+.2f})" for x in r["examples"][0]["drivers"]))
