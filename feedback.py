"""
feedback.py — the confirmed-outcome feedback loop for the Agent.

A production fraud engine improves only if it learns from what analysts actually confirm.
This module closes that loop:

    alert  ->  analyst disposition  ->  label store  ->  retrain  ->  sharper alerts

It records a **disposition** per flagged account (confirmed fraud / false positive /
pending), turns the confirmed dispositions into the labels the model retrains on, and
measures **per-typology precision against those confirmed outcomes** — the operational
precision the business feels, distinct from the ground-truth lift in the rule lab. It also
plots the retraining learning curve: model performance as a function of how many confirmed
labels have accumulated, demonstrating that the loop pays off.

In the demo the dispositions are simulated from ground truth (with a little analyst noise
and realistic review coverage by risk band); in production they are the real decisions
recorded on each alert, and ground truth is never available — the dispositions ARE the
label source.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

REVIEW_COVERAGE = {"Critical": 0.95, "High": 0.80, "Medium": 0.55}
ANALYST_ERROR = 0.03


def _truth_accounts(gt):
    acc = set()
    for k, v in (gt or {}).items():
        if k == "merchants_benign":
            continue
        if isinstance(v, (list, tuple, set)):
            acc.update(str(x) for x in v)
        elif v is not None:
            acc.add(str(v))
    return acc


def simulate_dispositions(profiles, truth, seed=7):
    rng = np.random.default_rng(seed)
    disp = []
    for a, p in profiles.items():
        if p.risk_band not in REVIEW_COVERAGE:
            continue
        reviewed = rng.random() < REVIEW_COVERAGE[p.risk_band]
        is_fraud = str(a) in truth
        if not reviewed:
            d = "pending"
        else:
            label = is_fraud
            if rng.random() < ANALYST_ERROR:      # occasional analyst error
                label = not label
            d = "confirmed_fraud" if label else "false_positive"
        disp.append({"account": str(a), "band": p.risk_band, "score": p.risk_score,
                     "typologies": list(p.typologies), "is_fraud": is_fraud, "disposition": d})
    return disp


def per_typology_precision(disp, typologies):
    agg = {}
    for d in disp:
        for t in d["typologies"]:
            s = agg.setdefault(t, {"confirmed": 0, "fp": 0, "pending": 0})
            if d["disposition"] == "confirmed_fraud":
                s["confirmed"] += 1
            elif d["disposition"] == "false_positive":
                s["fp"] += 1
            else:
                s["pending"] += 1
    rows = []
    for t, s in agg.items():
        reviewed = s["confirmed"] + s["fp"]
        prec = round(s["confirmed"] / reviewed, 3) if reviewed else None
        rows.append({"typology": t, "label": typologies.get(t, {}).get("label", t),
                     "short": typologies.get(t, {}).get("short", t),
                     "alerts": reviewed + s["pending"], "confirmed": s["confirmed"],
                     "fp": s["fp"], "pending": s["pending"], "reviewed": reviewed,
                     "precision": prec})
    rows.sort(key=lambda r: (r["alerts"], -(r["precision"] if r["precision"] is not None else 0)), reverse=True)
    return rows


def _fit_curve_model(Xtr, ytr, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    for fac in (lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=seed),
                lambda: GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=seed),
                lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))):
        try:
            return fac().fit(Xtr, ytr)
        except Exception:
            continue
    return None


def retraining_curve(df, disp, seed=7):
    import feature_store as fsm
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score, average_precision_score
    labelled = {d["account"]: (1 if d["disposition"] == "confirmed_fraud" else 0)
                for d in disp if d["disposition"] in ("confirmed_fraud", "false_positive")}
    X = fsm.build_features(df)["X"]
    acc = [a for a in X.index if a in labelled]
    if len(acc) < 40:
        return {"points": [], "n_labelled": len(acc), "n_test": 0}
    Xl = X.loc[acc]
    yl = np.array([labelled[a] for a in acc])
    Xtr, Xte, ytr, yte = train_test_split(Xl, yl, test_size=0.30, random_state=seed, stratify=yl)
    n_total = len(Xtr)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_total)
    pts = []
    for n in sorted(set([min(k, n_total) for k in (25, 45, 75, 115, 160, n_total)])):
        idx = order[:n]
        if len(set(ytr[idx])) < 2:
            continue
        clf = _fit_curve_model(Xtr.iloc[idx], ytr[idx], seed)
        if clf is None:
            continue
        p = clf.predict_proba(Xte)[:, 1]
        pts.append({"n": int(n), "roc_auc": round(float(roc_auc_score(yte, p)), 4),
                    "pr_auc": round(float(average_precision_score(yte, p)), 4)})
    return {"points": pts, "n_labelled": len(acc), "n_test": int(len(yte))}


def run_feedback(df, profiles, ground_truth, seed=7):
    import fraud_engine as fe
    truth = _truth_accounts(ground_truth)
    disp = simulate_dispositions(profiles, truth, seed)
    n = len(disp)
    conf = sum(1 for d in disp if d["disposition"] == "confirmed_fraud")
    fp = sum(1 for d in disp if d["disposition"] == "false_positive")
    pend = sum(1 for d in disp if d["disposition"] == "pending")
    reviewed = conf + fp
    typ = per_typology_precision(disp, fe.TYPOLOGIES)
    worst = min((r for r in typ if r["reviewed"] >= 3 and r["precision"] is not None),
                key=lambda r: r["precision"], default=None)
    try:
        curve = retraining_curve(df, disp, seed)
    except Exception:
        curve = {"points": [], "n_labelled": 0, "n_test": 0}
    lift = None
    if len(curve["points"]) >= 2:
        lift = round(curve["points"][-1]["roc_auc"] - curve["points"][0]["roc_auc"], 4)
    return {
        "summary": {"flagged": n, "reviewed": reviewed, "confirmed": conf, "false_positive": fp,
                    "pending": pend, "coverage": round(reviewed / n, 3) if n else 0,
                    "overall_precision": round(conf / reviewed, 3) if reviewed else None},
        "per_typology": typ,
        "worst_typology": worst,
        "retraining": {**curve, "roc_gain": lift},
        "note": "Dispositions are simulated from ground truth for the demo; in production they are the "
                "analyst decisions recorded on each alert, and confirmed outcomes are the only labels the "
                "model retrains on. Per-typology precision is measured against those confirmed outcomes.",
    }


if __name__ == "__main__":
    import json
    import fraud_engine as fe
    df, G, profiles, report = fe.run_pipeline("transactions.csv")
    gt = json.load(open("ground_truth.json"))
    r = run_feedback(df, profiles, gt)
    s = r["summary"]
    print(f"flagged {s['flagged']} | reviewed {s['reviewed']} ({s['coverage']:.0%}) | confirmed {s['confirmed']} "
          f"| FP {s['false_positive']} | pending {s['pending']} | overall precision {s['overall_precision']:.0%}")
    print("\nper-typology precision (against confirmed outcomes):")
    for t in r["per_typology"]:
        p = f"{t['precision']:.0%}" if t["precision"] is not None else "  -"
        print(f"  {t['short']:18s} alerts={t['alerts']:3d}  confirmed={t['confirmed']:3d}  fp={t['fp']:3d}  pending={t['pending']:3d}  precision={p}")
    if r["worst_typology"]:
        print(f"\ntuning target (lowest precision): {r['worst_typology']['short']} at {r['worst_typology']['precision']:.0%}")
    print("\nretraining learning curve (held-out, labels = confirmed dispositions):")
    for p in r["retraining"]["points"]:
        print(f"  {p['n']:4d} labels -> ROC-AUC {p['roc_auc']:.3f}  PR-AUC {p['pr_auc']:.3f}")
    print(f"ROC-AUC gain from {r['retraining']['points'][0]['n']}->{r['retraining']['points'][-1]['n']} labels: {r['retraining']['roc_gain']:+.3f}")
