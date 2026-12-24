"""
advanced_model.py — the challenger model for the Accenture Payments Fraud Agent.

A gradient-boosted decision-tree ensemble (sklearn HistGradientBoosting — the same family
as XGBoost / LightGBM, chosen because it ships in the standard stack) with:

  * an unsupervised anomaly layer (IsolationForest) whose novelty score is fed in as an
    extra feature, so the model can catch out-of-distribution behaviour that has no labels
    yet — the perennial problem of scarce, late fraud labels;
  * probability calibration (isotonic / Platt) so the score is a trustworthy probability,
    not just a ranking; and
  * local, model-faithful reason codes. `shap` is not in the offline stack, so we use an
    occlusion attribution — hold each feature at the population baseline and measure how far
    the prediction moves — which gives signed per-feature drivers with the same interface a
    TreeSHAP explainer would. Swap in `shap.TreeExplainer` when the library is available.

The interpretable logistic model in model.py remains the in-product baseline; this is the
higher-capacity challenger evaluated head-to-head in model_lab.py.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                              GradientBoostingClassifier, RandomForestClassifier)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ANOMALY_META = {"name": "anomaly_score", "label": "Isolation-forest anomaly score",
                "category": "Anomaly", "desc": "Unsupervised novelty score from the anomaly layer."}


def _candidates(seed):
    """Preferred gradient-boosting first, then progressively simpler models that are
    guaranteed to run in constrained runtimes (e.g. scikit-learn compiled for WASM)."""
    return [
        ("gradient boosting (histogram)", lambda: HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=12,
            l2_regularization=1.0, class_weight="balanced", random_state=seed)),
        ("gradient boosting", lambda: GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.08, random_state=seed)),
        ("random forest", lambda: RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", random_state=seed, n_jobs=1)),
        ("logistic regression", lambda: make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))),
    ]


class AdvancedModel:
    """Anomaly-augmented, calibrated gradient-boosting fraud model with occlusion reason
    codes. Anomaly layer, calibration and the classifier all degrade gracefully so the
    model still fits when a component is unavailable in the runtime."""

    def __init__(self, contamination=0.15, seed=7):
        self.contamination = contamination
        self.seed = seed
        self.iso = None
        self.calibrated = False

    def fit(self, X: pd.DataFrame, y):
        self.feat = list(X.columns)
        yv = np.asarray(y).astype(int)
        try:
            self.iso = IsolationForest(n_estimators=200, contamination=self.contamination,
                                       random_state=self.seed).fit(X.values)
        except Exception:
            self.iso = None
        Xa = self._aug(X)
        self.aug_names = list(Xa.columns)
        self.medians = Xa.median()
        last = None
        for name, fac in _candidates(self.seed):
            try:
                try:
                    method = "isotonic" if yv.sum() >= 30 else "sigmoid"
                    self.model = CalibratedClassifierCV(fac(), method=method, cv=3).fit(Xa.values, yv)
                    self.calibrated = True
                except Exception:
                    self.model = fac().fit(Xa.values, yv)
                    self.calibrated = False
                self.algorithm = (name + (", calibrated" if self.calibrated else "")
                                  + (", anomaly-augmented" if self.iso is not None else ""))
                return self
            except Exception as e:
                last = e
                continue
        raise last

    def _aug(self, X: pd.DataFrame):
        Xa = X[self.feat].copy()
        if self.iso is not None:
            Xa["anomaly_score"] = -self.iso.decision_function(X[self.feat].values)  # higher = more anomalous
        return Xa

    def predict_proba(self, X: pd.DataFrame):
        return self.model.predict_proba(self._aug(X).values)[:, 1]

    def explain(self, xrow: pd.Series, k=5):
        """Occlusion attribution: signed Δprob when each feature is held at the baseline."""
        Xa = self._aug(pd.DataFrame([xrow])[self.feat])
        base_p = float(self.model.predict_proba(Xa.values)[0, 1])
        row = Xa.values.copy()
        # one occluded copy of the row per feature, scored in a single call rather than one
        # call per feature (identical result: the model scores each row independently)
        occ = np.repeat(row, len(self.aug_names), axis=0)
        for j, f in enumerate(self.aug_names):
            occ[j, j] = self.medians[f]
        probs = self.model.predict_proba(occ)[:, 1]
        deltas = [(f, base_p - float(probs[j])) for j, f in enumerate(self.aug_names)]
        deltas.sort(key=lambda t: t[1], reverse=True)
        return base_p, deltas[:k]


def reliability_bins(y_true, prob, bins=10):
    """Calibration curve: mean predicted vs observed fraud rate per probability bin."""
    y_true = np.asarray(y_true)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for i in range(bins):
        m = (prob >= edges[i]) & (prob < edges[i + 1] if i < bins - 1 else prob <= edges[i + 1] + 1e-9)
        if m.sum() == 0:
            continue
        out.append({"pred": round(float(prob[m].mean()), 4),
                    "obs": round(float(y_true[m].mean()), 4),
                    "n": int(m.sum())})
    return out


def permutation_importance_auc(model, X: pd.DataFrame, y, repeats=5, seed=7, max_rows=20000):
    """Manual permutation importance = drop in ROC-AUC when a raw feature is shuffled.

    The permutations are generated in exactly the original order from the same seed, so the
    result is identical to scoring them one at a time. They are scored in large batches
    instead, because each predict call carries a fixed overhead (the anomaly layer and the
    calibrated ensemble) that dominates on small test sets. Scored one by one, ~400 calls
    froze the in-browser engine for minutes; batched, it is a handful of calls.
    """
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict_proba(X))
    jobs = []
    for f in X.columns:
        for _ in range(repeats):
            Xp = X.copy()
            Xp[f] = rng.permutation(Xp[f].values)
            jobs.append((f, Xp))
    per = max(1, int(max_rows) // max(len(X), 1))
    probs = []
    for i in range(0, len(jobs), per):
        chunk = jobs[i:i + per]
        p = model.predict_proba(pd.concat([j[1] for j in chunk], axis=0))
        probs.extend(np.split(np.asarray(p), len(chunk)))
    drops = {}
    for (f, _), p in zip(jobs, probs):
        drops.setdefault(f, []).append(base - roc_auc_score(y, p))
    imp = [(f, float(np.mean(drops[f]))) for f in X.columns]
    imp.sort(key=lambda t: t[1], reverse=True)
    return base, imp


if __name__ == "__main__":
    import json, feature_store as fsm
    import fraud_engine as fe
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
    df = fe.load_transactions("transactions.csv")
    gt = json.load(open("ground_truth.json"))
    fsb = fsm.build_features(df, gt)
    X, y = fsb["X"], fsb["y"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=7, stratify=y)
    m = AdvancedModel().fit(Xtr, ytr)
    pte = m.predict_proba(Xte)
    print(f"challenger holdout  ROC-AUC {roc_auc_score(yte,pte):.3f}  PR-AUC {average_precision_score(yte,pte):.3f}  Brier {brier_score_loss(yte,pte):.3f}")
    base, imp = permutation_importance_auc(m, Xte, yte, repeats=4)
    lab = {c["name"]: c["label"] for c in fsb["catalog"]}
    print("top permutation importance:")
    for f, v in imp[:8]:
        print(f"  {lab.get(f,f):28s} {v:+.4f}")
    # example reason codes on the highest-risk account
    mf = AdvancedModel().fit(X, y)
    pall = mf.predict_proba(X)
    top = X.index[int(np.argmax(pall))]
    bp, dr = mf.explain(X.loc[top])
    print(f"\nreason codes for {top} (p={bp:.3f}):")
    for f, d in dr:
        print(f"  {lab.get(f, ANOMALY_META['label'] if f=='anomaly_score' else f):28s} Δ{d:+.3f}")
