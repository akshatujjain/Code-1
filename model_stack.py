"""
model_stack.py — the advanced model stack for the Accenture Payments Fraud Agent.

The logistic + rules + centrality fusion (model.py / fraud_engine.py) stays as the
interpretable floor. This module adds the stronger learners a modern fraud stack needs,
then combines them into one calibrated score:

  * GBM workhorse        — gradient-boosted trees (sklearn HistGradientBoosting; the same
                           family as XGBoost / LightGBM, which aren't in the offline stack).
  * Anomaly layer        — IsolationForest + an autoencoder (sklearn MLP reconstruction
                           error) for the scarce-and-late-label / novel-fraud problem:
                           both are unsupervised, so they flag out-of-distribution accounts
                           with no labels at all.
  * Graph neural network — an SGC-style GNN (Simplified Graph Convolution, Wu et al. 2019):
                           K-hop feature propagation over the transaction graph then a
                           learned head. It learns ring structure from the graph instead of
                           hand-coded fan-in / fan-out thresholds. (A full GraphSAGE / GAT
                           drops in with a deep-learning runtime.)
  * Sequence model       — a neural model over each account's last-K transaction window
                           (sklearn MLP), capturing behavioural drift the per-transaction
                           features miss. (A transformer / LSTM drops in with a DL runtime.)
  * Calibrated stack     — a logistic meta-model over the base scores, then isotonic / Platt
                           calibration so the probability means the same thing across
                           segments.

Everything is trained on a stratified account holdout and reported honestly (per-member and
stacked ROC / PR, calibration before/after, per-segment reliability, and each member's
contribution). Members degrade gracefully: if one can't train, it drops out of the stack.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

import feature_store as fsm

SEQ_K = 8  # transactions per account in the sequence window


def _rank01(v):
    v = np.asarray(v, float)
    order = v.argsort().argsort()
    return order / max(len(v) - 1, 1)


def _reliability(y, p, bins=10):
    y = np.asarray(y)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1] + 1e-9)
        if m.sum() == 0:
            continue
        out.append({"pred": round(float(p[m].mean()), 4), "obs": round(float(y[m].mean()), 4), "n": int(m.sum())})
    return out


def _adjacency(df, accounts):
    """Symmetric normalised adjacency  D^-1/2 (A+I) D^-1/2  over the transaction graph."""
    import scipy.sparse as sp
    idx = {a: i for i, a in enumerate(accounts)}
    n = len(accounts)
    rows, cols = [], []
    for s, r in zip(df["sender_acct"].astype(str), df["recipient_acct"].astype(str)):
        if s in idx and r in idx and s != r:
            rows.append(idx[s]); cols.append(idx[r])
            rows.append(idx[r]); cols.append(idx[s])
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    A = (A > 0).astype(float) + sp.eye(n)
    deg = np.asarray(A.sum(1)).ravel()
    dinv = sp.diags(1.0 / np.sqrt(np.maximum(deg, 1e-9)))
    return dinv @ A @ dinv


def _sequence_encoding(df, accounts, k=SEQ_K):
    """Fixed-length encoding of each account's last k outbound transactions."""
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    per = {a: [] for a in accounts}
    idx = set(accounts)
    for r in df.sort_values("ts").itertuples(index=False):
        s = str(r.sender_acct)
        if s in idx:
            per[s].append(r)
    feat_per_step = 5
    seen = {}
    X = np.zeros((len(accounts), k * feat_per_step), float)
    for ai, a in enumerate(accounts):
        txns = per[a][-k:]
        prev_ts = None
        payees = set()
        vec = []
        for r in txns:
            ts = pd.to_datetime(r.ts)
            gap = 0.0 if prev_ts is None else min((ts - prev_ts).total_seconds() / 3600.0, 720.0)
            prev_ts = ts
            newp = 0.0 if r.recipient_acct in payees else 1.0
            payees.add(r.recipient_acct)
            night = 1.0 if (ts.hour < 6 or ts.hour >= 22) else 0.0
            iscard = 1.0 if getattr(r, "channel", "") == "CARD" else 0.0
            vec.extend([np.log1p(float(r.value)), gap / 100.0, iscard, night, newp])
        pad = k * feat_per_step - len(vec)
        if pad > 0:
            vec = [0.0] * pad + vec
        X[ai] = vec[-k * feat_per_step:]
    return X


def _safe(fn):
    try:
        return fn()
    except Exception:
        return None


def run_model_stack(df, ground_truth, seed=7):
    fsb = fsm.build_features(df, ground_truth)
    X, y, accounts = fsb["X"], fsb["y"], fsb["accounts"]
    if y is None or int(y.sum()) < 8:
        return None
    n = len(accounts)
    tr, te = train_test_split(np.arange(n), test_size=0.30, random_state=seed, stratify=y)
    ytr, yte = y[tr], y[te]

    scaler = StandardScaler().fit(X.values[tr])
    Xs = scaler.transform(X.values)

    members = []          # metadata + test scores
    train_scores, test_scores, names = [], [], []

    def register(name, kind, note, tr_s, te_s):
        if tr_s is None or te_s is None:
            return
        roc = float(roc_auc_score(yte, te_s)) if yte.sum() else 0.0
        pr = float(average_precision_score(yte, te_s)) if yte.sum() else 0.0
        members.append({"name": name, "kind": kind, "note": note,
                        "roc_auc": round(roc, 4), "pr_auc": round(pr, 4)})
        train_scores.append(np.asarray(tr_s)); test_scores.append(np.asarray(te_s)); names.append(name)

    # 1) interpretable floor
    def floor():
        m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xs[tr], ytr)
        return m.predict_proba(Xs[tr])[:, 1], m.predict_proba(Xs[te])[:, 1]
    r = _safe(floor)
    if r: register("Logistic floor", "supervised · interpretable",
                   "Balanced logistic regression on the feature store — the transparent floor.", r[0], r[1])

    # 2) gradient-boosting workhorse
    def gbm():
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                           min_samples_leaf=12, l2_regularization=1.0,
                                           class_weight="balanced", random_state=seed).fit(X.values[tr], ytr)
        return m.predict_proba(X.values[tr])[:, 1], m.predict_proba(X.values[te])[:, 1]
    r = _safe(gbm)
    if r: register("Gradient boosting", "supervised · workhorse",
                   "Histogram gradient-boosted trees (XGBoost/LightGBM family).", r[0], r[1])

    # 3) anomaly layer (unsupervised): IsolationForest + autoencoder reconstruction error
    def anomaly():
        iso = IsolationForest(n_estimators=200, contamination=0.15, random_state=seed).fit(Xs[tr])
        iso_all = -iso.decision_function(Xs)
        legit_tr = tr[ytr == 0]
        ae = MLPRegressor(hidden_layer_sizes=(32, 8, 32), activation="relu", max_iter=400,
                          random_state=seed, early_stopping=False).fit(Xs[legit_tr], Xs[legit_tr])
        recon = np.mean((ae.predict(Xs) - Xs) ** 2, axis=1)
        score = 0.5 * _rank01(iso_all) + 0.5 * _rank01(recon)
        return score[tr], score[te]
    r = _safe(anomaly)
    if r: register("Anomaly layer", "unsupervised · novel fraud",
                   "IsolationForest + autoencoder reconstruction error — no labels needed.", r[0], r[1])

    # 4) graph neural network (SGC): K-hop propagation over the transaction graph + head
    def gnn(K=2):
        Ahat = _adjacency(df, accounts)
        Xp = Xs.copy()
        for _ in range(K):
            Xp = Ahat @ Xp
        m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xp[tr], ytr)
        return m.predict_proba(Xp[tr])[:, 1], m.predict_proba(Xp[te])[:, 1]
    r = _safe(gnn)
    if r: register("Graph neural net", "graph · ring structure",
                   "SGC-style GNN: 2-hop propagation over the transaction graph, learned head.", r[0], r[1])

    # 5) sequence model over each account's last-K transactions
    def seq():
        Xseq = _sequence_encoding(df, accounts)
        ss = StandardScaler().fit(Xseq[tr])
        Xz = ss.transform(Xseq)
        m = MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", max_iter=400,
                          random_state=seed).fit(Xz[tr], ytr)
        return m.predict_proba(Xz[tr])[:, 1], m.predict_proba(Xz[te])[:, 1]
    r = _safe(seq)
    if r: register("Sequence model", "sequence · behavioural drift",
                   "Neural model over the last-8 transaction window (transformer/LSTM stand-in).", r[0], r[1])

    if len(names) < 2:
        return None

    # calibrated stacked ensemble
    Mtr = np.column_stack(train_scores)
    Mte = np.column_stack(test_scores)
    meta = LogisticRegression(max_iter=2000).fit(Mtr, ytr)
    p_tr = meta.predict_proba(Mtr)[:, 1]
    p_raw = meta.predict_proba(Mte)[:, 1]
    iso_cal = IsotonicRegression(out_of_bounds="clip").fit(p_tr, ytr)
    p_cal = iso_cal.predict(p_raw)

    stack = {
        "roc_auc": round(float(roc_auc_score(yte, p_raw)), 4),
        "pr_auc": round(float(average_precision_score(yte, p_raw)), 4),
        "brier_raw": round(float(brier_score_loss(yte, p_raw)), 4),
        "brier_cal": round(float(brier_score_loss(yte, np.clip(p_cal, 0, 1))), 4),
    }
    coef = np.abs(meta.coef_[0]); wsum = coef.sum() or 1.0
    contributions = sorted([{"name": names[i], "weight": round(float(coef[i] / wsum), 4)}
                            for i in range(len(names))], key=lambda d: -d["weight"])

    # per-segment calibration by outbound-value tercile (does the score mean the same thing?)
    outval = df.groupby(df["sender_acct"].astype(str))["value"].sum()
    av = np.array([float(outval.get(accounts[i], 0.0)) for i in te])
    seg_edges = np.quantile(av, [0, 1 / 3, 2 / 3, 1.0])
    seg_names = ["Low value", "Mid value", "High value"]
    segments = []
    for si in range(3):
        lo, hi = seg_edges[si], seg_edges[si + 1]
        m = (av >= lo) & (av <= hi if si == 2 else av < hi)
        if m.sum() < 3:
            continue
        pc = np.clip(p_cal[m], 0, 1)
        segments.append({"name": seg_names[si], "n": int(m.sum()),
                         "pred": round(float(pc.mean()), 4), "obs": round(float(yte[m].mean()), 4),
                         "brier": round(float(brier_score_loss(yte[m], pc)) if len(set(yte[m])) > 0 else 0.0, 4)})

    return {
        "members": members, "stack": stack, "contributions": contributions,
        "calibration": {"raw": _reliability(yte, p_raw), "calibrated": _reliability(yte, np.clip(p_cal, 0, 1))},
        "segments": segments,
        "n_train": int(len(tr)), "n_test": int(len(te)), "n_test_pos": int(yte.sum()),
        "note": "The interpretable logistic + rules + centrality fusion remains the in-product floor; "
                "this stack adds a gradient-boosting workhorse, an unsupervised anomaly layer for novel "
                "fraud, a graph neural network for ring structure and a sequence model for behavioural "
                "drift, combined by a logistic meta-model and isotonically calibrated. Deep-learning "
                "members (GraphSAGE, transformer/LSTM) and XGBoost/LightGBM drop in with those runtimes.",
    }


if __name__ == "__main__":
    import json
    import fraud_engine as fe
    df = fe.load_transactions("transactions.csv")
    gt = json.load(open("ground_truth.json"))
    r = run_model_stack(df, gt)
    print(f"train {r['n_train']} / test {r['n_test']} ({r['n_test_pos']} fraud)\n")
    print(f"{'member':20s} {'kind':30s} {'ROC':>6s} {'PR':>6s}")
    for m in r["members"]:
        print(f"  {m['name']:18s} {m['kind']:30s} {m['roc_auc']:6.3f} {m['pr_auc']:6.3f}")
    s = r["stack"]
    print(f"\nCALIBRATED STACK       ROC {s['roc_auc']:.3f}  PR {s['pr_auc']:.3f}  Brier {s['brier_raw']:.3f} -> {s['brier_cal']:.3f} (after isotonic)")
    print("contributions:", ", ".join(f"{c['name']} {c['weight']:.0%}" for c in r["contributions"]))
    print("per-segment (calibrated pred vs observed):", ", ".join(f"{s['name']} {s['pred']:.2f}/{s['obs']:.2f}" for s in r["segments"]))
