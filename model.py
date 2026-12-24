"""
model.py  —  a transparent, explainable fraud-probability model.

Design choice: logistic regression with balanced class weights. It is deliberately
interpretable — each prediction decomposes into signed per-feature contributions to the
log-odds, and those contributions ARE the reason codes ("why flagged"). This is what
lets the agent reason over interpretable fields rather than emit an opaque score. In
production you might swap in gradient boosting + SHAP; the reason-code architecture and
the chaining interface are identical.

The model is schema-aware: on PaySim-style data it engineers the well-known
balance-error / type / drain features; on the native transaction schema it falls back to
generic behavioural features. It handles the severe class imbalance every real fraud
system faces (class_weight='balanced'), and is scored with precision/recall and
PR-AUC rather than accuracy.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_curve, confusion_matrix,
                             precision_score, recall_score, f1_score)

# human-readable labels for reason codes
FEATURE_LABELS = {
    "log_amount": "Transaction amount",
    "is_transfer": "Type is TRANSFER",
    "is_cash_out": "Type is CASH_OUT",
    "is_cash_in": "Type is CASH_IN",
    "is_payment": "Type is PAYMENT",
    "err_balance_orig": "Origin balance doesn't reconcile after debit",
    "err_balance_dest": "Destination balance not credited as expected",
    "orig_emptied": "Origin account fully emptied",
    "amount_eq_oldbal": "Amount equals the entire origin balance (full drain)",
    "dest_zero_balances": "Destination shows zero balance before and after",
    "dest_is_merchant": "Destination is a merchant / cash-out point",
    "log_oldbalance_orig": "Origin balance before transaction",
    "ratio_amt_bal": "Amount as a share of origin balance",
    # generic (native schema) fallback labels
    "g_log_value": "Transaction value",
    "g_round_amount": "Round-number amount",
    "g_off_hours": "Out-of-hours timing",
    "g_new_recipient": "First-time recipient for this sender",
    "g_high_value": "Unusually high value for this sender",
    "g_is_card": "Card channel",
    "g_is_cheque": "Cheque channel",
    "g_is_ach": "ACH channel",
    "g_device_new": "New / unrecognised device",
    "g_cross_border": "Cross-border transaction",
    "g_ato_combo": "Card + new device + cross-border",
    "g_payee_conc": "Share of the account's payments to this one payee",
    "g_repeat_payee": "Repeated payments to the same payee",
}

def is_paysim(df: pd.DataFrame) -> bool:
    return {"type", "oldbalanceOrg", "newbalanceOrig", "nameOrig", "nameDest"}.issubset(df.columns)

# ---------------------------------------------------------------------------
def engineer(df: pd.DataFrame):
    """Return (X ndarray, feature_names, meta_df) — schema aware."""
    if is_paysim(df):
        amount = df["amount"].astype(float).values
        ob_o = df["oldbalanceOrg"].astype(float).values
        nb_o = df["newbalanceOrig"].astype(float).values
        ob_d = df["oldbalanceDest"].astype(float).values
        nb_d = df["newbalanceDest"].astype(float).values
        t = df["type"].astype(str).values
        dest = df["nameDest"].astype(str).values
        feats = {
            "log_amount": np.log1p(amount),
            "is_transfer": (t == "TRANSFER").astype(float),
            "is_cash_out": (t == "CASH_OUT").astype(float),
            "is_cash_in": (t == "CASH_IN").astype(float),
            "is_payment": (t == "PAYMENT").astype(float),
            "err_balance_orig": ob_o - amount - nb_o,
            "err_balance_dest": ob_d + amount - nb_d,
            "orig_emptied": ((nb_o == 0) & (ob_o > 0)).astype(float),
            "amount_eq_oldbal": (np.abs(amount - ob_o) < 1.0).astype(float),
            "dest_zero_balances": ((ob_d == 0) & (nb_d == 0)).astype(float),
            "dest_is_merchant": np.array([d.startswith("M") for d in dest], dtype=float),
            "log_oldbalance_orig": np.log1p(ob_o),
            "ratio_amt_bal": amount / (ob_o + 1.0),
        }
        meta = df[["nameOrig", "nameDest", "type", "amount"]].copy()
    else:
        # generic behavioural features from the native schema
        v = df["value"].astype(float).values
        ts = pd.to_datetime(df["ts"])
        hour = ts.dt.hour.values
        first_seen = ~df.duplicated(subset=["sender_acct", "recipient_acct"])
        sender_med = df.groupby("sender_acct")["value"].transform("median").values
        chan = df["channel"].astype(str).values if "channel" in df.columns else np.array(["TRANSFER"] * len(df))
        dev = (pd.to_numeric(df["device_new"], errors="coerce").fillna(0).values
               if "device_new" in df.columns else np.zeros(len(df)))
        xb = (pd.to_numeric(df["cross_border"], errors="coerce").fillna(0).values
              if "cross_border" in df.columns else np.zeros(len(df)))
        # concentration of the sender's activity on this one payee — the funnelling
        # signal behind investment / romance / mandate-redirection scams
        pair = df.groupby(["sender_acct", "recipient_acct"])["value"].transform("size").values
        sender_out = df.groupby("sender_acct")["value"].transform("size").values
        payee_conc = pair / np.maximum(sender_out, 1)
        feats = {
            "g_log_value": np.log1p(v),
            "g_round_amount": (np.mod(v, 1000) == 0).astype(float),
            "g_off_hours": ((hour < 6) | (hour >= 22)).astype(float),
            "g_new_recipient": first_seen.astype(float),
            "g_high_value": (v > (sender_med * 3 + 1)).astype(float),
            "g_is_card": (chan == "CARD").astype(float),
            "g_is_cheque": (chan == "CHEQUE").astype(float),
            "g_is_ach": (chan == "ACH").astype(float),
            "g_device_new": dev.astype(float),
            "g_cross_border": xb.astype(float),
            "g_ato_combo": ((chan == "CARD") & (dev > 0) & (xb > 0)).astype(float),
            "g_payee_conc": payee_conc.astype(float),
            "g_repeat_payee": (pair >= 3).astype(float),
        }
        meta = df[["sender_acct", "recipient_acct", "value"]].copy()
    names = list(feats.keys())
    X = np.column_stack([feats[k] for k in names]).astype(float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, names, meta

# ---------------------------------------------------------------------------
def train_and_score(df: pd.DataFrame, y: np.ndarray, threshold: float | None = None):
    """Train a balanced logistic model, return a bundle with in-sample scores,
    held-out metrics, feature importances, per-row contributions and PR curve."""
    X, names, meta = engineer(df)
    y = np.asarray(y).astype(int)

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    # held-out evaluation (stratified) — metrics reported on unseen data
    Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.30, random_state=7, stratify=y)
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
    clf.fit(Xtr, ytr)
    prob_te = clf.predict_proba(Xte)[:, 1]

    roc = float(roc_auc_score(yte, prob_te)) if yte.sum() else 0.0
    pr = float(average_precision_score(yte, prob_te)) if yte.sum() else 0.0
    prec_c, rec_c, thr_c = precision_recall_curve(yte, prob_te)
    if threshold is None:
        f1s = 2 * prec_c[:-1] * rec_c[:-1] / (prec_c[:-1] + rec_c[:-1] + 1e-9)
        threshold = float(thr_c[int(np.argmax(f1s))]) if len(thr_c) else 0.5
    yhat = (prob_te >= threshold).astype(int)
    cm = confusion_matrix(yte, yhat, labels=[0, 1]).tolist()
    metrics = {
        "roc_auc": round(roc, 4), "pr_auc": round(pr, 4), "threshold": round(threshold, 4),
        "precision": round(float(precision_score(yte, yhat, zero_division=0)), 4),
        "recall": round(float(recall_score(yte, yhat, zero_division=0)), 4),
        "f1": round(float(f1_score(yte, yhat, zero_division=0)), 4),
        "confusion": cm, "test_n": int(len(yte)), "test_pos": int(yte.sum()),
    }
    # thin the PR curve for plotting
    idx = np.linspace(0, len(rec_c) - 1, min(40, len(rec_c))).astype(int)
    pr_curve = [{"recall": round(float(rec_c[i]), 4), "precision": round(float(prec_c[i]), 4)} for i in idx]

    # refit on all data for scoring the full population
    clf_full = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0).fit(Xs, y)
    prob_all = clf_full.predict_proba(Xs)[:, 1]
    contrib = Xs * clf_full.coef_[0]          # signed log-odds contribution per feature
    coef = clf_full.coef_[0]
    importance = sorted(
        [{"feature": n, "label": FEATURE_LABELS.get(n, n),
          "weight": round(float(coef[i]), 4),
          "importance": round(float(abs(coef[i]) * Xs[:, i].std()), 4)}
         for i, n in enumerate(names)],
        key=lambda d: d["importance"], reverse=True)

    return {
        "names": names, "meta": meta, "prob": prob_all, "contrib": contrib,
        "metrics": metrics, "pr_curve": pr_curve, "importance": importance,
        "algorithm": "Logistic regression (class-weight balanced)",
        "scaler": scaler, "clf": clf_full,
    }

# ---------------------------------------------------------------------------
def account_scores(bundle, top_k=4):
    """Aggregate transaction probabilities to accounts and attach reason codes
    from the account's single highest-probability transaction."""
    meta, prob, contrib, names = bundle["meta"], bundle["prob"], bundle["contrib"], bundle["names"]
    orig_col = "nameOrig" if "nameOrig" in meta.columns else "sender_acct"
    dest_col = "nameDest" if "nameDest" in meta.columns else "recipient_acct"
    best = {}   # acct -> (prob, row_index)
    for i in range(len(meta)):
        p = prob[i]
        for acct in (meta.iloc[i][orig_col], meta.iloc[i][dest_col]):
            if acct not in best or p > best[acct][0]:
                best[acct] = (p, i)
    out = {}
    for acct, (p, i) in best.items():
        c = contrib[i]
        order = np.argsort(c)[::-1]
        drivers = []
        for j in order[:top_k]:
            if c[j] <= 0:
                continue
            drivers.append({
                "feature": names[j], "label": FEATURE_LABELS.get(names[j], names[j]),
                "contribution": round(float(c[j]), 3),
            })
        out[acct] = {"prob": round(float(p), 4), "drivers": drivers}
    return out


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "paysim_sample.csv"
    df = pd.read_csv(path)
    y = df["isFraud"].values if "isFraud" in df.columns else None
    if y is None:
        print("no isFraud label in", path); sys.exit(0)
    b = train_and_score(df, y)
    m = b["metrics"]
    print("=" * 70)
    print("EXPLAINABLE FRAUD MODEL —", b["algorithm"])
    print("=" * 70)
    print(f"held-out ROC-AUC {m['roc_auc']}  |  PR-AUC {m['pr_auc']}  "
          f"(baseline PR = {y.mean():.4f})")
    print(f"at threshold {m['threshold']}: precision {m['precision']}  recall {m['recall']}  F1 {m['f1']}")
    print(f"confusion [ [TN,FP],[FN,TP] ] = {m['confusion']}  (test n={m['test_n']}, pos={m['test_pos']})")
    print("-" * 70)
    print("TOP FEATURES BY IMPORTANCE")
    for f in b["importance"][:8]:
        arrow = "↑fraud" if f["weight"] > 0 else "↓fraud"
        print(f"  {f['label']:48} w={f['weight']:+.3f} {arrow}")
    print("-" * 70)
    acc = account_scores(b)
    ranked = sorted(acc.items(), key=lambda kv: kv[1]["prob"], reverse=True)[:3]
    print("SAMPLE ACCOUNT REASON CODES (highest model probability)")
    for a, r in ranked:
        print(f"  {a}  p(fraud)={r['prob']:.3f}")
        for d in r["drivers"]:
            print(f"     • {d['label']}  (+{d['contribution']})")
