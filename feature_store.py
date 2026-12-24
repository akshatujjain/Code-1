"""
feature_store.py — the account-level feature store for the Accenture Payments Fraud Agent.

A production-grade engine wins on breadth and quality of signal, not the classifier. This
store turns the raw ledger plus its device / biometric / geo-IP / session / merchant /
consortium telemetry into a large, *catalogued* per-account feature matrix — ~90 features
across twelve families:

  * Velocity      — multi-window aggregations (1h / 24h / 7d / 30d) of counts, value,
                    distinct payees and new-payee rate, anchored at the account's last
                    activity, plus peak-burst and inter-transaction timing.
  * Behavioural   — amount baseline, spike, variability, pass-through, payee concentration
                    and a recent-vs-established drift (an adaptive baseline).
  * Network, Channel, Structuring — as before.
  * Device        — reputation (consortium bad-device list), age, emulator, and how many
                    accounts share the device (mule-farm signal).
  * Biometric     — behavioural-biometric match (low = takeover / bot) and typing anomaly.
  * Geo / IP      — IP reputation, foreign share, geo-velocity and impossible travel.
  * Session       — auth-method mix, failed-auth and session-length.
  * Merchant      — high-risk MCC share and merchant spread.
  * Consortium    — share of payments to known shared mules, cross-institution fraud flags.
  * Peer deviation — z-scores of key features against the account's peer group (by bank),
                    so "unusual for this cohort" is explicit.

Every feature is registered in CATALOG with a label, family and description, so the store
is transparent. Exotic signals (biometrics, device reputation) are simulated fields in the
demo standing in for real vendor / consortium feeds; the schema and interface are the same.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from datetime import timedelta

STRUCTURING_THRESHOLD = 55000.0
STRUCTURING_BAND = 0.10
WINDOWS = [("1h", 1), ("24h", 24), ("7d", 168), ("30d", 720)]
_WIN_METRICS = [("cnt", "payments"), ("val", "value"), ("uniq", "distinct payees"), ("newp", "new payees")]

# --- catalogue -------------------------------------------------------------
CATALOG = []
for _wl, _ in WINDOWS:
    for _mk, _md in _WIN_METRICS:
        CATALOG.append((f"v_{_wl}_{_mk}", f"{_md.capitalize()} in last {_wl}", "Velocity",
                        f"{_md.capitalize()} in the {_wl} window before the account's last activity."))
CATALOG += [
    ("burst_1h", "Peak 1h burst", "Velocity", "Most payments in any rolling 1-hour window."),
    ("burst_24h", "Peak 24h burst", "Velocity", "Most payments in any rolling 24-hour window."),
    ("gap_min_h", "Min inter-payment gap (h)", "Velocity", "Shortest gap between the account's payments."),
    ("gap_med_h", "Median inter-payment gap (h)", "Velocity", "Typical spacing between payments."),
    ("active_days", "Active days", "Velocity", "Distinct calendar days with activity."),
    ("night_share", "Out-of-hours share", "Velocity", "Share of activity between 22:00 and 06:00."),
    ("out_cnt", "Outbound payments", "Behavioural", "Total payments sent."),
    ("in_cnt", "Inbound payments", "Behavioural", "Total payments received."),
    ("out_amt_max", "Largest payment", "Behavioural", "Maximum outbound amount."),
    ("out_amt_med", "Median payment", "Behavioural", "Median outbound amount (baseline)."),
    ("out_amt_mean", "Mean payment", "Behavioural", "Mean outbound amount."),
    ("out_amt_std", "Payment std-dev", "Behavioural", "Spread of outbound amounts."),
    ("spike_ratio", "Amount spike vs baseline", "Behavioural", "Largest payment / median payment."),
    ("amt_cv", "Amount variability", "Behavioural", "Coefficient of variation of amounts."),
    ("round_share", "Round-amount share", "Behavioural", "Share of round-number amounts."),
    ("passthrough", "Pass-through ratio", "Behavioural", "Value forwarded out vs value received."),
    ("new_payee_share", "New-payee share", "Behavioural", "Share of payments to first-time payees."),
    ("max_payee_conc", "Single-payee concentration", "Behavioural", "Largest share of payments to one payee."),
    ("drift_amt", "Amount drift (recent/established)", "Behavioural", "Recent mean amount vs the account's established baseline — an adaptive-baseline deviation."),
    ("drift_rate", "Velocity drift (recent/established)", "Behavioural", "Recent payment rate vs the account's established rate."),
    ("in_degree", "Network in-degree", "Network", "Distinct inbound counterparties."),
    ("out_degree", "Network out-degree", "Network", "Distinct outbound counterparties."),
    ("fanout_ratio", "Fan-out ratio", "Network", "Distinct payees per payment."),
    ("reciprocity", "Reciprocal counterparties", "Network", "Counterparties that both send and receive."),
    ("hub_score", "Collector-forward score", "Network", "In-degree weighted by pass-through."),
    ("card_share", "Card-channel share", "Channel", "Share of activity on the card rail."),
    ("cheque_share", "Cheque-channel share", "Channel", "Share of activity on the cheque rail."),
    ("ach_share", "ACH-channel share", "Channel", "Share of activity on the ACH rail."),
    ("device_new_any", "New-device flag", "Channel", "Any card auth from a new device."),
    ("cross_border_any", "Cross-border flag", "Channel", "Any cross-border transaction."),
    ("card_max", "Largest card authorisation", "Channel", "Maximum card outbound amount."),
    ("near_thr_share", "Near-threshold share", "Structuring", "Share of payments just below the reporting threshold."),
    ("below_50k_share", "Just-below-round share", "Structuring", "Share of payments in the 45k-50k band."),
    ("device_rep_bad_share", "Bad-device share", "Device", "Share of sessions on a consortium known-bad device."),
    ("device_on_bad_list", "Device on bad list", "Device", "The account's device is on the consortium bad list."),
    ("device_age_min", "Minimum device age (days)", "Device", "Age of the newest device used."),
    ("device_emulator_any", "Emulator / rooted flag", "Device", "Any session from an emulator or rooted device."),
    ("n_sharing_device", "Accounts sharing device", "Device", "How many accounts share this account's device (mule-farm signal)."),
    ("bio_match_min", "Lowest biometric match", "Biometric", "Worst behavioural-biometric match score (low = takeover)."),
    ("bio_match_mean", "Mean biometric match", "Biometric", "Average behavioural-biometric match score."),
    ("bio_low_share", "Low-biometric share", "Biometric", "Share of sessions with a poor biometric match."),
    ("typing_anomaly_share", "Typing-anomaly share", "Biometric", "Share of sessions with anomalous typing cadence."),
    ("ip_rep_bad_share", "Bad-IP share", "Geo/IP", "Share of sessions from a known-bad IP."),
    ("ip_foreign_share", "Foreign-IP share", "Geo/IP", "Share of sessions from a foreign IP."),
    ("geo_velocity_max", "Max geo-velocity (km/h)", "Geo/IP", "Fastest implied travel speed between sessions."),
    ("impossible_travel_any", "Impossible-travel flag", "Geo/IP", "Any physically impossible location change."),
    ("auth_none_share", "No-auth share", "Session", "Share of sessions with no strong authentication."),
    ("auth_password_share", "Password-only share", "Session", "Share of sessions authenticated by password only."),
    ("auth_biometric_share", "Biometric-auth share", "Session", "Share of sessions authenticated biometrically."),
    ("failed_auth_max", "Max failed auths", "Session", "Most failed authentication attempts in a session."),
    ("session_len_min", "Shortest session (s)", "Session", "Shortest session duration — bot-like if very low."),
    ("mcc_highrisk_share", "High-risk MCC share", "Merchant", "Share of card spend at high-risk merchant categories."),
    ("distinct_mcc", "Distinct merchant categories", "Merchant", "Number of distinct MCCs transacted."),
    ("card_cnt", "Card transactions", "Merchant", "Number of card transactions."),
    ("recip_shared_mule_share", "Payments to known mules", "Consortium", "Share of payments to accounts on the consortium shared-mule list."),
    ("cross_inst_fraud_any", "Cross-institution flag", "Consortium", "A counterparty was flagged by another institution."),
    ("cross_inst_fraud_share", "Cross-institution share", "Consortium", "Share of transactions touching a cross-institution-flagged party."),
]
PEER_FEATURES = ["out_amt_max", "out_cnt", "night_share", "passthrough", "spike_ratio", "bio_match_mean"]
for _f in PEER_FEATURES:
    CATALOG.append((f"pz_{_f}", f"Peer deviation · {_f}", "Peer deviation",
                    f"How far {_f} deviates (z-score) from the account's peer group (by bank)."))
FEATURE_NAMES = [c[0] for c in CATALOG]


def _truth_accounts(gt):
    if not gt:
        return None
    acc = set()
    for k, v in gt.items():
        if k == "merchants_benign":
            continue
        if isinstance(v, (list, tuple, set)):
            acc.update(str(x) for x in v)
        elif v is not None:
            acc.add(str(v))
    return acc


def _peak(times, hours):
    if len(times) < 2:
        return len(times)
    t = sorted(times)
    best, j = 1, 0
    for i in range(len(t)):
        while t[i] - t[j] > timedelta(hours=hours):
            j += 1
        best = max(best, i - j + 1)
    return best


def build_features(df: pd.DataFrame, ground_truth=None):
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    for c, dv in (("channel", "TRANSFER"), ("device_new", 0), ("cross_border", 0),
                  ("sender_device", ""), ("device_rep_bad", 0), ("device_age_days", 999),
                  ("device_emulator", 0), ("bio_match", 100.0), ("typing_anomaly", 0),
                  ("ip_rep_bad", 0), ("ip_country_foreign", 0), ("geo_velocity_kmh", 0.0),
                  ("impossible_travel", 0), ("auth_method", "unknown"), ("failed_auth", 0),
                  ("session_len_s", 300), ("mcc", 0), ("mcc_highrisk", 0),
                  ("recip_shared_mule", 0), ("cross_inst_fraud", 0)):
        if c not in df.columns:
            df[c] = dv
    df["sender_acct"] = df["sender_acct"].astype(str)
    df["recipient_acct"] = df["recipient_acct"].astype(str)

    out, inc, acct_bic, dev_accts = {}, {}, {}, {}
    sbic = df["sender_bic"] if "sender_bic" in df.columns else pd.Series([""] * len(df))
    rbic = df["recipient_bic"] if "recipient_bic" in df.columns else pd.Series([""] * len(df))
    for i, r in enumerate(df.itertuples(index=False)):
        s, d = r.sender_acct, r.recipient_acct
        out.setdefault(s, []).append(r)
        inc.setdefault(d, []).append(r)
        acct_bic.setdefault(s, str(sbic.iloc[i]))
        acct_bic.setdefault(d, str(rbic.iloc[i]))
        if getattr(r, "sender_device", ""):
            dev_accts.setdefault(r.sender_device, set()).add(s)

    accounts = sorted(set(out) | set(inc))
    lo = STRUCTURING_THRESHOLD * (1 - STRUCTURING_BAND)
    rows = []
    for a in accounts:
        oe = sorted(out.get(a, []), key=lambda r: r.ts)
        ie = inc.get(a, [])
        o_amt = np.array([float(r.value) for r in oe], float) if oe else np.array([0.0])
        i_amt = np.array([float(r.value) for r in ie], float) if ie else np.array([0.0])
        out_cnt, in_cnt = len(oe), len(ie)
        recips = [r.recipient_acct for r in oe]
        senders = [r.sender_acct for r in ie]
        all_ts = [r.ts for r in oe] + [r.ts for r in ie]
        days = len({t.date() for t in all_ts}) or 1
        night = sum(1 for t in all_ts if t.hour < 6 or t.hour >= 22)
        out_sum, in_sum = float(o_amt.sum()), float(i_amt.sum())
        rc, first_seen = {}, []
        for r in oe:
            rc[r.recipient_acct] = rc.get(r.recipient_acct, 0) + 1
            first_seen.append(1 if rc[r.recipient_acct] == 1 else 0)
        new_payee = sum(first_seen)
        o_ts = [r.ts for r in oe]

        f = {}
        anchor = max(all_ts) if all_ts else None
        for wl, hrs in WINDOWS:
            if anchor is None:
                f[f"v_{wl}_cnt"] = f[f"v_{wl}_val"] = f[f"v_{wl}_uniq"] = f[f"v_{wl}_newp"] = 0
                continue
            lo_t = anchor - timedelta(hours=hrs)
            idx = [k for k, t in enumerate(o_ts) if lo_t <= t <= anchor]
            f[f"v_{wl}_cnt"] = len(idx)
            f[f"v_{wl}_val"] = float(sum(o_amt[k] for k in idx))
            f[f"v_{wl}_uniq"] = len({recips[k] for k in idx})
            f[f"v_{wl}_newp"] = int(sum(first_seen[k] for k in idx))
        f["burst_1h"] = _peak(o_ts, 1)
        f["burst_24h"] = _peak(o_ts, 24)
        gaps = np.diff(sorted([t.timestamp() for t in o_ts])) / 3600.0 if len(o_ts) >= 2 else np.array([720.0])
        f["gap_min_h"] = float(gaps.min()); f["gap_med_h"] = float(np.median(gaps))
        f["active_days"] = days; f["night_share"] = night / max(len(all_ts), 1)
        f["out_cnt"] = out_cnt; f["in_cnt"] = in_cnt
        f["out_amt_max"] = float(o_amt.max()); f["out_amt_med"] = float(np.median(o_amt))
        f["out_amt_mean"] = float(o_amt.mean()); f["out_amt_std"] = float(o_amt.std())
        f["spike_ratio"] = float(o_amt.max() / (np.median(o_amt) + 1.0))
        f["amt_cv"] = float(o_amt.std() / (o_amt.mean() + 1.0))
        f["round_share"] = float(np.mean(np.mod(o_amt, 1000) == 0))
        f["passthrough"] = min(out_sum / (in_sum + 1.0), 2.0)
        f["new_payee_share"] = new_payee / max(out_cnt, 1)
        f["max_payee_conc"] = (max(rc.values()) / max(out_cnt, 1)) if rc else 0.0
        if out_cnt >= 4:
            cut = int(out_cnt * 0.7)
            est, rec = o_amt[:cut], o_amt[cut:]
            f["drift_amt"] = float((rec.mean() + 1) / (est.mean() + 1))
            est_t = [t.timestamp() for t in o_ts[:cut]]; rec_t = [t.timestamp() for t in o_ts[cut:]]
            est_span = (max(est_t) - min(est_t)) / 86400.0 or 1.0
            rec_span = (max(rec_t) - min(rec_t)) / 86400.0 or 1.0
            f["drift_rate"] = float((len(rec) / rec_span) / max(len(est) / est_span, 1e-6))
        else:
            f["drift_amt"] = 1.0; f["drift_rate"] = 1.0
        f["in_degree"] = len(set(senders)); f["out_degree"] = len(set(recips))
        f["fanout_ratio"] = len(set(recips)) / max(out_cnt, 1)
        f["reciprocity"] = len(set(recips) & set(senders))
        f["hub_score"] = len(set(senders)) * f["passthrough"]
        ch = [r.channel for r in oe] + [r.channel for r in ie]
        nch = len(ch) or 1
        card_out = [float(r.value) for r in oe if r.channel == "CARD"]
        f["card_share"] = sum(1 for c in ch if c == "CARD") / nch
        f["cheque_share"] = sum(1 for c in ch if c == "CHEQUE") / nch
        f["ach_share"] = sum(1 for c in ch if c == "ACH") / nch
        f["device_new_any"] = float(any(int(getattr(r, "device_new", 0)) for r in oe))
        f["cross_border_any"] = float(any(int(getattr(r, "cross_border", 0)) for r in oe))
        f["card_max"] = float(max(card_out)) if card_out else 0.0
        f["near_thr_share"] = float(np.mean((o_amt >= lo) & (o_amt < STRUCTURING_THRESHOLD)))
        f["below_50k_share"] = float(np.mean((o_amt >= 45000) & (o_amt < 50000)))
        if oe:
            dev_bad = [int(getattr(r, "device_rep_bad", 0)) for r in oe]
            bio = [float(getattr(r, "bio_match", 100.0)) for r in oe]
            typ = [int(getattr(r, "typing_anomaly", 0)) for r in oe]
            ipb = [int(getattr(r, "ip_rep_bad", 0)) for r in oe]
            ipf = [int(getattr(r, "ip_country_foreign", 0)) for r in oe]
            gv = [float(getattr(r, "geo_velocity_kmh", 0.0)) for r in oe]
            imt = [int(getattr(r, "impossible_travel", 0)) for r in oe]
            auth = [str(getattr(r, "auth_method", "unknown")) for r in oe]
            fa = [int(getattr(r, "failed_auth", 0)) for r in oe]
            sl = [int(getattr(r, "session_len_s", 300)) for r in oe]
            age = [int(getattr(r, "device_age_days", 999)) for r in oe]
            emu = [int(getattr(r, "device_emulator", 0)) for r in oe]
            mcc_hi = [int(getattr(r, "mcc_highrisk", 0)) for r in oe]
            mccs = {int(getattr(r, "mcc", 0)) for r in oe if int(getattr(r, "mcc", 0))}
            rsm = [int(getattr(r, "recip_shared_mule", 0)) for r in oe]
            xin = [int(getattr(r, "cross_inst_fraud", 0)) for r in oe]
            devs = {getattr(r, "sender_device", "") for r in oe if getattr(r, "sender_device", "")}
            f["device_rep_bad_share"] = float(np.mean(dev_bad))
            f["device_on_bad_list"] = float(max(dev_bad))
            f["device_age_min"] = float(min(age))
            f["device_emulator_any"] = float(max(emu))
            f["n_sharing_device"] = float(max((len(dev_accts.get(dv, set())) for dv in devs), default=1))
            f["bio_match_min"] = float(min(bio)); f["bio_match_mean"] = float(np.mean(bio))
            f["bio_low_share"] = float(np.mean([1 if b < 60 else 0 for b in bio]))
            f["typing_anomaly_share"] = float(np.mean(typ))
            f["ip_rep_bad_share"] = float(np.mean(ipb)); f["ip_foreign_share"] = float(np.mean(ipf))
            f["geo_velocity_max"] = float(max(gv)); f["impossible_travel_any"] = float(max(imt))
            f["auth_none_share"] = float(np.mean([1 if x == "none" else 0 for x in auth]))
            f["auth_password_share"] = float(np.mean([1 if x == "password" else 0 for x in auth]))
            f["auth_biometric_share"] = float(np.mean([1 if x == "biometric" else 0 for x in auth]))
            f["failed_auth_max"] = float(max(fa)); f["session_len_min"] = float(min(sl))
            f["mcc_highrisk_share"] = float(np.mean(mcc_hi)); f["distinct_mcc"] = float(len(mccs))
            f["card_cnt"] = float(len(card_out))
            f["recip_shared_mule_share"] = float(np.mean(rsm))
            f["cross_inst_fraud_any"] = float(max(xin)); f["cross_inst_fraud_share"] = float(np.mean(xin))
        else:
            for k, dv in (("device_rep_bad_share", 0.0), ("device_on_bad_list", 0.0), ("device_age_min", 999.0),
                          ("device_emulator_any", 0.0), ("n_sharing_device", 1.0), ("bio_match_min", 100.0),
                          ("bio_match_mean", 100.0), ("bio_low_share", 0.0), ("typing_anomaly_share", 0.0),
                          ("ip_rep_bad_share", 0.0), ("ip_foreign_share", 0.0), ("geo_velocity_max", 0.0),
                          ("impossible_travel_any", 0.0), ("auth_none_share", 0.0), ("auth_password_share", 0.0),
                          ("auth_biometric_share", 0.0), ("failed_auth_max", 0.0), ("session_len_min", 300.0),
                          ("mcc_highrisk_share", 0.0), ("distinct_mcc", 0.0), ("card_cnt", 0.0),
                          ("recip_shared_mule_share", 0.0), ("cross_inst_fraud_any", 0.0), ("cross_inst_fraud_share", 0.0)):
                f[k] = dv
        rows.append(f)

    base_cols = [c[0] for c in CATALOG if not c[0].startswith("pz_")]
    X = pd.DataFrame(rows, index=accounts)[base_cols].fillna(0.0)

    bic_ser = pd.Series([acct_bic.get(a, "") for a in accounts], index=accounts)
    for feat in PEER_FEATURES:
        grp = X[feat].groupby(bic_ser)
        mean = grp.transform("mean"); std = grp.transform("std").replace(0, np.nan)
        X[f"pz_{feat}"] = ((X[feat] - mean) / std).fillna(0.0)
    X = X[FEATURE_NAMES]

    truth = _truth_accounts(ground_truth)
    y = np.array([1 if a in truth else 0 for a in accounts], int) if truth is not None else None

    cats = {}
    for _, _, cat, _ in CATALOG:
        cats[cat] = cats.get(cat, 0) + 1
    catalog = [{"name": n, "label": lb, "category": ct, "desc": d} for (n, lb, ct, d) in CATALOG]
    categories = [{"name": k, "count": v} for k, v in cats.items()]
    return {"X": X, "y": y, "catalog": catalog, "categories": categories, "accounts": accounts}


if __name__ == "__main__":
    import json
    import fraud_engine as fe
    df = fe.load_transactions("transactions.csv")
    gt = json.load(open("ground_truth.json"))
    fsb = build_features(df, gt)
    X, y = fsb["X"], fsb["y"]
    print(f"features: {X.shape[1]} across {len(fsb['categories'])} families | accounts: {X.shape[0]} | fraud: {int(y.sum())}")
    print("families:", {c["name"]: c["count"] for c in fsb["categories"]})
    diff = []
    for c in X.columns:
        mf, ml = X[y == 1][c].mean(), X[y == 0][c].mean()
        diff.append((c, mf, ml, abs(mf - ml) / (X[c].std() + 1e-9)))
    print("\ntop separating features:")
    for c, mf, ml, d in sorted(diff, key=lambda t: t[3], reverse=True)[:12]:
        print(f"  {c:24s} fraud={mf:10.2f}  legit={ml:10.2f}  sep={d:.2f}")
