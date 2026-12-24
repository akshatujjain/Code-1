"""
Accenture Payments Fraud Agent — Detection Engine
=================================================

A transaction-analytics engine that ingests payment data and detects the major
payments-fraud typologies that are observable from money movement, then groups
the findings into investigable *cases* and traces the flow of funds.

Pipeline (unchanged four-stage shape):

    Data Collection  ->  Fraud Analytics  ->  Incident Response  ->  Reporting

Typologies detected from the seven mandatory transaction fields
(Sender/Recipient BIC, Sender/Recipient account, Timestamp, Value, Txn ID):

    money_mule       Accounts receiving and forwarding illicit funds
                     (fan-in collection, rapid pass-through, balanced flow)
    app_scam         Authorised push-payment scam — a victim account pushes a
                     large, out-of-pattern payment to a fraud-controlled payee
    structuring      Smurfing: amounts kept just under a reporting threshold
    layering         Rapid multi-hop movement to obscure origin
    rapid_dispersal  One-to-many spray of funds (fan-out / bust-out)
    round_trip       Circular flows that return value to the originator
    velocity         Dormant account reactivating with a sudden burst

Each account can carry several typologies; a fused 0-100 risk score and a risk
band summarise it. Connected clusters of flagged accounts become *cases*,
classified by their dominant typology.

Importable (used by the web app) and runnable as a CLI:
    python fraud_engine.py transactions.csv
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import networkx as nx
import pandas as pd


# ===========================================================================
# Typology registry — the transaction-observable detection scenarios the engine
# computes. Each maps to a stage in the deck's 8-stage fraud classification and
# to the red-flag language used in the training material.
# ===========================================================================
TYPOLOGIES = {
    "money_mule": {
        "label": "Money mule",
        "short": "Mule",
        "stage": "Post-transaction / laundering",
        "definition": "An account that receives illicit funds — often from many "
        "unrelated payers (fan-in) — and forwards them onward, layering the money "
        "and distancing it from its origin. A core node in a mule network.",
    },
    "app_scam": {
        "label": "APP / push-payment scam",
        "short": "APP scam",
        "stage": "Stage 4 · Consent integrity",
        "definition": "A victim is socially engineered into authorising a large "
        "payment — investment, romance, impersonation or invoice/mandate — to an "
        "account controlled by the fraudster, out of pattern with their behaviour.",
    },
    "structuring": {
        "label": "Structuring / smurfing",
        "short": "Structuring",
        "stage": "Screen · transaction red flag",
        "definition": "Value split into multiple transfers kept just below a "
        "reporting or monitoring threshold to avoid detection.",
    },
    "layering": {
        "label": "Layering / rapid movement",
        "short": "Layering",
        "stage": "Post-transaction / laundering",
        "definition": "Funds moved rapidly through a chain of accounts — ≥80% of "
        "inflow forwarded within 60 minutes, the classic layering signature — to "
        "obscure the trail before cash-out.",
    },
    "rapid_dispersal": {
        "label": "Rapid dispersal / fan-out",
        "short": "Dispersal",
        "stage": "Post-transaction / laundering",
        "definition": "A single account sprays funds to many beneficiaries in a "
        "short window — distribution across a mule network or a bust-out.",
    },
    "round_trip": {
        "label": "Circular flow / round-tripping",
        "short": "Round-trip",
        "stage": "Post-transaction / laundering",
        "definition": "Funds travel through a loop of accounts and return to the "
        "originator — a hallmark of wash and trade-based laundering.",
    },
    "velocity": {
        "label": "Dormant reactivation / velocity",
        "short": "Velocity",
        "stage": "Analyse · mule indicator",
        "definition": "A previously dormant sleeper account is reactivated for a "
        "single tight burst of transfers, then goes quiet — a mule activation tell.",
    },
    "card_takeover": {
        "label": "Account takeover / device swap",
        "short": "Card ATO",
        "stage": "Stage 4 · Consent integrity",
        "definition": "A card authorisation from a newly-seen device, cross-border and "
        "above the value floor — the signature of an account takeover or SIM/device swap "
        "where the genuine customer no longer controls the credential.",
    },
    "debit_anomaly": {
        "label": "Debit purchase anomaly",
        "short": "Debit anomaly",
        "stage": "Screen · transaction red flag",
        "definition": "A card purchase far above the account's own established card "
        "baseline — an out-of-pattern spend consistent with a compromised card.",
    },
    "cheque_fraud": {
        "label": "Large-dollar / compromised cheque",
        "short": "Cheque",
        "stage": "Screen · transaction red flag",
        "definition": "A cheque above the large-dollar threshold drawn on or deposited "
        "into the account — covering check-amount fraud, compromised-account cheques and "
        "organised cheque-deposit rings.",
    },
    "ach_mule": {
        "label": "ACH receive-and-forward mule",
        "short": "ACH mule",
        "stage": "Post-transaction / laundering",
        "definition": "Funds received by ACH and forwarded onward within the hold window, "
        "preserving most of the value — the ACH equivalent of a pass-through mule.",
    },
    "investment_scam": {
        "label": "Investment scam (escalation)",
        "short": "Investment scam",
        "stage": "Stage 2 · Authorised push payment",
        "definition": "A victim makes a short, escalating sequence of payments to one new "
        "beneficiary — the \u201cinvest more to unlock your returns\u201d ramp of an investment scam.",
    },
    "romance_scam": {
        "label": "Romance scam (recurring)",
        "short": "Romance scam",
        "stage": "Stage 2 · Authorised push payment",
        "definition": "A victim sends recurring, steady payments to a single new individual "
        "over weeks, concentrating their outflow on one payee — the romance-scam pattern.",
    },
    "mandate_redirection": {
        "label": "Invoice / mandate redirection",
        "short": "Mandate redirection",
        "stage": "Stage 2 · Authorised push payment",
        "definition": "A business pays an established vendor regularly, then a large payment "
        "goes to a new account — a redirected invoice or changed mandate (CEO / BEC fraud).",
    },
}

# The deck's master taxonomy: eight lifecycle stages, each a distinct weakness.
# Shown in the reference view so the agent frames the full problem space, marking
# which typologies it actively detects from transaction data (detectable=True)
# versus those needing additional feeds (device/IP, KYC, behavioural biometrics).
TAXONOMY = [
    {"stage": 1, "name": "Onboarding / Identity", "weakness": "Verifying WHO the customer is",
     "fraud_types": ["Identity fraud", "Synthetic identity fraud", "Application / card-issuance fraud"],
     "detectable": False, "needs": "KYC, identity graph, device intelligence"},
    {"stage": 2, "name": "Authentication / Account Access", "weakness": "Verifying WHO is accessing the account",
     "fraud_types": ["SIM-swap → ATO", "Phishing / vishing / smishing → ATO", "Malware / keylogging → ATO"],
     "detectable": False, "needs": "Login, device binding, OTP & session signals"},
    {"stage": 3, "name": "Transaction Authorization", "weakness": "Verifying the transaction is LEGITIMATE",
     "fraud_types": ["Man-in-the-middle", "Man-in-the-browser"],
     "detectable": False, "needs": "Session integrity, transaction signing"},
    {"stage": 4, "name": "Customer Consent Integrity", "weakness": "Verifying customer INTENT is genuine",
     "fraud_types": ["APP scams: investment, romance, impersonation, invoice / mandate"],
     "detectable": True, "typologies": ["app_scam"], "needs": "Transaction pattern + payee history"},
    {"stage": 5, "name": "Payment Execution / Channel", "weakness": "Securing HOW the payment is executed",
     "fraud_types": ["Card-present (CP)", "Card-not-present (CNP)", "Wallet fraud"],
     "detectable": False, "needs": "Channel / scheme feeds, tokenisation signals"},
    {"stage": 6, "name": "Post-Transaction / Recovery", "weakness": "Dispute & recovery process integrity",
     "fraud_types": ["Chargeback / friendly fraud", "Money-mule layering & cash-out"],
     "detectable": True, "typologies": ["money_mule", "layering", "rapid_dispersal", "round_trip", "structuring", "velocity"],
     "needs": "Transaction graph (this engine's core)"},
    {"stage": 7, "name": "Internal Control / Privileged", "weakness": "Internal governance & access",
     "fraud_types": ["Privilege abuse", "Override misuse"],
     "detectable": False, "needs": "Staff action logs, maker-checker audit"},
    {"stage": 8, "name": "Legacy Instruments", "weakness": "Non-digital instrument integrity",
     "fraud_types": ["Forged signatures", "Altered cheques", "Duplicate deposits"],
     "detectable": False, "needs": "Cheque imaging, positive-pay data"},
]

RISK_BANDS = ["Critical", "High", "Medium", "Low"]
ALERT_THRESHOLD = 45  # score at/above which an account becomes an alert (deck: score >= 50 -> alert)


# ===========================================================================
# Configuration — thresholds for the rule-based detectors.
# ===========================================================================
@dataclass
class Config:
    rapid_passthrough_minutes: int = 60
    passthrough_ratio: float = 0.80
    fan_in_count: int = 8
    fan_out_count: int = 8
    structuring_threshold: float = 55_000.0
    structuring_band: float = 0.10
    structuring_min_count: int = 3
    # APP scam: a payment this many times the account's median is "out of pattern".
    app_anomaly_multiple: float = 5.0
    app_min_value: float = 20_000.0
    # Velocity: a dormant gap (hours) followed by a burst of this many events.
    velocity_dormant_hours: float = 14 * 24
    velocity_burst_count: int = 5
    velocity_burst_window_hours: float = 48.0
    # Round-trip: only cycles up to this length are treated as round-tripping.
    max_cycle_len: int = 6
    # Card / cheque / ACH channel typologies (attribute-based, non-graph).
    card_min_value: float = 200.0          # card auth floor (takeover / device-swap)
    card_anomaly_multiple: float = 6.0     # purchase vs the account's card baseline
    cheque_min_value: float = 40_000.0     # large-dollar / compromised cheque
    ach_passthrough_ratio: float = 0.85    # ACH receive-and-forward ratio
    ach_hold_minutes: int = 120            # ACH forward window
    # Scam-specific typologies (sequence / relationship over outbound payees).
    invest_min_payments: int = 3           # payments to one beneficiary to be a "ramp"
    invest_escalation: float = 3.0         # last payment >= this multiple of the first
    invest_min_total: float = 20000.0      # total sent along the ramp
    invest_max_days: float = 21.0          # ramp concentrated within this window
    romance_min_payments: int = 4          # recurring payments to one new payee
    romance_min_days: float = 18.0         # spread over at least this long
    romance_concentration: float = 0.6     # share of the account's outbound going to that payee
    romance_max_value: float = 8000.0      # steady, non-escalating amounts
    mandate_regular_count: int = 3         # payments that establish a regular vendor
    mandate_min_value: float = 15000.0     # business-sized redirected payment
    mandate_ratio: float = 0.7             # redirected amount vs the regular vendor payment


CONFIG = Config()

MANDATORY_FIELDS = [
    "Sender BIC",
    "Recipient BIC",
    "Sender account number",
    "Recipient account number",
    "Timestamp of transaction (payment release)",
    "Value of transaction",
    "Transaction ID",
]


# ===========================================================================
# Data Collection
# ===========================================================================
PAYSIM_KEYS = {"type", "amount", "nameOrig", "nameDest", "oldbalanceOrg", "newbalanceOrig"}

# synthetic institutions for PaySim (which has no bank) so institution views populate
_PS_BANKS = ["FASTPAY", "MOBILUX", "AXISONE", "ZENITHB", "NORDPAY", "EQUINOX", "CEDARBK",
             "PACIFICA", "MERIDIAN", "SUMMITB", "ATLASFS", "VELOCITY", "HARBORB", "ORIONBK"]


def _bank_of(name: str) -> str:
    import hashlib
    return _PS_BANKS[int(hashlib.md5(str(name).encode()).hexdigest(), 16) % len(_PS_BANKS)]


def adapt_paysim(df: pd.DataFrame) -> pd.DataFrame:
    """Map a PaySim-schema frame onto the engine's native columns while KEEPING the
    interpretable PaySim fields (type, balances, isFraud, isFlaggedFraud) for the model.
    The real Kaggle PaySim file works through this unchanged."""
    df = df.copy()
    base = pd.Timestamp("2024-01-01")
    df["sender_acct"] = df["nameOrig"].astype(str)
    df["recipient_acct"] = df["nameDest"].astype(str)
    df["value"] = pd.to_numeric(df["amount"], errors="coerce")
    df["ts"] = base + pd.to_timedelta(pd.to_numeric(df["step"], errors="coerce").fillna(0), unit="h")
    df["txn_id"] = ["PS" + str(i).zfill(8) for i in range(len(df))]
    df["sender_bic"] = df["sender_acct"].map(_bank_of)
    df["recipient_bic"] = df["recipient_acct"].map(_bank_of)
    df["channel"] = "TRANSFER"
    df["device_new"] = 0
    df["cross_border"] = 0
    df = df.dropna(subset=["sender_acct", "recipient_acct", "value", "ts"])
    return df.sort_values("ts").reset_index(drop=True)


def load_transactions(path_or_df) -> pd.DataFrame:
    if isinstance(path_or_df, pd.DataFrame):
        df = path_or_df.copy()
    else:
        df = pd.read_csv(path_or_df)

    # schema detection: PaySim benchmark vs native
    if PAYSIM_KEYS.issubset(df.columns):
        return adapt_paysim(df)

    # idempotent: an already-processed frame (native column names) skips renaming so it can be
    # re-run through the pipeline without the raw headers
    _NATIVE = {"sender_acct", "recipient_acct", "ts", "value", "txn_id"}
    if _NATIVE.issubset(df.columns) and not set(MANDATORY_FIELDS).issubset(df.columns):
        df = df.rename(columns={})
    else:
        missing = [c for c in MANDATORY_FIELDS if c not in df.columns]
        if missing:
            # Unrecognised client schema: map it onto the canonical model rather than failing.
            # This is what makes onboarding a configuration exercise instead of a code change.
            try:
                import schema_mapper as _sm
                import os as _os
                _prof = _sm.load_profile("client_profile.json") if _os.path.exists("client_profile.json") else None
                _canon, _rep = _sm.map_frame(df, profile=_prof)
                if _rep.get("ready"):
                    df = _sm.to_engine_frame(_canon)
                    missing = [c for c in MANDATORY_FIELDS if c not in df.columns]
            except Exception:
                pass
        if missing:
            raise ValueError(
                "Missing mandatory fields: %s. Provide them, or add a mapping for them in "
                "client_profile.json (see canonical_schema.py for the canonical names)." % missing)
        df = df.rename(
            columns={
                "Sender BIC": "sender_bic",
                "Recipient BIC": "recipient_bic",
                "Sender account number": "sender_acct",
                "Recipient account number": "recipient_acct",
                "Timestamp of transaction (payment release)": "ts",
                "Value of transaction": "value",
                "Transaction ID": "txn_id",
            }
        )
    df["ts"] = pd.to_datetime(df["ts"])
    df["value"] = pd.to_numeric(df["value"])
    df = df.dropna(subset=["sender_acct", "recipient_acct", "value", "ts"])
    # account / BIC identifiers are always strings, even if the source encodes them
    # numerically — otherwise pandas infers int and account-id handling (e.g. a[-6:]) breaks
    for col in ("sender_acct", "recipient_acct", "sender_bic", "recipient_bic"):
        if col in df.columns:
            df[col] = df[col].astype(str)
    # optional channel columns (card / cheque / ACH typologies); default to wire transfer
    if "channel" not in df.columns:
        df["channel"] = "TRANSFER"
    df["channel"] = df["channel"].fillna("TRANSFER").astype(str)
    for col in ("device_new", "cross_border"):
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    for col in ("sender_device", "sender_contact",
                "cust_name", "cust_phone", "cust_email", "cust_address"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    # breadth-of-signal columns (device / biometric / geo-IP / session / merchant /
    # consortium); default benignly so feeds without them score neutrally
    _sig_defaults = {"device_rep_bad": 0, "device_age_days": 999, "device_emulator": 0,
                     "bio_match": 100.0, "typing_anomaly": 0, "ip_rep_bad": 0,
                     "ip_country_foreign": 0, "geo_velocity_kmh": 0.0, "impossible_travel": 0,
                     "failed_auth": 0, "session_len_s": 300, "mcc": 0, "mcc_highrisk": 0,
                     "recip_shared_mule": 0, "cross_inst_fraud": 0}
    for col, dv in _sig_defaults.items():
        if col not in df.columns:
            df[col] = dv
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(dv)
    if "auth_method" not in df.columns:
        df["auth_method"] = "unknown"
    df["auth_method"] = df["auth_method"].fillna("unknown").astype(str)
    df = df.sort_values("ts").reset_index(drop=True)
    return df


def build_graph(df: pd.DataFrame) -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    for _, r in df.iterrows():
        G.add_node(r["sender_acct"], bic=r["sender_bic"])
        G.add_node(r["recipient_acct"], bic=r["recipient_bic"])
        G.add_edge(
            r["sender_acct"],
            r["recipient_acct"],
            key=r["txn_id"],
            value=float(r["value"]),
            ts=r["ts"],
            txn_id=r["txn_id"],
            channel=str(r.get("channel", "TRANSFER")),
            device_new=int(r.get("device_new", 0)),
            cross_border=int(r.get("cross_border", 0)),
        )
    return G


# ===========================================================================
# Per-account feature extraction
# ===========================================================================
@dataclass
class AccountProfile:
    account: str
    bic: str = ""
    in_count: int = 0
    out_count: int = 0
    in_value: float = 0.0
    out_value: float = 0.0
    distinct_senders: int = 0
    distinct_recipients: int = 0
    passthrough_ratio: float = 0.0
    min_hold_minutes: Optional[float] = None
    # signal flags
    rapid_passthrough: bool = False
    fan_in: bool = False
    fan_out: bool = False
    structuring_hits: int = 0
    double_leg_structuring: bool = False
    in_cycle: bool = False
    velocity_burst: bool = False
    app_victim: bool = False
    app_beneficiary: str = ""
    scam_receiver: bool = False
    # card / cheque / ACH channel signals
    card_takeover: bool = False
    debit_anomaly: bool = False
    cheque_fraud: bool = False
    ach_mule: bool = False
    investment_scam: bool = False
    romance_scam: bool = False
    mandate_redirection: bool = False
    largest_out: float = 0.0
    median_out: float = 0.0
    # outputs
    typologies: list = field(default_factory=list)
    reasons: list = field(default_factory=list)
    rule_score: float = 0.0
    network_score: float = 0.0
    model_prob: float = 0.0
    model_score: float = 0.0
    model_drivers: list = field(default_factory=list)
    risk_score: float = 0.0
    risk_band: str = "Low"


def _min_hold_time(in_edges, out_edges):
    if not in_edges or not out_edges:
        return None
    in_ts = sorted(e["ts"] for e in in_edges)
    out_ts = sorted(e["ts"] for e in out_edges)
    best = None
    j = 0
    for it in in_ts:
        while j < len(out_ts) and out_ts[j] < it:
            j += 1
        if j < len(out_ts):
            gap = (out_ts[j] - it).total_seconds() / 60.0
            best = gap if best is None else min(best, gap)
    return best


def _median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def _detect_velocity(all_ts, cfg: Config) -> bool:
    """Dormant gap followed by a tight burst of activity."""
    if len(all_ts) < cfg.velocity_burst_count:
        return False
    ts = sorted(all_ts)
    # find a dormant gap
    has_gap = any(
        (ts[i + 1] - ts[i]).total_seconds() / 3600.0 >= cfg.velocity_dormant_hours
        for i in range(len(ts) - 1)
    )
    if not has_gap and (ts[-1] - ts[0]).total_seconds() / 3600.0 > cfg.velocity_dormant_hours:
        # long-lived account with no dormancy gap — not a reactivation
        pass
    # find a burst: N events within the burst window
    burst = False
    for i in range(len(ts)):
        j = i
        while j < len(ts) and (ts[j] - ts[i]).total_seconds() / 3600.0 <= cfg.velocity_burst_window_hours:
            j += 1
        if j - i >= cfg.velocity_burst_count:
            burst = True
            break
    return has_gap and burst


def detect_cycles(G: nx.MultiDiGraph, cfg: Config = CONFIG) -> set:
    """Accounts participating in a short directed cycle (round-tripping)."""
    H = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        if H.has_edge(u, v):
            H[u][v]["weight"] += d["value"]
        else:
            H.add_edge(u, v, weight=d["value"])
    in_cycle = set()
    try:
        for cyc in nx.simple_cycles(H, length_bound=cfg.max_cycle_len):
            if len(cyc) >= 3:  # 2-cycles (A<->B) are usually refunds, skip
                in_cycle.update(cyc)
    except Exception:
        pass
    return in_cycle


def extract_profiles(G: nx.MultiDiGraph, cfg: Config = CONFIG) -> dict[str, AccountProfile]:
    profiles: dict[str, AccountProfile] = {}
    in_cycle = detect_cycles(G, cfg)

    for node in G.nodes():
        in_edges = [d for _, _, d in G.in_edges(node, data=True)]
        out_edges = [d for _, _, d in G.out_edges(node, data=True)]

        p = AccountProfile(account=node, bic=G.nodes[node].get("bic", ""))
        p.in_count = len(in_edges)
        p.out_count = len(out_edges)
        p.in_value = sum(e["value"] for e in in_edges)
        p.out_value = sum(e["value"] for e in out_edges)
        p.distinct_senders = len({u for u, _, _ in G.in_edges(node, keys=True)})
        p.distinct_recipients = len({v for _, v, _ in G.out_edges(node, keys=True)})
        out_vals = [e["value"] for e in out_edges]
        p.largest_out = max(out_vals) if out_vals else 0.0
        p.median_out = _median(out_vals)

        # --- rapid pass-through (mule / layering) ---------------------------
        hold = _min_hold_time(in_edges, out_edges)
        p.min_hold_minutes = hold
        if p.in_value > 0:
            p.passthrough_ratio = min(p.out_value / p.in_value, 1.0)
        senders_set = {u for u, _, _ in G.in_edges(node, keys=True)}
        recips_set = {v for _, v, _ in G.out_edges(node, keys=True)}
        forwards_to_new_party = bool(recips_set - senders_set)
        avg_in = (p.in_value / p.in_count) if p.in_count else 0.0
        many_small_payins = p.in_count >= 15 and avg_in < 2_000
        looks_like_sweep = p.distinct_recipients <= 1 and p.distinct_senders > 5 and many_small_payins
        if (
            hold is not None
            and hold <= cfg.rapid_passthrough_minutes
            and p.passthrough_ratio >= cfg.passthrough_ratio
            and forwards_to_new_party
            and not looks_like_sweep
        ):
            p.rapid_passthrough = True
            p.reasons.append(
                f"Funds in, funds out within minutes — {p.passthrough_ratio:.0%} of "
                f"inflow forwarded within {hold:.0f} min (classic layering signature)"
            )

        # --- fan-in ---------------------------------------------------------
        if p.distinct_senders >= cfg.fan_in_count:
            p.fan_in = True
            p.reasons.append(
                f"Receives from many unrelated payers — {p.distinct_senders} distinct "
                "senders with no merchant relationship (fan-in pattern)"
            )

        # --- fan-out --------------------------------------------------------
        if p.distinct_recipients >= cfg.fan_out_count:
            p.fan_out = True
            p.reasons.append(f"Rapid dispersal — funds sprayed to {p.distinct_recipients} beneficiaries (fan-out)")

        # --- structuring ----------------------------------------------------
        lo = cfg.structuring_threshold * (1 - cfg.structuring_band)
        hi = cfg.structuring_threshold
        in_band = sum(1 for e in in_edges if lo <= e["value"] < hi)
        out_band = sum(1 for e in out_edges if lo <= e["value"] < hi)
        p.structuring_hits = in_band + out_band
        p.double_leg_structuring = in_band >= 1 and out_band >= 1
        if p.structuring_hits >= cfg.structuring_min_count:
            p.reasons.append(
                f"Amount just below reporting threshold — {p.structuring_hits} transfers "
                f"sitting just under {cfg.structuring_threshold:,.0f} (structuring)"
            )
        elif p.double_leg_structuring:
            p.reasons.append(
                "Amount just below reporting threshold — received and forwarded amounts "
                f"both sit just under {cfg.structuring_threshold:,.0f} (smurf structuring)"
            )

        # --- round-trip -----------------------------------------------------
        if node in in_cycle:
            p.in_cycle = True
            p.reasons.append("Circular flow — account sits on a loop that returns funds to the originator")

        # --- velocity -------------------------------------------------------
        all_ts = [e["ts"] for e in in_edges] + [e["ts"] for e in out_edges]
        if _detect_velocity(all_ts, cfg):
            p.velocity_burst = True
            p.reasons.append("Account dormant then suddenly active — sleeper reactivated for a single burst of transfers")

        # --- card / cheque / ACH channel typologies (attribute-based) -------
        card_out = [e for e in out_edges if e.get("channel") == "CARD"]
        card_vals = [e["value"] for e in card_out]
        if any(e["value"] >= cfg.card_min_value and e.get("device_new") and e.get("cross_border") for e in card_out):
            p.card_takeover = True
            p.reasons.append(
                f"Card authorisation from a new device, cross-border, \u2265 {cfg.card_min_value:,.0f} "
                "— account-takeover / device-swap signature")
        if card_vals:
            cmed = _median(card_vals)
            cmax = max(card_vals)
            if cmed > 0 and cmax >= cfg.card_anomaly_multiple * cmed:
                p.debit_anomaly = True
                p.reasons.append(
                    f"Card purchase {cmax / cmed:.0f}\u00d7 this account's card baseline "
                    "— debit purchase anomaly")
        cheque_out = [e for e in out_edges if e.get("channel") == "CHEQUE"]
        if any(e["value"] >= cfg.cheque_min_value for e in cheque_out):
            p.cheque_fraud = True
            p.reasons.append(
                f"Cheque \u2265 {cfg.cheque_min_value:,.0f} issued from this account "
                "— large-dollar / compromised-cheque signature")
        ach_in = [e for e in in_edges if e.get("channel") == "ACH"]
        ach_out = [e for e in out_edges if e.get("channel") == "ACH"]
        if ach_in and ach_out:
            ach_hold = _min_hold_time(ach_in, ach_out)
            ach_in_val = sum(e["value"] for e in ach_in)
            ach_out_val = sum(e["value"] for e in ach_out)
            ach_pr = min(ach_out_val / ach_in_val, 1.0) if ach_in_val > 0 else 0.0
            if ach_hold is not None and ach_hold <= cfg.ach_hold_minutes and ach_pr >= cfg.ach_passthrough_ratio:
                p.ach_mule = True
                p.reasons.append(
                    f"ACH received and forwarded within {ach_hold:.0f} min ({ach_pr:.0%}) "
                    "— receive-and-forward mule")

        # --- scam-specific typologies (sequence / relationship over payees) --
        payee_seq = {}
        for _, tgt, d in G.out_edges(node, data=True):
            payee_seq.setdefault(tgt, []).append((d["ts"], float(d["value"])))
        out_txn_total = sum(len(v) for v in payee_seq.values())
        for tgt, seq in payee_seq.items():
            seq.sort(key=lambda x: x[0])
            vals = [v for _, v in seq]
            times = [t for t, _ in seq]
            n = len(vals)
            if n < cfg.invest_min_payments:
                continue
            span = (times[-1] - times[0]).total_seconds() / 86400.0
            total = sum(vals)
            concentration = n / max(out_txn_total, 1)
            escalating = vals[-1] >= cfg.invest_escalation * vals[0] and vals[-1] == max(vals)
            if (n >= cfg.invest_min_payments and escalating
                    and total >= cfg.invest_min_total and span <= cfg.invest_max_days):
                p.investment_scam = True
                p.reasons.append(
                    f"Escalating payments to one new beneficiary ({n} payments, "
                    f"{vals[0]:,.0f}\u2192{vals[-1]:,.0f}) — investment-scam ramp")
            elif (n >= cfg.romance_min_payments and span >= cfg.romance_min_days
                  and concentration >= cfg.romance_concentration
                  and vals[-1] < cfg.invest_escalation * vals[0]
                  and max(vals) <= cfg.romance_max_value):
                p.romance_scam = True
                p.reasons.append(
                    f"Recurring payments to a single new payee over {span:.0f} days "
                    f"({n} payments) — romance-scam pattern")

        regs = {t: s for t, s in payee_seq.items() if len(s) >= cfg.mandate_regular_count}
        if regs:
            reg_typical = max(float(_median([v for _, v in s])) for s in regs.values())
            reg_start = min(s[0][0] for s in regs.values())
            for tgt, seq in payee_seq.items():
                if tgt in regs or len(seq) != 1:
                    continue
                v0, t0 = seq[0][1], seq[0][0]
                if v0 >= cfg.mandate_min_value and v0 >= cfg.mandate_ratio * reg_typical and t0 >= reg_start:
                    p.mandate_redirection = True
                    p.reasons.append(
                        f"Large payment to a first-time payee ({v0:,.0f}) alongside an "
                        "established vendor — invoice / mandate redirection")
                    break

        profiles[node] = p

    # --- APP scam (victim + first-receiver) needs a second pass -------------
    # Victim signature is strong on its own: a low-activity account makes a single
    # payment that is both large in absolute terms and a big multiple of its own
    # typical payment, to a payee it has not paid before. The receiving account
    # being a mule corroborates but is not required.
    for node, p in profiles.items():
        if p.out_count == 0 or p.median_out == 0:
            continue
        if p.fan_in or p.rapid_passthrough:
            continue  # this is a fraud-side account, not a victim
        anomalous = (
            p.largest_out >= cfg.app_min_value
            and p.largest_out >= cfg.app_anomaly_multiple * p.median_out
        )
        if not anomalous:
            continue
        # recipient + how many times this account paid them before
        big_recip, prior_to_recip = None, 0
        recip_counts = defaultdict(int)
        for _, v, d in G.out_edges(node, data=True):
            recip_counts[v] += 1
            if abs(d["value"] - p.largest_out) < 1e-6:
                big_recip = v
        prior_to_recip = recip_counts.get(big_recip, 0)
        new_payee = prior_to_recip <= 1  # only the single large payment
        if new_payee:
            p.app_victim = True
            p.app_beneficiary = big_recip
            mult = p.largest_out / p.median_out if p.median_out else 0
            p.reasons.append(
                f"APP scam indicator: a single payment of {p.largest_out:,.0f} "
                f"({mult:.0f}× this account's typical) to a new payee — out of pattern"
            )

    # Mark the receiving accounts as scam first-receivers.
    scam_targets = defaultdict(int)
    for p in profiles.values():
        if p.app_victim and p.app_beneficiary:
            scam_targets[p.app_beneficiary] += 1
    for tgt, n in scam_targets.items():
        if tgt in profiles and n >= 1:
            tp = profiles[tgt]
            tp.scam_receiver = True
            if "APP scam" not in " ".join(tp.reasons):
                tp.reasons.append(
                    f"APP scam first-receiver: collected out-of-pattern payments from "
                    f"{n} victim account(s) before forwarding onward"
                )

    return profiles


# ===========================================================================
# Fraud Analytics — score + assign typologies.
# ===========================================================================
def _assign_typologies(p: AccountProfile):
    t = []
    if p.fan_in or (p.rapid_passthrough and (p.fan_in or p.distinct_senders >= 3)):
        t.append("money_mule")
    if p.rapid_passthrough and "money_mule" not in t and p.passthrough_ratio >= 0.85:
        t.append("layering")
    elif p.rapid_passthrough and "money_mule" in t:
        t.append("layering")
    if p.structuring_hits >= CONFIG.structuring_min_count or p.double_leg_structuring:
        t.append("structuring")
    if p.fan_out:
        t.append("rapid_dispersal")
    if p.in_cycle:
        t.append("round_trip")
    if p.velocity_burst:
        t.append("velocity")
    if p.app_victim or p.scam_receiver:
        t.append("app_scam")
    if p.card_takeover:
        t.append("card_takeover")
    if p.debit_anomaly:
        t.append("debit_anomaly")
    if p.cheque_fraud:
        t.append("cheque_fraud")
    if p.ach_mule:
        t.append("ach_mule")
    if p.investment_scam:
        t.append("investment_scam")
    if p.romance_scam:
        t.append("romance_scam")
    if p.mandate_redirection:
        t.append("mandate_redirection")
    # de-dup, keep order
    seen = set()
    p.typologies = [x for x in t if not (x in seen or seen.add(x))]


def score_accounts(G: nx.MultiDiGraph, profiles: dict[str, AccountProfile], cfg: Config = CONFIG,
                   model_acc: dict | None = None):
    H = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        if H.has_edge(u, v):
            H[u][v]["weight"] += d["value"]
        else:
            H.add_edge(u, v, weight=d["value"])

    n = H.number_of_nodes()
    k = min(n, 300) if n > 0 else None
    try:
        betweenness = nx.betweenness_centrality(H, k=k, weight="weight", seed=1)
    except Exception:
        betweenness = {node: 0.0 for node in H.nodes()}
    try:
        collector_rank = nx.pagerank(H.reverse(copy=True), weight="weight")
    except Exception:
        collector_rank = {node: 0.0 for node in H.nodes()}

    max_btw = max(betweenness.values()) if betweenness else 1.0
    max_rank = max(collector_rank.values()) if collector_rank else 1.0
    max_btw = max_btw or 1.0
    max_rank = max_rank or 1.0

    for acct, p in profiles.items():
        rs = 0.0
        if p.rapid_passthrough:
            rs += 35
        if p.fan_in:
            rs += 25
        if p.fan_out:
            rs += 20
        if p.structuring_hits >= cfg.structuring_min_count:
            rs += 20
        elif p.double_leg_structuring:
            rs += 30
        if p.in_value > 0 and 0.80 <= p.passthrough_ratio <= 1.0 and p.out_count > 0:
            rs += 10
            if "Balanced" not in " ".join(p.reasons):
                p.reasons.append("Balanced flow — inbound value closely matches outbound (pass-through account)")
        if p.in_cycle:
            rs += 25
        if p.velocity_burst:
            rs += 18
        if p.app_victim:
            rs += 40  # a confirmed out-of-pattern payment to a new payee is a strong scam signal
        if p.scam_receiver:
            rs += 30
        if p.card_takeover:
            rs += 42
        if p.debit_anomaly:
            rs += 40
        if p.cheque_fraud:
            rs += 40
        if p.ach_mule:
            rs += 40
        if p.investment_scam:
            rs += 45
        if p.romance_scam:
            rs += 40
        if p.mandate_redirection:
            rs += 48
        p.rule_score = min(rs, 100.0)

        btw = betweenness.get(acct, 0.0) / max_btw
        rank = collector_rank.get(acct, 0.0) / max_rank
        p.network_score = min(100.0, 100.0 * (0.6 * btw + 0.4 * rank))

        # ---- chain rules + network + learned model score --------------------
        if model_acc and acct in model_acc:
            ma = model_acc[acct]
            p.model_prob = round(float(ma["prob"]), 4)
            p.model_score = round(100.0 * float(ma["prob"]), 1)
            p.model_drivers = ma.get("drivers", [])
            # the model contributes only when it indicates elevated risk (prob > ~0.35),
            # so it escalates suspicious accounts rather than adding baseline noise to all
            m_signal = max(0.0, p.model_score - 35.0) * (100.0 / 65.0)
            fused = 0.45 * p.rule_score + 0.15 * p.network_score + 0.40 * m_signal
            if p.rule_score >= 30 and p.model_score >= 60:   # rule + model concur
                fused += 8
                p.reasons.append("Rule triggers and the model score agree — corroborated fraud signal")
            p.risk_score = round(min(fused, 100.0), 1)
        else:
            p.risk_score = round(0.65 * p.rule_score + 0.35 * p.network_score, 1)

    # ring propagation
    PROP_FRACTION = 0.45
    HUB_THRESHOLD = 38.0
    base_scores = {a: p.risk_score for a, p in profiles.items()}
    for acct, p in profiles.items():
        neighbour_hub = 0.0
        for u, _, _ in G.in_edges(acct, keys=True):
            neighbour_hub = max(neighbour_hub, base_scores.get(u, 0.0))
        for _, v, _ in G.out_edges(acct, keys=True):
            neighbour_hub = max(neighbour_hub, base_scores.get(v, 0.0))
        eligible = (
            p.passthrough_ratio >= 0.80
            or p.structuring_hits >= 1
            or p.double_leg_structuring
            or p.rapid_passthrough
            or p.velocity_burst
            or p.in_cycle
            or p.scam_receiver
        )
        if neighbour_hub >= HUB_THRESHOLD and eligible:
            lifted = min(100.0, p.risk_score + PROP_FRACTION * (neighbour_hub - p.risk_score))
            if lifted > p.risk_score + 1:
                p.risk_score = round(lifted, 1)
                p.reasons.append("Beneficiaries in known mule cluster — directly connected to a high-risk hub account")

    for acct, p in profiles.items():
        if p.risk_score >= 70:
            p.risk_band = "Critical"
        elif p.risk_score >= 45:
            p.risk_band = "High"
        elif p.risk_score >= 25:
            p.risk_band = "Medium"
        else:
            p.risk_band = "Low"
        _assign_typologies(p)

    return profiles


# ===========================================================================
# Incident Response — money-trail tracing + alerts.
# ===========================================================================
def trace_money_trail(G: nx.MultiDiGraph, account: str, max_depth: int = 6):
    trail = []
    visited = {account}
    current = account
    for _ in range(max_depth):
        out = list(G.out_edges(current, data=True))
        if not out:
            break
        out_sorted = sorted(out, key=lambda e: e[2]["value"], reverse=True)
        nxt = next((e for e in out_sorted if e[1] not in visited), None)
        if nxt is None:
            break
        u, v, d = nxt
        trail.append(
            {
                "from": u,
                "from_bic": G.nodes[u].get("bic", ""),
                "to": v,
                "to_bic": G.nodes[v].get("bic", ""),
                "value": d["value"],
                "ts": d["ts"].strftime("%Y-%m-%d %H:%M:%S"),
                "txn_id": d["txn_id"],
            }
        )
        visited.add(v)
        current = v
    return trail


def trace_upstream(G: nx.MultiDiGraph, account: str, max_sources: int = 25):
    sources = []
    for u, _, d in G.in_edges(account, data=True):
        sources.append(
            {
                "from": u,
                "from_bic": G.nodes[u].get("bic", ""),
                "value": d["value"],
                "ts": d["ts"].strftime("%Y-%m-%d %H:%M:%S"),
                "txn_id": d["txn_id"],
            }
        )
    sources.sort(key=lambda x: x["ts"])
    return sources[:max_sources]


def _recommend(p: AccountProfile) -> str:
    if p.app_victim:
        return (
            "Treat as a live APP scam. Attempt beneficiary recall while funds may still "
            "sit in the beneficiary account, contact the victim's institution, apply "
            "vulnerable-customer treatment, and place a mule-account hold on the "
            "beneficiary and its downstream chain. File with the cyber-crime portal."
        )
    if p.risk_band == "Critical":
        return (
            "Immediate outbound hold. Freeze onward transfers, notify the holding "
            "institution and every downstream beneficiary on the money trail, and open "
            "a case for investigation. File SAR/STR where thresholds are met."
        )
    if p.risk_band == "High":
        return (
            "Escalate to fraud operations for triage. Place enhanced monitoring, apply a "
            "mule-account hold on suspicious credits, and request supporting KYC from the "
            "holding institution."
        )
    if p.risk_band == "Medium":
        return "Add to watchlist and review alongside related accounts in the same case; tighten new-beneficiary friction."
    return "No action; retain for trend baseline and model tuning."


def build_incident_alert(G, profiles, account: str) -> dict:
    p = profiles[account]
    return {
        "suspect_account": account,
        "holding_lfi": p.bic,
        "risk_score": p.risk_score,
        "risk_band": p.risk_band,
        "typologies": p.typologies,
        "reasons": p.reasons,
        "rule_score": round(p.rule_score, 1),
        "network_score": round(p.network_score, 1),
        "model_score": round(p.model_score, 1),
        "model_prob": round(p.model_prob, 4),
        "model_drivers": p.model_drivers,
        "inbound_value": round(p.in_value, 2),
        "outbound_value": round(p.out_value, 2),
        "distinct_funders": p.distinct_senders,
        "distinct_beneficiaries": p.distinct_recipients,
        "funders_sample": trace_upstream(G, account),
        "money_trail": trace_money_trail(G, account),
        "recommended_action": _recommend(p),
    }


# ===========================================================================
# Case construction — cluster flagged accounts into investigable cases.
# ===========================================================================
def build_cases(G: nx.MultiDiGraph, profiles: dict[str, AccountProfile]) -> list[dict]:
    seeds = {a for a, p in profiles.items() if p.risk_band in ("Critical", "High")}
    if not seeds:
        return []

    # Phase 1 — cluster the High/Critical "seed" accounts into case cores, connected by
    # direct money movement or a conduit that receives from one seed and forwards to
    # another (a layering hop that dipped just below the flag line).
    S = nx.Graph()
    S.add_nodes_from(seeds)
    for u, v, _ in G.edges(keys=True):
        if u in seeds and v in seeds:
            S.add_edge(u, v)
    receives_from = defaultdict(set)  # mid -> {seed senders into mid}
    forwards_to = defaultdict(set)    # mid -> {seed recipients from mid}
    for u, v, _ in G.edges(keys=True):
        if u in seeds and v not in seeds:
            receives_from[v].add(u)
        if v in seeds and u not in seeds:
            forwards_to[u].add(v)
    for mid in set(receives_from) & set(forwards_to):
        mp = profiles.get(mid)
        if mp is None or mp.risk_score < 15:
            continue
        for s in receives_from[mid]:
            for d in forwards_to[mid]:
                S.add_edge(s, d)

    comp_id = {}
    for i, comp in enumerate(nx.connected_components(S)):
        for a in comp:
            comp_id[a] = i
    members_by_case = defaultdict(set)
    for a in seeds:
        members_by_case[comp_id[a]].add(a)

    # Phase 2 — attach each Medium-band account to the case of the highest-risk seed it
    # is directly connected to. Medium accounts are context leaves: they never merge two
    # separate seed cores (which is what produced giant cross-ring blobs).
    medium = {a for a, p in profiles.items() if p.risk_band == "Medium"}
    for m in medium:
        connected = {s for s in G.predecessors(m) if s in seeds} | \
                    {s for s in G.successors(m) if s in seeds}
        if connected:
            best = max(connected, key=lambda s: profiles[s].risk_score)
            members_by_case[comp_id[best]].add(m)

    cases = []
    cid = 0
    for comp in sorted(members_by_case.values(), key=len, reverse=True):
        members = [a for a in comp if a in profiles]
        if not members:
            continue
        cid += 1
        member_profiles = [profiles[a] for a in members]
        # value moved: sum of transactions with at least one endpoint in the case
        val, internal_txns = 0.0, 0
        comp_set = set(comp)
        for u, v, d in G.edges(data=True):
            if u in comp_set and v in comp_set:
                val += d["value"]
                internal_txns += 1
        typ_weight = defaultdict(float)
        for mp in member_profiles:
            for t in mp.typologies:
                typ_weight[t] += mp.risk_score
        if internal_txns == 0:
            # isolated account(s): show the throughput they handled
            val = sum(max(mp.in_value, mp.out_value) for mp in member_profiles)
        dominant = min(typ_weight, key=lambda t: (-typ_weight[t], t)) if typ_weight else "money_mule"
        all_typ = sorted(typ_weight, key=lambda t: (-typ_weight[t], t))
        top = min(member_profiles, key=lambda mp: (-mp.risk_score, mp.account))   # ties: lowest account ID
        max_risk = top.risk_score
        band = ("Critical" if max_risk >= 70 else "High" if max_risk >= 45
                else "Medium" if max_risk >= 25 else "Low")
        lfis = sorted({mp.bic for mp in member_profiles if mp.bic})
        cases.append({
            "case_id": f"CASE-{cid:03d}",
            "dominant_typology": dominant,
            "typologies": all_typ,
            "risk_band": band,
            "max_risk": max_risk,
            "member_count": len(members),
            "value_moved": round(val, 2),
            "internal_txns": internal_txns,
            "lead_account": top.account,
            "lead_lfi": top.bic,
            "institutions": lfis,
            "members": sorted(members, key=lambda a: (-profiles[a].risk_score, a)),
        })
    cases.sort(key=lambda c: (-c["max_risk"], -c["value_moved"], c["lead_account"]))
    # renumber case ids by final sorted order for a clean queue
    for i, c in enumerate(cases, 1):
        c["case_id"] = f"CASE-{i:03d}"
    return cases


# ===========================================================================
# Reporting
# ===========================================================================
def build_report(df, G, profiles, top_n: int = 60) -> dict:
    flagged = [p for p in profiles.values() if p.risk_band in ("Critical", "High", "Medium")]
    flagged.sort(key=lambda p: p.risk_score, reverse=True)
    suspect_accts = {p.account for p in flagged}

    # trend of value flowing through flagged accounts
    daily = defaultdict(float)
    for _, r in df.iterrows():
        if r["sender_acct"] in suspect_accts or r["recipient_acct"] in suspect_accts:
            daily[r["ts"].strftime("%Y-%m-%d")] += float(r["value"])
    trend = [{"date": d, "value": round(v, 2)} for d, v in sorted(daily.items())]

    # per-institution benchmarking
    by_lfi = defaultdict(lambda: {"critical": 0, "high": 0, "medium": 0, "exposure": 0.0})
    for p in flagged:
        by_lfi[p.bic][p.risk_band.lower()] += 1
        by_lfi[p.bic]["exposure"] += p.in_value
    benchmark = [
        {"lfi": bic, **{k: (round(v, 2) if k == "exposure" else v) for k, v in stats.items()}}
        for bic, stats in sorted(by_lfi.items(), key=lambda kv: -kv[1]["exposure"])
    ]

    # typology breakdown (accounts carrying each typology)
    typ_counts = defaultdict(int)
    typ_value = defaultdict(float)
    for p in flagged:
        throughput = max(p.in_value, p.out_value)
        for t in p.typologies:
            typ_counts[t] += 1
            typ_value[t] += throughput
    typology_breakdown = [
        {
            "key": k,
            "label": TYPOLOGIES[k]["label"],
            "short": TYPOLOGIES[k]["short"],
            "stage": TYPOLOGIES[k]["stage"],
            "definition": TYPOLOGIES[k]["definition"],
            "count": typ_counts.get(k, 0),
            "value": round(typ_value.get(k, 0.0), 2),
        }
        for k in TYPOLOGIES
    ]

    cases = build_cases(G, profiles)
    alert_count = sum(1 for p in flagged if p.risk_score >= ALERT_THRESHOLD)

    # taxonomy coverage: attach live detected counts to detectable stages
    taxonomy = []
    for entry in TAXONOMY:
        e = dict(entry)
        if e.get("detectable") and e.get("typologies"):
            e["detected"] = sum(typ_counts.get(t, 0) for t in e["typologies"])
        else:
            e["detected"] = 0
        taxonomy.append(e)

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_transactions": int(len(df)),
        "total_accounts": G.number_of_nodes(),
        "total_value": round(float(df["value"].sum()), 2),
        "flagged_counts": {
            "critical": sum(1 for p in flagged if p.risk_band == "Critical"),
            "high": sum(1 for p in flagged if p.risk_band == "High"),
            "medium": sum(1 for p in flagged if p.risk_band == "Medium"),
            "total": len(flagged),
        },
        "case_count": len(cases),
        "alert_count": alert_count,
        "alert_threshold": ALERT_THRESHOLD,
        "typology_breakdown": typology_breakdown,
        "taxonomy": taxonomy,
        "cases": cases,
        "top_suspects": [
            {
                "account": p.account,
                "lfi": p.bic,
                "risk_score": p.risk_score,
                "risk_band": p.risk_band,
                "typologies": p.typologies,
                "rule_score": round(p.rule_score, 1),
                "network_score": round(p.network_score, 1),
                "model_score": round(p.model_score, 1),
                "model_prob": round(p.model_prob, 4),
                "model_drivers": p.model_drivers,
                "in_value": round(p.in_value, 2),
                "out_value": round(p.out_value, 2),
                "distinct_senders": p.distinct_senders,
                "distinct_recipients": p.distinct_recipients,
                "reasons": p.reasons,
            }
            for p in flagged[:top_n]
        ],
        "trend": trend,
        "benchmark": benchmark,
    }


def _naive_rule_contrast(df):
    """PaySim ships a naive business rule (isFlaggedFraud). Contrast it with the model."""
    if "isFlaggedFraud" not in df.columns or "isFraud" not in df.columns:
        return None
    y = df["isFraud"].astype(int).values
    flag = df["isFlaggedFraud"].astype(int).values
    tp = int(((flag == 1) & (y == 1)).sum())
    fp = int(((flag == 1) & (y == 0)).sum())
    fn = int(((flag == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return {"name": "PaySim isFlaggedFraud (amount > 200k TRANSFER)",
            "flagged": int(flag.sum()), "caught": tp,
            "precision": round(prec, 4), "recall": round(rec, 4)}


def run_pipeline(path_or_df, cfg: Config = CONFIG):
    df = load_transactions(path_or_df)
    G = build_graph(df)
    profiles = extract_profiles(G, cfg)

    # train the explainable model when ground-truth labels are present, then chain it in
    model_acc, model_block = None, None
    if "isFraud" in df.columns and df["isFraud"].nunique() > 1:
        try:
            import model as fraud_model
            bundle = fraud_model.train_and_score(df, df["isFraud"].astype(int).values)
            model_acc = fraud_model.account_scores(bundle)
            model_block = {
                "enabled": True,
                "algorithm": bundle["algorithm"],
                "metrics": bundle["metrics"],
                "importance": bundle["importance"],
                "pr_curve": bundle["pr_curve"],
                "baseline_pr": round(float(df["isFraud"].mean()), 4),
                "naive_rule": _naive_rule_contrast(df),
                "chain": {
                    "weights": {"rules": 0.45, "network": 0.15, "model": 0.40},
                    "agreement_bonus": 8,
                    "note": "Final risk score blends the typology rule score, the network-centrality "
                            "score and the learned model score; when strong rule triggers and a high "
                            "model probability agree, a corroboration bonus is added.",
                },
            }
        except Exception as e:
            model_block = {"enabled": False, "error": str(e)}

    profiles = score_accounts(G, profiles, cfg, model_acc=model_acc)
    report = build_report(df, G, profiles)
    report["model"] = model_block or {"enabled": False}
    return df, G, profiles, report


# ===========================================================================
# CLI
# ===========================================================================
if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "transactions.csv"
    df, G, profiles, report = run_pipeline(path)

    print("=" * 74)
    print("ACCENTURE PAYMENTS FRAUD AGENT — RUN REPORT")
    print("=" * 74)
    print(f"Transactions ingested : {report['total_transactions']:,}")
    print(f"Accounts analysed     : {report['total_accounts']:,}")
    fc = report["flagged_counts"]
    print(f"Flagged  Critical={fc['critical']}  High={fc['high']}  Medium={fc['medium']}  (total {fc['total']})")
    print(f"Cases assembled       : {report['case_count']}")
    print("-" * 74)
    print("TYPOLOGY BREAKDOWN (flagged accounts carrying each)")
    for t in report["typology_breakdown"]:
        if t["count"]:
            print(f"  {t['label']:38} {t['count']:>4}   AED {t['value']:>14,.0f}")
    print("-" * 74)
    print("TOP CASES")
    for c in report["cases"][:8]:
        print(f"\n  {c['case_id']}  [{TYPOLOGIES[c['dominant_typology']]['short']}]  {c['risk_band']}")
        print(f"    {c['member_count']} accounts · AED {c['value_moved']:,.0f} moved · lead {c['lead_account'][-6:]} ({c['lead_lfi']})")
        print(f"    typologies: {', '.join(TYPOLOGIES[t]['short'] for t in c['typologies'])}")

    try:
        with open("ground_truth.json") as f:
            gt = json.load(f)
        truth = set()
        for k, v in gt.items():
            if k == "merchants_benign":
                continue
            truth.update(v if isinstance(v, list) else [v])
        top_set = {s["account"] for s in report["top_suspects"]}
        print("\n" + "=" * 74)
        print(f"VALIDATION: {len(truth & top_set)}/{len(truth)} known fraud accounts in top suspects")
        print("=" * 74)
    except FileNotFoundError:
        pass
