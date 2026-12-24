"""
canonical_schema.py — the universal BFSI fraud attribute model.

One versioned dictionary of every attribute a bank's fraud function typically works with,
across detection, investigation, prevention, operations and analytics. Client feeds are
mapped onto these canonical names by schema_mapper.py, so onboarding a new client is a
mapping exercise, not a code change.

Each attribute carries:
    group     the domain it belongs to
    dtype     str | num | int | bool | ts | enum
    req       "mandatory" (engine will not run without it) | "core" (materially degrades
              capability if absent) | "optional" (enriches)
    default   value used when the client cannot supply it
    aliases   the column names clients actually use, for automatic mapping
    purpose   what the agent does with it
    enum      permitted normalised values, where applicable

Adding a client-specific attribute never requires touching the engine: unmapped columns are
retained with an ``x_`` prefix and are available to the feature store and rule lab.
"""
from __future__ import annotations

SCHEMA_VERSION = "1.0.0"

# group, name, dtype, req, default, aliases, purpose
_A = [
    # ---------------- 1. Transaction core ----------------
    ("txn", "txn_id", "str", "mandatory", None, ["transaction id", "txn ref", "pmt ref", "payment ref", "payment reference", "payment id", "trans_id", "reference", "e2e id", "end to end id", "uetr"], "Unique reference; deduplication"),
    ("txn", "ts", "ts", "mandatory", None, ["timestamp of transaction (payment release)", "timestamp", "txn date", "transaction datetime", "value_datetime", "booking date", "posting date", "trans_date_trans_time", "step"], "Velocity, dormancy, sequencing, out-of-time backtest"),
    ("txn", "value", "num", "mandatory", None, ["value of transaction", "amount", "txn amount", "amt", "transaction value", "payment amount"], "Structuring, spikes, value-at-risk, cost model"),
    ("txn", "currency", "str", "core", "GBP", ["ccy", "currency code", "txn currency"], "Multi-currency normalisation and reporting"),
    ("txn", "amount_base", "num", "optional", None, ["base amount", "amount gbp", "amount in base ccy"], "Cross-currency comparability"),
    ("txn", "direction", "enum", "core", "outbound", ["dr_cr", "debit credit", "txn direction", "flow"], "Inbound vs outbound flow in the graph"),
    ("txn", "txn_type", "str", "core", "TRANSFER", ["type", "transaction type", "payment type"], "PaySim-style type mapping; typology gating"),
    ("txn", "channel", "enum", "core", "TRANSFER", ["delivery channel", "payment channel", "chnl", "origination channel"], "Unlocks ACH mule, cheque fraud, debit anomaly, card ATO"),
    ("txn", "scheme", "str", "optional", "", ["payment scheme", "rail", "network", "clearing system"], "Rail-specific rules (FPS, SEPA, UPI, IMPS, RTGS, ACH, SWIFT)"),
    ("txn", "status", "str", "optional", "SETTLED", ["txn status", "payment status"], "Excluding rejected/reversed items from behavioural baselines"),
    ("txn", "narrative", "str", "optional", "", ["reference text", "remittance info", "description", "payment reference", "narration"], "Free-text signals; scam-narrative keyword detection"),
    ("txn", "cross_border", "bool", "core", 0, ["is cross border", "international", "xborder", "foreign txn"], "Card ATO fingerprint and geographic risk"),
    ("txn", "country_from", "str", "optional", "", ["origin country", "sender country"], "Geographic corridors and sanctions exposure"),
    ("txn", "country_to", "str", "optional", "", ["destination country", "beneficiary country"], "High-risk corridor detection"),
    ("txn", "mcc", "str", "optional", "", ["merchant category code", "merchant_category", "category"], "High-risk merchant exposure"),
    ("txn", "mcc_highrisk", "bool", "optional", 0, ["high risk mcc", "risky merchant"], "CDD risk scoring input"),
    ("txn", "merchant_id", "str", "optional", "", ["merchant", "merchant name", "acceptor id"], "Merchant-level concentration and bust-out"),

    # ---------------- 2. Parties and accounts ----------------
    ("party", "sender_acct", "str", "mandatory", None, ["sender account number", "debtor account", "from account", "originator account", "nameorig", "cc_num", "account id"], "Graph node \u2014 the account being scored"),
    ("party", "recipient_acct", "str", "mandatory", None, ["recipient account number", "creditor account", "to account", "beneficiary account", "namedest", "payee account"], "Graph node \u2014 the counterparty"),
    ("party", "sender_bic", "str", "mandatory", None, ["sender bic", "debtor bic", "originating institution", "originating bank", "from bank", "sender sort code", "sender ifsc"], "Institution attribution"),
    ("party", "recipient_bic", "str", "mandatory", None, ["recipient bic", "creditor bic", "beneficiary bank", "to bank", "receiver sort code"], "Institution attribution and cross-institution analysis"),
    ("party", "sender_acct_type", "str", "optional", "", ["account type", "product type", "acct category"], "Peer-group baselining"),
    ("party", "sender_acct_open_date", "ts", "core", None, ["account opening date", "acct open dt", "relationship start"], "Account tenure \u2014 new-account and bust-out risk"),
    ("party", "sender_balance_before", "num", "optional", None, ["oldbalanceorg", "balance before", "opening balance"], "Drain and pass-through ratio"),
    ("party", "sender_balance_after", "num", "optional", None, ["newbalanceorig", "balance after", "closing balance"], "Drain and pass-through ratio"),
    ("party", "recipient_balance_before", "num", "optional", None, ["oldbalancedest"], "Beneficiary accumulation"),
    ("party", "recipient_balance_after", "num", "optional", None, ["newbalancedest"], "Beneficiary accumulation"),
    ("party", "sender_acct_status", "str", "optional", "ACTIVE", ["account status", "acct state"], "Dormant-reactivation context"),
    ("party", "branch", "str", "optional", "", ["branch code", "branch id", "sol id"], "Branch-level concentration"),

    # ---------------- 3. Customer and identity (KYC) ----------------
    ("kyc", "cust_id", "str", "core", "", ["customer id", "cif", "party id", "client id", "ucic"], "Stable customer key across accounts"),
    ("kyc", "cust_name", "str", "core", "", ["customer name", "account holder", "party name", "full name", "name"], "Fuzzy entity resolution; sanctions and PEP screening"),
    ("kyc", "cust_phone", "str", "core", "", ["phone", "mobile", "contact number", "msisdn", "telephone"], "Entity corroboration \u2014 two-signal match rule"),
    ("kyc", "cust_email", "str", "core", "", ["email", "email address", "e-mail"], "Entity corroboration; synthetic-identity detection"),
    ("kyc", "cust_address", "str", "core", "", ["address", "residential address", "addr", "postal address"], "Entity corroboration and CDD risk"),
    ("kyc", "cust_dob", "ts", "optional", None, ["date of birth", "dob", "birth date"], "Identity matching and synthetic-identity signals"),
    ("kyc", "cust_postcode", "str", "optional", "", ["postcode", "zip", "post code", "pin code"], "Address clustering"),
    ("kyc", "cust_nationality", "str", "optional", "", ["nationality", "citizenship"], "Sanctions and jurisdiction risk"),
    ("kyc", "cust_residency", "str", "optional", "", ["country of residence", "residency"], "Jurisdiction risk"),
    ("kyc", "cust_segment", "str", "optional", "", ["segment", "customer segment", "tier"], "Peer-group baselining"),
    ("kyc", "cust_occupation", "str", "optional", "", ["occupation", "employment", "industry"], "Expected-activity profiling"),
    ("kyc", "cust_risk_rating", "str", "optional", "", ["kyc risk rating", "customer risk", "aml risk rating"], "CDD tiering input"),
    ("kyc", "kyc_refresh_date", "ts", "optional", None, ["last kyc review", "cdd review date", "periodic review"], "Due-diligence currency"),
    ("kyc", "pep_flag", "bool", "optional", 0, ["is pep", "politically exposed"], "PEP screening corroboration"),
    ("kyc", "sanctions_flag", "bool", "optional", 0, ["sanction hit", "is sanctioned"], "Sanctions screening corroboration"),
    ("kyc", "id_doc_type", "str", "optional", "", ["identity document", "id type"], "Onboarding fraud signals"),
    ("kyc", "id_doc_number", "str", "optional", "", ["id number", "document number", "national id"], "Identity clustering"),

    # ---------------- 4. Device and session ----------------
    ("device", "sender_device", "str", "core", "", ["device id", "device fingerprint", "deviceid", "hardware id"], "Strong linkage signal for entity resolution"),
    ("device", "sender_contact", "str", "optional", "", ["contact id", "contact hash"], "Strong linkage signal for entity resolution"),
    ("device", "device_new", "bool", "core", 0, ["is new device", "first seen device", "unrecognised device"], "Card account takeover \u2014 unlocks the 14th typology"),
    ("device", "device_type", "str", "optional", "", ["device category", "platform"], "Channel-behaviour baselining"),
    ("device", "device_os", "str", "optional", "", ["os", "operating system"], "Device profiling"),
    ("device", "device_first_seen", "ts", "optional", None, ["device first seen", "device registered"], "Device tenure"),
    ("device", "device_age_days", "int", "optional", 0, ["device age"], "Device tenure risk"),
    ("device", "device_rep_bad", "bool", "optional", 0, ["device reputation", "bad device", "device blacklist"], "Consortium device intelligence"),
    ("device", "device_emulator", "bool", "optional", 0, ["is emulator", "emulator detected"], "Automation and bot detection"),
    ("device", "device_rooted", "bool", "optional", 0, ["rooted", "jailbroken", "compromised device"], "Malware-assisted ATO"),
    ("device", "ip_address", "str", "optional", "", ["ip", "client ip", "source ip"], "IP clustering"),
    ("device", "ip_rep_bad", "bool", "optional", 0, ["ip reputation", "bad ip", "ip blacklist"], "Threat-intelligence signal"),
    ("device", "ip_country_foreign", "bool", "optional", 0, ["foreign ip", "ip country mismatch"], "Geographic anomaly"),
    ("device", "vpn_proxy", "bool", "optional", 0, ["is vpn", "proxy detected", "tor"], "Obfuscation signal"),
    ("device", "geo_lat", "num", "optional", None, ["latitude", "lat"], "Geo-velocity computation"),
    ("device", "geo_lon", "num", "optional", None, ["longitude", "lon", "long"], "Geo-velocity computation"),
    ("device", "geo_velocity_kmh", "num", "optional", 0, ["geo velocity", "travel speed"], "Impossible-travel detection"),
    ("device", "impossible_travel", "bool", "optional", 0, ["impossible travel flag"], "Session anomaly"),
    ("device", "session_id", "str", "optional", "", ["session", "session ref"], "Session stitching"),
    ("device", "session_len_s", "num", "optional", 0, ["session length", "session duration"], "Behavioural anomaly"),
    ("device", "typing_anomaly", "bool", "optional", 0, ["keystroke anomaly", "typing cadence"], "Behavioural biometrics"),
    ("device", "bio_match", "num", "optional", 1.0, ["biometric score", "bio match score", "face match"], "Behavioural and physical biometrics"),

    # ---------------- 5. Authentication ----------------
    ("auth", "auth_method", "str", "core", "", ["authentication method", "auth type", "verification method"], "SCA posture and step-up context"),
    ("auth", "sca_applied", "bool", "optional", 0, ["sca", "strong auth applied", "psd2 sca"], "PSD2 SCA compliance evidence"),
    ("auth", "sca_exemption", "str", "optional", "", ["sca exemption", "exemption reason"], "Exemption abuse detection"),
    ("auth", "failed_auth", "int", "optional", 0, ["failed attempts", "auth failures", "login failures"], "Takeover fingerprint"),
    ("auth", "otp_result", "str", "optional", "", ["otp outcome", "otp status"], "Authentication outcome"),
    ("auth", "three_ds_result", "str", "optional", "", ["3ds", "3d secure result", "acs result"], "Card-not-present authentication"),
    ("auth", "step_up_triggered", "bool", "optional", 0, ["step up", "challenge issued"], "Control-effectiveness evidence"),

    # ---------------- 6. Payee and beneficiary ----------------
    ("payee", "payee_id", "str", "core", "", ["beneficiary id", "payee ref"], "Per-payee behavioural sequences \u2014 APP scam detection"),
    ("payee", "payee_new", "bool", "core", 0, ["is new payee", "first payment to payee", "new beneficiary"], "APP, investment and romance scam detectors"),
    ("payee", "payee_added_date", "ts", "optional", None, ["payee created", "beneficiary added"], "Payee tenure \u2014 scam escalation timing"),
    ("payee", "cop_result", "str", "optional", "", ["confirmation of payee", "cop outcome", "payee verification"], "Consent-integrity control evidence"),
    ("payee", "payee_type", "str", "optional", "", ["beneficiary type", "payee category"], "Business vs personal payee risk"),
    ("payee", "mandate_ref", "str", "optional", "", ["mandate", "standing order ref", "di ref"], "Mandate-redirection detection"),

    # ---------------- 7. Card specific ----------------
    ("card", "pan_token", "str", "optional", "", ["card token", "pan", "card number", "masked pan"], "Card-level aggregation"),
    ("card", "card_bin", "str", "optional", "", ["bin", "iin", "issuer bin"], "Issuer and product profiling"),
    ("card", "card_product", "str", "optional", "", ["card type", "product"], "Product-level baselining"),
    ("card", "entry_mode", "str", "optional", "", ["pos entry mode", "capture method"], "CP vs CNP risk"),
    ("card", "cnp_flag", "bool", "optional", 0, ["card not present", "is cnp"], "CNP fraud typology"),
    ("card", "wallet_token", "str", "optional", "", ["wallet", "token requestor"], "Wallet provisioning fraud"),
    ("card", "terminal_id", "str", "optional", "", ["tid", "terminal"], "Terminal-level concentration"),
    ("card", "acquirer", "str", "optional", "", ["acquiring bank", "acquirer id"], "Acquirer concentration"),
    ("card", "auth_code", "str", "optional", "", ["authorisation code", "approval code"], "Authorisation reconciliation"),
    ("card", "decline_reason", "str", "optional", "", ["response code", "decline code"], "Decline-pattern analysis"),

    # ---------------- 8. Behavioural aggregates (derived if absent) ----------------
    ("behaviour", "acct_txn_count_24h", "int", "optional", None, ["txn count 24h", "velocity 24h"], "Velocity detection (derived when absent)"),
    ("behaviour", "acct_txn_value_24h", "num", "optional", None, ["txn value 24h"], "Velocity detection (derived when absent)"),
    ("behaviour", "acct_median_amount", "num", "optional", None, ["median txn amount", "avg amount"], "Out-of-pattern scoring (derived when absent)"),
    ("behaviour", "acct_dormancy_days", "int", "optional", None, ["days since last txn", "dormancy"], "Dormant-reactivation (derived when absent)"),
    ("behaviour", "acct_chargeback_count", "int", "optional", 0, ["prior chargebacks", "cb count"], "Historic dispute propensity"),
    ("behaviour", "recip_shared_mule", "bool", "optional", 0, ["shared mule", "known mule beneficiary"], "Consortium mule intelligence"),
    ("behaviour", "cross_inst_fraud", "bool", "optional", 0, ["cross institution flag", "consortium hit"], "Consortium fraud intelligence"),

    # ---------------- 9. Alert, case and investigation ----------------
    ("case", "alert_id", "str", "optional", "", ["alert ref", "alert number"], "Alert lineage and dedup measurement"),
    ("case", "alert_ts", "ts", "optional", None, ["alert datetime", "alert raised"], "Detection latency measurement"),
    ("case", "alert_rule", "str", "optional", "", ["rule fired", "scenario", "rule id"], "Incumbent rule benchmarking"),
    ("case", "alert_score", "num", "optional", None, ["incumbent score", "risk score"], "Champion-challenger against the incumbent"),
    ("case", "case_id", "str", "optional", "", ["investigation id", "case ref"], "Case linkage"),
    ("case", "case_status", "str", "optional", "", ["investigation status", "case state"], "Workflow state measurement"),
    ("case", "analyst_id", "str", "optional", "", ["investigator", "assigned to", "owner"], "Analyst productivity and four-eyes"),
    ("case", "disposition", "str", "optional", "", ["outcome", "case outcome", "closure reason"], "Label source \u2014 feeds the retraining loop"),
    ("case", "disposition_ts", "ts", "optional", None, ["closed date", "outcome date"], "Label latency measurement"),
    ("case", "handling_time_min", "num", "optional", None, ["investigation time", "handling time", "aht"], "Cost model and productivity baseline"),
    ("case", "queue", "str", "optional", "", ["work queue", "team"], "Queue-level SLA"),
    ("case", "priority", "str", "optional", "", ["severity", "case priority"], "SLA banding"),
    ("case", "sla_breach", "bool", "optional", 0, ["sla missed", "breached"], "SLA adherence measurement"),
    ("case", "reviewer_id", "str", "optional", "", ["checker", "second reviewer", "qa reviewer"], "Four-eyes coverage evidence"),

    # ---------------- 10. Outcome, loss and recovery ----------------
    ("outcome", "isFraud", "bool", "core", None, ["is fraud", "fraud flag", "confirmed fraud", "fraud_ind", "label", "target", "is_fraud"], "The supervised layer \u2014 model labs, governance, evaluation"),
    ("outcome", "fraud_type", "str", "optional", "", ["fraud category", "typology", "mo"], "Per-typology recall measurement"),
    ("outcome", "fraud_confirmed_ts", "ts", "optional", None, ["confirmation date", "fraud confirmed"], "Label-latency analysis"),
    ("outcome", "loss_gross", "num", "optional", None, ["gross loss", "fraud loss"], "Value-at-risk and cost model"),
    ("outcome", "loss_net", "num", "optional", None, ["net loss", "loss after recovery"], "Net exposure"),
    ("outcome", "recovered_amount", "num", "optional", None, ["recovery", "amount recovered", "funds returned"], "Recovery-rate measurement"),
    ("outcome", "reimbursed_flag", "bool", "optional", 0, ["customer reimbursed", "app reimbursement"], "APP reimbursement exposure \u2014 the P&L lever"),
    ("outcome", "reimbursed_amount", "num", "optional", None, ["reimbursement amount"], "Reimbursement cost quantification"),
    ("outcome", "chargeback_ref", "str", "optional", "", ["chargeback id", "dispute ref"], "Chargeback-driven labels"),
    ("outcome", "recovery_status", "str", "optional", "", ["recall status", "freeze status"], "Recovery workflow measurement"),

    # ---------------- 11. Regulatory and reporting ----------------
    ("reg", "sar_ref", "str", "optional", "", ["sar id", "str reference", "suspicious activity report"], "SAR workflow and clock"),
    ("reg", "sar_filed_ts", "ts", "optional", None, ["sar filed date", "filing date"], "30-day regulatory clock"),
    ("reg", "reportable_flag", "bool", "optional", 0, ["reportable", "regulatory reportable"], "Regulatory reporting scope"),
    ("reg", "regulator", "str", "optional", "", ["reporting authority", "jurisdiction regulator"], "Multi-jurisdiction reporting"),
    ("reg", "watchlist_hit_ref", "str", "optional", "", ["screening hit", "sanction hit ref"], "Screening lineage"),

    # ---------------- 12. Model, scoring and decision ----------------
    ("model", "model_id", "str", "optional", "", ["scoring model", "model name"], "Model lineage in governance"),
    ("model", "model_version", "str", "optional", "", ["model ver", "version"], "Model lineage and drift attribution"),
    ("model", "decision", "enum", "optional", "", ["action", "outcome decision", "auth decision"], "Decision-contract benchmarking"),
    ("model", "decision_ts", "ts", "optional", None, ["decision time"], "Decision latency"),
    ("model", "decision_reason", "str", "optional", "", ["reason code", "decline reason code"], "Explainability benchmarking"),
    ("model", "override_flag", "bool", "optional", 0, ["manual override", "analyst override"], "Override-rate governance metric"),
    ("model", "override_reason", "str", "optional", "", ["override rationale"], "Override governance"),
]

ENUMS = {
    "channel": ["TRANSFER", "CARD", "ACH", "CHEQUE", "WIRE", "WALLET", "BRANCH", "ATM", "ONLINE", "MOBILE"],
    "direction": ["outbound", "inbound"],
    "decision": ["APPROVE", "STEP_UP", "HOLD", "DECLINE"],
}

# Canonical names the engine natively consumes today (the rest are carried for rules/analytics)
ENGINE_NATIVE = {
    "txn_id", "ts", "value", "sender_acct", "recipient_acct", "sender_bic", "recipient_bic",
    "channel", "cross_border", "mcc", "mcc_highrisk", "sender_device", "sender_contact",
    "device_new", "device_rep_bad", "device_age_days", "device_emulator", "bio_match",
    "typing_anomaly", "ip_rep_bad", "ip_country_foreign", "geo_velocity_kmh",
    "impossible_travel", "auth_method", "failed_auth", "session_len_s",
    "recip_shared_mule", "cross_inst_fraud",
    "cust_name", "cust_phone", "cust_email", "cust_address", "isFraud",
}

CANONICAL = {}
for grp, name, dtype, req, default, aliases, purpose in _A:
    CANONICAL[name] = {"group": grp, "name": name, "dtype": dtype, "req": req,
                       "default": default, "aliases": aliases, "purpose": purpose,
                       "enum": ENUMS.get(name), "engine_native": name in ENGINE_NATIVE}

GROUPS = {
    "txn": "Transaction core", "party": "Parties & accounts", "kyc": "Customer & identity (KYC)",
    "device": "Device & session", "auth": "Authentication", "payee": "Payee & beneficiary",
    "card": "Card specific", "behaviour": "Behavioural aggregates",
    "case": "Alert, case & investigation", "outcome": "Outcome, loss & recovery",
    "reg": "Regulatory & reporting", "model": "Model, scoring & decision",
}

# Capability -> the canonical attributes it needs
CAPABILITIES = {
    "Core detection (graph + behavioural typologies)": ["txn_id", "ts", "value", "sender_acct", "recipient_acct", "sender_bic", "recipient_bic"],
    "Channel & instrument typologies": ["channel"],
    "Card account takeover": ["device_new", "cross_border"],
    "Authorised-push-payment scam detection": ["payee_new"],
    "Entity resolution & synthetic identity": ["cust_name", "cust_phone", "cust_email", "cust_address"],
    "Sanctions / PEP screening & CDD tiering": ["cust_name"],
    "Supervised layer (model labs, governance, evaluation)": ["isFraud"],
    "Incumbent benchmarking (champion-challenger)": ["alert_id", "alert_score"],
    "Operational cost model & SLA analytics": ["handling_time_min", "disposition"],
    "Loss, recovery & reimbursement analytics": ["loss_gross", "reimbursed_flag"],
    "Regulatory reporting analytics": ["sar_ref", "sar_filed_ts"],
}


def by_group():
    out = {}
    for a in CANONICAL.values():
        out.setdefault(a["group"], []).append(a)
    return out


def counts():
    g = by_group()
    return {"version": SCHEMA_VERSION, "attributes": len(CANONICAL), "groups": len(g),
            "mandatory": sum(1 for a in CANONICAL.values() if a["req"] == "mandatory"),
            "core": sum(1 for a in CANONICAL.values() if a["req"] == "core"),
            "optional": sum(1 for a in CANONICAL.values() if a["req"] == "optional"),
            "engine_native": sum(1 for a in CANONICAL.values() if a["engine_native"]),
            "per_group": {k: len(v) for k, v in g.items()}}


# ---------------------------------------------------------------------------
# Readiness classification — computed from the code, not asserted.
#   analysed    consumed today by the model feature store and/or a built-in detector
#   rule_ready  mapped and validated; a declarative rule can use it now with no code
#               change, but the model would need retraining to exploit it
#   analytics   a measurement / benchmarking input rather than a detection signal
#   engineering needs a capability the agent does not have (NLP, geospatial maths)
# ---------------------------------------------------------------------------
NEEDS_ENGINEERING = {
    "narrative":       "free-text semantics \u2014 needs an NLP layer",
    "geo_lat":         "geospatial distance maths \u2014 needs a geo feature",
    "geo_lon":         "geospatial distance maths \u2014 needs a geo feature",
    "id_doc_type":     "document verification \u2014 needs a KYC provider integration",
    "id_doc_number":   "document verification \u2014 needs a KYC provider integration",
    "pan_token":       "tokenised PAN handling \u2014 needs card-vault integration",
    "wallet_token":    "wallet provisioning data \u2014 needs scheme integration",
}
ANALYTICS_GROUPS = {"case", "outcome", "reg", "model"}


def _feature_store_attrs():
    """Attributes the model's feature store actually reads (parsed, not hardcoded)."""
    import os, re
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feature_store.py")
    try:
        src = open(path).read()
    except Exception:
        return set()
    return {n for n in CANONICAL if re.search(r'["\']' + re.escape(n) + r'["\']', src)}


def readiness():
    """Per-attribute status, with the reason. Recomputed from the code each call."""
    fs = _feature_store_attrs()
    out = {}
    for name, a in CANONICAL.items():
        if name in NEEDS_ENGINEERING:
            st, why = "engineering", NEEDS_ENGINEERING[name]
        elif name in fs or a["engine_native"]:
            where = []
            if name in fs:
                where.append("model feature store")
            if a["engine_native"]:
                where.append("built-in detectors")
            st, why = "analysed", "consumed by the " + " and ".join(where)
        elif a["group"] in ANALYTICS_GROUPS:
            st, why = "analytics", "measurement and benchmarking input, not a detection signal"
        else:
            st, why = "rule_ready", "mapped and usable in a declarative rule today; model retraining required to exploit it"
        out[name] = {"status": st, "reason": why, **a}
    return out


def readiness_counts():
    r = readiness()
    c = {}
    for v in r.values():
        c[v["status"]] = c.get(v["status"], 0) + 1
    per_group = {}
    for v in r.values():
        g = per_group.setdefault(v["group"], {})
        g[v["status"]] = g.get(v["status"], 0) + 1
        g["total"] = g.get("total", 0) + 1
    return {"total": len(r), "by_status": c, "per_group": per_group}


if __name__ == "__main__":
    c = counts()
    print(f"canonical schema v{c['version']}: {c['attributes']} attributes across {c['groups']} groups")
    print(f"  mandatory {c['mandatory']} | core {c['core']} | optional {c['optional']} | engine-native {c['engine_native']}")
    for g, n in c["per_group"].items():
        print(f"    {GROUPS[g]:<34} {n}")
