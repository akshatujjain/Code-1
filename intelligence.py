"""
Consortium & third-party intelligence layer.

Real fraud engines lift detection well beyond what raw transactions reveal by
fusing external intelligence: consortium fraud/mule databases, device and
behavioural intelligence, sanctions/PEP watchlists, identity & KYC verification,
email/phone risk, telco SIM-swap signals, credit bureaux and cross-institution
transaction intelligence.

This module models that enrichment layer. In production each SOURCE below maps to
a licensed API (named providers are illustrative of the leading players); here the
signals are *simulated* on the dataset — correlated with the seeded fraud, with
realistic noise on clean accounts — so the console can demonstrate the concrete
detection-rate uplift that consortium data delivers, and map each source to the
taxonomy stage and typologies it unlocks.

Nothing here contacts a network. Signals are deterministic (seeded) per account.
"""
from __future__ import annotations
import hashlib

# ---------------------------------------------------------------------------
# Source catalogue.  Each entry:
#   key, category (+ label), providers (illustrative leaders),
#   contributes (the signal), signal (a representative finding string),
#   stage (taxonomy stage it unlocks), typologies (keys it strengthens),
#   severity (0-100 contribution to the intelligence score),
#   hit_rate (P a genuinely fraudulent, role-relevant account appears),
#   noise_rate (P a clean account gets a benign/false hit),
#   role_independent (fires on any known-bad account regardless of detected role)
# ---------------------------------------------------------------------------
SOURCES = [
    dict(key="consortium_mule", category="consortium",
         category_label="Consortium fraud & mule intelligence",
         providers="Cifas National Fraud Database \u00b7 UK Finance MITS (Mastercard) \u00b7 Early Warning Services \u00b7 FICO Falcon Consortium \u00b7 RBI CFR / NPCI",
         contributes="Cross-institution confirmed-fraud & known-mule flags",
         signal="Listed as a confirmed money mule in a cross-institution fraud database",
         stage=6, typologies=["money_mule", "rapid_dispersal", "layering", "app_scam"],
         severity=60, hit_rate=0.72, noise_rate=0.0015, role_independent=True),
    dict(key="network_txn", category="network_txn",
         category_label="Cross-institution transaction intelligence",
         providers="SWIFT Payment Controls / KYC Registry \u00b7 FinCEN 314(b) \u00b7 Visa & Mastercard risk services",
         contributes="Counterparty-bank risk & confirmed-fraud beneficiary reports",
         signal="Beneficiary institution flagged the counterparty in a confirmed-fraud report",
         stage=5, typologies=["layering", "round_trip", "money_mule"],
         severity=26, hit_rate=0.34, noise_rate=0.003, role_independent=True),
    dict(key="device", category="device",
         category_label="Device & behavioural intelligence",
         providers="LexisNexis ThreatMetrix \u00b7 BioCatch \u00b7 Sift \u00b7 SEON \u00b7 NuData (Mastercard)",
         contributes="Device reputation, device-sharing across accounts, bot & behavioural anomaly",
         signal="Device fingerprint shared across multiple flagged accounts; automation signals present",
         stage=2, typologies=["money_mule", "velocity", "app_scam"],
         severity=28, hit_rate=0.46, noise_rate=0.004, role_independent=False),
    dict(key="sanctions", category="sanctions",
         category_label="Sanctions, watchlist & PEP",
         providers="LSEG World-Check \u00b7 Dow Jones Risk & Compliance \u00b7 ComplyAdvantage \u00b7 OFAC / UN / EU / HMT",
         contributes="Sanctions, PEP and adverse-media matches on parties",
         signal="Counterparty matched a sanctions / PEP / adverse-media watchlist",
         stage=3, typologies=["layering", "round_trip"],
         severity=42, hit_rate=0.14, noise_rate=0.002, role_independent=False),
    dict(key="identity_kyc", category="identity_kyc",
         category_label="Identity & KYC verification",
         providers="Socure \u00b7 Onfido \u00b7 Jumio \u00b7 Trulioo \u00b7 GBG \u00b7 LexisNexis",
         contributes="Synthetic-identity score, document / ID&V result, identity-graph corroboration",
         signal="Elevated synthetic-identity score; document verification inconclusive",
         stage=1, typologies=["money_mule", "app_scam"],
         severity=34, hit_rate=0.30, noise_rate=0.0025, role_independent=False),
    dict(key="email_phone", category="email_phone",
         category_label="Email & phone risk",
         providers="Emailage (LexisNexis) \u00b7 Ekata (Mastercard) \u00b7 Telesign \u00b7 SEON",
         contributes="Email/phone age, disposability, prior-fraud linkage",
         signal="Email and phone recently created and linked to prior fraud reports",
         stage=1, typologies=["app_scam", "money_mule"],
         severity=18, hit_rate=0.30, noise_rate=0.004, role_independent=False),
    dict(key="telco_sim", category="telco",
         category_label="Telco / SIM-swap",
         providers="GSMA Open Gateway \u00b7 TMT ID \u00b7 tru.ID \u00b7 DoT CNAP (India)",
         contributes="Recent SIM-swap & number-porting signals",
         signal="Recent SIM-swap detected on the linked mobile number",
         stage=2, typologies=["app_scam"],
         severity=30, hit_rate=0.22, noise_rate=0.004, role_independent=False),
    dict(key="bureau", category="bureau",
         category_label="Credit bureau",
         providers="Experian \u00b7 Equifax \u00b7 TransUnion \u00b7 CRIF High Mark / CIBIL (India)",
         contributes="Thin-file, application velocity, bust-out risk",
         signal="Thin credit file with a burst of recent applications (bust-out risk)",
         stage=1, typologies=["money_mule"],
         severity=16, hit_rate=0.18, noise_rate=0.003, role_independent=False),
]

# taxonomy stages that external intelligence can newly cover (7 & 8 stay internal)
STAGE_NAMES = {
    1: "Onboarding / Identity", 2: "Authentication / Account Access",
    3: "Transaction Authorization", 5: "Payment Execution / Channel", 6: "Post-Transaction / Recovery",
}

# banding — mirror the engine
def _band(score: float) -> str:
    if score >= 70: return "Critical"
    if score >= 45: return "High"
    if score >= 25: return "Medium"
    return "Low"

ALERT_THRESHOLD = 45


def _rng01(*parts) -> float:
    """Deterministic pseudo-random in [0,1) from stable parts."""
    h = hashlib.md5(("|".join(str(p) for p in parts)).encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def _severity_label(sev: int) -> str:
    return "high" if sev >= 40 else "medium" if sev >= 25 else "low"


def enrich_account(acct: str, typologies: list, is_fraud: bool) -> tuple[int, list]:
    """Return (intelligence_score, hits[]) for one account."""
    hits = []
    total = 0.0
    for i, s in enumerate(SOURCES):
        relevant = bool(set(typologies) & set(s["typologies"]))
        if is_fraud:
            if s["role_independent"] or relevant:
                p = s["hit_rate"]
            else:
                p = s["hit_rate"] * 0.5
        else:
            p = s["noise_rate"]
        if _rng01(acct, s["key"], "fire") < p:
            hits.append({
                "source": s["providers"], "category": s["category"],
                "category_label": s["category_label"], "signal": s["signal"],
                "severity": _severity_label(s["severity"]), "severity_score": s["severity"],
            })
            total += s["severity"]
    return int(min(100.0, total)), hits


def build_intelligence_block(profiles: dict, base_report: dict, ground_truth: dict | None = None) -> dict:
    """Simulate enrichment across all accounts, re-score, and compute the uplift."""
    truth = set()
    if ground_truth:
        for k, v in ground_truth.items():
            if k == "merchants_benign":
                continue
            truth.update(v if isinstance(v, list) else [v])

    per_acct = {}          # acct -> enrichment record
    source_hits = {s["key"]: 0 for s in SOURCES}
    category_hits = {}
    base_flagged, enr_flagged, enr_alerts = set(), set(), set()
    corroborated_alerts = 0

    base_alerts = {p.account for p in profiles.values() if p.risk_score >= ALERT_THRESHOLD}

    for acct, p in profiles.items():
        base = float(p.risk_score)
        if p.risk_band in ("Critical", "High", "Medium"):
            base_flagged.add(acct)
        # simulation propensity: ground truth if we have it, else base risk
        if ground_truth is not None:
            is_fraud = acct in truth
        else:
            is_fraud = _rng01(acct, "prop") < min(1.0, base / 70.0)

        intel, hits = enrich_account(acct, p.typologies, is_fraud)

        for h in hits:
            source_key = next(s["key"] for s in SOURCES if s["providers"] == h["source"])
            source_hits[source_key] += 1
            category_hits[h["category"]] = category_hits.get(h["category"], 0) + 1

        bonus = 8.0 if (base >= 35 and intel >= 40) else 0.0
        enriched = max(base, min(100.0, base + 0.45 * intel + bonus))
        enriched = round(enriched, 1)
        eband = _band(enriched)
        if eband in ("Critical", "High", "Medium"):
            enr_flagged.add(acct)
        if enriched >= ALERT_THRESHOLD:
            enr_alerts.add(acct)

        if acct in base_alerts and hits:
            corroborated_alerts += 1

        # keep records only where useful: has hits, or already flagged
        if hits or p.risk_band in ("Critical", "High", "Medium"):
            per_acct[acct] = {
                "score": intel, "score_base": round(base, 1), "score_enriched": enriched,
                "band_base": p.risk_band, "band_enriched": eband,
                "lfi": p.bic, "typologies": p.typologies, "hits": hits,
            }

    # newly caught: flagged only after enrichment
    newly = sorted(enr_flagged - base_flagged,
                   key=lambda a: (-per_acct[a]["score_enriched"], a))   # ties: by account ID
    newly_caught = [{
        "account": a, "lfi": per_acct[a]["lfi"],
        "score_base": per_acct[a]["score_base"], "score_enriched": per_acct[a]["score_enriched"],
        "band_enriched": per_acct[a]["band_enriched"],
        "sources": sorted({h["category_label"] for h in per_acct[a]["hits"]}),
        "top_signal": per_acct[a]["hits"][0]["signal"] if per_acct[a]["hits"] else "",
    } for a in newly]

    # per-source enrichment for the catalogue
    n_accts = max(len(profiles), 1)
    sources_out = [{
        "key": s["key"], "category": s["category"], "category_label": s["category_label"],
        "providers": s["providers"], "contributes": s["contributes"],
        "stage": s["stage"], "stage_name": STAGE_NAMES.get(s["stage"], ""),
        "typologies": s["typologies"], "severity": s["severity"],
        "run_hits": source_hits[s["key"]],
        "coverage_pct": round(source_hits[s["key"]] / n_accts * 100, 1),
    } for s in SOURCES]

    def _metrics(flagged, alerts):
        caught = len(truth & flagged) if truth else None
        caught_alerts = len(truth & alerts) if truth else None
        precision = round(caught / len(flagged), 3) if (truth and flagged) else None
        recall = round(caught / len(truth), 3) if truth else None
        alert_precision = round(caught_alerts / len(alerts), 3) if (truth and alerts) else None
        return {"flagged": len(flagged), "alerts": len(alerts), "caught": caught,
                "caught_alerts": caught_alerts, "precision": precision, "recall": recall,
                "alert_precision": alert_precision}

    # stages unlocked by whichever categories actually fired
    fired_cats = {c for c, n in category_hits.items() if n > 0}
    stage_via = {}
    for s in SOURCES:
        if s["category"] in fired_cats:
            stage_via.setdefault(s["stage"], set()).add(s["category_label"])
    stages_unlocked = [{
        "stage": st, "name": STAGE_NAMES.get(st, ""),
        "via": sorted(stage_via[st]),
        "strengthens_existing": st in (4, 6),
    } for st in sorted(stage_via)]

    return {
        "simulated": True,
        "sources": sources_out,
        "accounts": per_acct,
        "uplift": {
            "ground_truth_total": len(truth) if truth else None,
            "base": _metrics(base_flagged, base_alerts),
            "enriched": _metrics(enr_flagged, enr_alerts),
            "newly_caught": newly_caught,
            "corroborated_alerts": corroborated_alerts,
            "total_base_alerts": len(base_alerts),
        },
        "stages_unlocked": stages_unlocked,
    }
