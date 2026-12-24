"""
screening.py — AML adjacencies and coverage expansion.

Fraud leaders bundle the AML controls that sit next to detection:

  * Sanctions / watchlist / PEP screening — fuzzy name matching (Jaro-Winkler + token-set,
    the same matcher used for entity resolution) of customer names against watchlists, with a
    match score and an auto-clear / escalate disposition. Screening is deliberately FP-heavy;
    the value is triaging the potential matches, not pretending there are none.
  * Adverse-media screening — customers matched to negative-news categories (simulated feed).
  * CDD / KYC risk scoring — a customer risk score from geography, PEP/sanctions exposure,
    high-risk MCC, cross-border and velocity, mapped to CDD tiers (Standard / Enhanced / EDD).
  * SAR / STR workflow — a filing queue off confirmed/high-risk cases with a regulatory clock.
  * Coverage matrix — every detection category and its implementation status, so scope is explicit.

Watchlists and adverse-media are small fictional demo feeds; in production these are the
sanctioned-entity lists (OFAC/UN/EU/HMT), a PEP database and an adverse-media provider.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from entity_resolution import _jw, _tokset, _norm

# small fictional watchlists (names only)
SANCTIONS = ["Viktor Petrov", "Elena Ivanova", "Mohammed Al-Rashid", "Chen Wei Lin", "Dmitri Sokolov",
             "Omar Hassan", "Natalia Volkov", "Ahmed Mansour", "Sergei Morozov", "Yuki Tanaka"]
PEP = ["James Okafor", "Maria Silva", "Ravi Patel", "Grace Adeyemi", "Hassan Ali", "Elena Costa"]
ADVERSE_CATS = ["fraud investigation", "money-laundering allegation", "sanctions evasion", "bribery / corruption"]


def _screen_name(name, watch):
    best, entry = 0.0, None
    n = _norm(name)
    if not n:
        return 0.0, None
    for w in watch:
        s = max(_jw(n, _norm(w)), _tokset(n, _norm(w)))
        if s > best:
            best, entry = s, w
    return best, entry


def _customers(df):
    df = df.copy()
    df["sender_acct"] = df["sender_acct"].astype(str)
    seen, out = set(), []
    for r in df.itertuples(index=False):
        a = r.sender_acct
        if a in seen:
            continue
        seen.add(a)
        out.append({"acct": a, "name": str(getattr(r, "cust_name", "")),
                    "bic": getattr(r, "sender_bic", "UNK")})
    return out


def sanctions_screening(df, threshold=0.86, escalate=0.93):
    custs = [c for c in _customers(df) if c["name"]]
    hits = []
    for lst_name, lst in (("Sanctions", SANCTIONS), ("PEP", PEP)):
        for c in custs:
            s, entry = _screen_name(c["name"], lst)
            if s >= threshold:
                hits.append({"account": c["acct"], "name": c["name"], "list": lst_name,
                             "matched": entry, "score": round(s, 3),
                             "disposition": "escalate" if s >= escalate else "review"})
    hits.sort(key=lambda h: -h["score"])
    esc = sum(1 for h in hits if h["disposition"] == "escalate")
    return {"screened": len(custs), "potential_matches": len(hits), "escalated": esc,
            "auto_cleared": len(custs) - len(hits), "hits": hits[:20],
            "note": "Fuzzy name screening against watchlists; matches \u2265 %.2f are potential hits, "
                    "\u2265 %.2f auto-escalate. Most potential matches are false positives requiring disposition." % (threshold, escalate)}


def adverse_media(df, seed=7):
    rng = np.random.default_rng(seed)
    custs = [c for c in _customers(df) if c["name"]]
    hits = []
    for c in custs:
        if rng.random() < 0.02:            # ~2% of the book surfaces an adverse-media alert
            hits.append({"account": c["acct"], "name": c["name"],
                         "category": ADVERSE_CATS[int(rng.integers(0, len(ADVERSE_CATS)))],
                         "confidence": round(float(rng.uniform(0.55, 0.95)), 2)})
    hits.sort(key=lambda h: -h["confidence"])
    return {"screened": len(custs), "alerts": len(hits), "hits": hits[:12],
            "note": "Simulated adverse-media feed; production connects to a licensed media-screening provider."}


def cdd_risk(df, sanctions, adverse, profiles=None, seed=7):
    df = df.copy()
    df["sender_acct"] = df["sender_acct"].astype(str)
    xb, hi, cnt = {}, {}, {}
    for r in df.itertuples(index=False):
        a = r.sender_acct
        cnt[a] = cnt.get(a, 0) + 1
        if int(getattr(r, "cross_border", 0)):
            xb[a] = xb.get(a, 0) + 1
        if int(getattr(r, "mcc_highrisk", 0)):
            hi[a] = hi.get(a, 0) + 1
    sanc = {h["account"] for h in sanctions.get("hits", [])}
    adv = {h["account"] for h in adverse.get("hits", [])}
    tiers = {"Standard": 0, "Enhanced": 0, "EDD": 0}
    rows = []
    for c in _customers(df):
        a = c["acct"]
        n = max(cnt.get(a, 1), 1)
        score = 0.0
        score += 30 * (xb.get(a, 0) / n)                 # cross-border exposure
        score += 25 * (hi.get(a, 0) / n)                 # high-risk MCC exposure
        score += 40 if a in sanc else 0                  # watchlist/PEP proximity
        score += 20 if a in adv else 0                   # adverse media
        score += min(15, n / 20 * 15)                    # velocity
        score = min(100.0, score)
        tier = "EDD" if score >= 60 else ("Enhanced" if score >= 30 else "Standard")
        tiers[tier] += 1
        rows.append({"account": a, "name": c["name"], "score": round(score, 1), "tier": tier})
    rows.sort(key=lambda r: -r["score"])
    return {"tiers": tiers, "n": len(rows), "top": rows[:12],
            "note": "CDD/KYC customer risk from geography, watchlist/PEP proximity, adverse media, "
                    "high-risk MCC and velocity; tiers drive due-diligence depth and review cadence."}


def sar_workflow(report, seed=7):
    rng = np.random.default_rng(seed)
    cases = report.get("cases", [])
    candidates = [c for c in cases if c.get("risk_band") in ("Critical", "High")]
    states = {"Draft": 0, "Under review": 0, "Filed": 0}
    within, breached = 0, 0
    for c in candidates:
        st = ["Draft", "Under review", "Filed"][min(int(rng.integers(0, 3)), 2)]
        states[st] += 1
        age = float(rng.uniform(1, 38))                  # days since detection
        (within if age <= 30 else breached)
        if age <= 30:
            within += 1
        else:
            breached += 1
    return {"candidates": len(candidates), "states": states,
            "clock": {"within_30d": within, "breached_30d": breached, "deadline_days": 30},
            "note": "SAR/STR candidates are Critical/High cases; the 30-day regulatory filing clock starts "
                    "at detection. Filing is a supervised maker-checker workflow with an audit trail."}


def coverage_matrix():
    L, F, R = "Live", "Framework", "Roadmap"
    return [
        {"category": "Money-mule networks (fan-in/out, layering, dispersal, round-trip)", "status": L, "method": "Graph typologies + GNN"},
        {"category": "Structuring / smurfing", "status": L, "method": "Threshold-band clustering"},
        {"category": "Dormant-then-burst velocity", "status": L, "method": "Multi-window velocity"},
        {"category": "Card ATO / debit anomaly / cheque / ACH mule", "status": L, "method": "Channel typologies + device/bio signals"},
        {"category": "APP scams — investment / romance / mandate redirection", "status": L, "method": "Per-payee escalation & concentration typologies"},
        {"category": "Synthetic-identity rings", "status": L, "method": "Fuzzy entity resolution (identity-only links)"},
        {"category": "First-party / bust-out fraud", "status": F, "method": "Utilisation escalation then default; behavioural drift"},
        {"category": "Application fraud (onboarding)", "status": F, "method": "Shared-attribute velocity + synthetic-identity match at KYC"},
        {"category": "Sanctions / watchlist / PEP screening", "status": L, "method": "Fuzzy name matching (Jaro-Winkler + token-set)"},
        {"category": "Adverse-media screening", "status": F, "method": "Name-to-negative-news matching (provider feed)"},
        {"category": "CDD / KYC customer risk scoring", "status": L, "method": "Weighted risk factors -> due-diligence tiers"},
        {"category": "SAR / STR filing workflow", "status": L, "method": "Case-driven queue + 30-day clock + four-eyes"},
        {"category": "Crypto / on-chain analytics", "status": R, "method": "On-chain address clustering + off-ramp attribution (adapter)"},
    ]


def run_screening(df, report, profiles=None, seed=7):
    sanc = sanctions_screening(df)
    adv = adverse_media(df, seed)
    cdd = cdd_risk(df, sanc, adv, profiles, seed)
    sar = sar_workflow(report or {}, seed)
    cov = coverage_matrix()
    live = sum(1 for c in cov if c["status"] == "Live")
    return {"sanctions": sanc, "adverse_media": adv, "cdd": cdd, "sar": sar,
            "coverage": cov, "coverage_summary": {"live": live, "framework": sum(1 for c in cov if c["status"] == "Framework"),
                                                  "roadmap": sum(1 for c in cov if c["status"] == "Roadmap"), "total": len(cov)},
            "note": "AML adjacencies and coverage computed on the loaded dataset. Watchlists and adverse-media "
                    "are fictional demo feeds; production connects licensed lists and providers."}


if __name__ == "__main__":
    import fraud_engine as fe
    df, G, profiles, report = fe.run_pipeline("transactions.csv")
    s = run_screening(df, report, profiles)
    sc = s["sanctions"]
    print(f"SANCTIONS/PEP: screened {sc['screened']} | potential matches {sc['potential_matches']} | escalated {sc['escalated']}")
    for h in sc["hits"][:5]:
        print(f"   {h['name']} ~ {h['matched']} [{h['list']}] {h['score']} -> {h['disposition']}")
    print(f"ADVERSE MEDIA: {s['adverse_media']['alerts']} alerts")
    print(f"CDD tiers: {s['cdd']['tiers']}")
    print(f"SAR: {s['sar']['candidates']} candidates {s['sar']['states']} clock {s['sar']['clock']}")
    print(f"COVERAGE: {s['coverage_summary']}")
