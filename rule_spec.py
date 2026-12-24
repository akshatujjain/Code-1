"""
rule_spec.py — declarative fraud detectors defined in configuration, not code.

A rule is JSON. It references canonical attribute names (see canonical_schema.py), so a new
detector can be added for a client without touching the engine:

    {
      "id": "R-INV-ESCALATION",
      "name": "Investment scam \u2014 escalating payments to one new payee",
      "typology": "investment_scam", "stage": 4, "control_type": "detective",
      "points": 45, "enabled": true,
      "scope": "pair",                       account | pair | transaction
      "when":  {"all": [{"field": "payee_new", "op": "eq", "value": 1},
                        {"field": "value",     "op": "gte", "value": 1000}]},
      "aggregate": {"window_days": 21,
                    "having": [{"metric": "count",            "op": "gte", "value": 3},
                               {"metric": "escalation_ratio", "op": "gte", "value": 3.0}]}
    }

Design constraints that matter for a bank:
  * No eval, exec or lambda source from configuration. Every operator and metric is a named
    entry in a fixed registry, so a rule file cannot execute arbitrary code.
  * Rules are validated against the canonical schema before they run; a rule referencing an
    attribute the client did not supply is reported as inapplicable rather than crashing.
  * Every rule is measurable on labelled data \u2014 hits, precision, recall and lift \u2014 using the
    same discipline as the built-in detectors, so a new rule is never shipped unmeasured.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd

import canonical_schema as CS

# ----------------------------- operator registry -----------------------------
def _in(s, v):
    return s.isin(v if isinstance(v, (list, tuple, set)) else [v])


OPS = {
    "eq":       lambda s, v: s == v,
    "ne":       lambda s, v: s != v,
    "gt":       lambda s, v: pd.to_numeric(s, errors="coerce") > v,
    "gte":      lambda s, v: pd.to_numeric(s, errors="coerce") >= v,
    "lt":       lambda s, v: pd.to_numeric(s, errors="coerce") < v,
    "lte":      lambda s, v: pd.to_numeric(s, errors="coerce") <= v,
    "in":       _in,
    "not_in":   lambda s, v: ~_in(s, v),
    "contains": lambda s, v: s.astype(str).str.contains(str(v), case=False, na=False),
    "between":  lambda s, v: pd.to_numeric(s, errors="coerce").between(v[0], v[1]),
    "is_true":  lambda s, v: pd.to_numeric(s, errors="coerce").fillna(0) == 1,
    "is_false": lambda s, v: pd.to_numeric(s, errors="coerce").fillna(0) == 0,
}

# ----------------------------- metric registry -------------------------------
def _vals(g):
    return pd.to_numeric(g["value"], errors="coerce").dropna()


METRICS = {
    "count":            lambda g, a: len(g),
    "sum":              lambda g, a: float(_vals(g).sum()),
    "mean":             lambda g, a: float(_vals(g).mean()) if len(g) else 0.0,
    "median":           lambda g, a: float(_vals(g).median()) if len(g) else 0.0,
    "max":              lambda g, a: float(_vals(g).max()) if len(g) else 0.0,
    "min":              lambda g, a: float(_vals(g).min()) if len(g) else 0.0,
    "span_days":        lambda g, a: float((g["ts"].max() - g["ts"].min()).total_seconds() / 86400.0) if len(g) > 1 else 0.0,
    "escalation_ratio": lambda g, a: (float(_vals(g).iloc[-1] / _vals(g).iloc[0])
                                      if len(_vals(g)) > 1 and _vals(g).iloc[0] > 0 else 0.0),
    "distinct":         lambda g, a: int(g[a].nunique()) if a and a in g.columns else 0,
    "concentration":    lambda g, a: (float(g.groupby(a)["value"].sum().max() / max(_vals(g).sum(), 1e-9))
                                      if a and a in g.columns and len(g) else 0.0),
    "any_true":         lambda g, a: int(pd.to_numeric(g[a], errors="coerce").fillna(0).max() >= 1) if a and a in g.columns else 0,
    "ratio_to_median":  lambda g, a: (float(_vals(g).max() / _vals(g).median())
                                      if len(_vals(g)) and _vals(g).median() > 0 else 0.0),
}

SCOPES = {"account": ["sender_acct"], "pair": ["sender_acct", "recipient_acct"], "transaction": None}
REQUIRED_KEYS = ("id", "name", "typology", "points")


# ----------------------------- validation ------------------------------------
def _fields_used(rule):
    used = set()
    def walk(node):
        if not isinstance(node, dict):
            return
        for k in ("all", "any", "none"):
            for sub in node.get(k, []) or []:
                walk(sub)
        if "field" in node:
            used.add(node["field"])
    walk(rule.get("when") or {})
    for h in (rule.get("aggregate", {}) or {}).get("having", []) or []:
        if h.get("arg"):
            used.add(h["arg"])
    for f in (rule.get("requires") or []):
        used.add(f)
    scope = SCOPES.get(rule.get("scope", "account"))
    if scope:
        used.update(scope)
    used.update({"ts", "value"})
    return used


def validate(rules):
    """Structural validation against the canonical schema. Returns (ok_rules, problems)."""
    ok, problems = [], []
    seen = set()
    for r in rules:
        errs = []
        for k in REQUIRED_KEYS:
            if k not in r:
                errs.append(f"missing required key '{k}'")
        if r.get("id") in seen:
            errs.append("duplicate rule id")
        seen.add(r.get("id"))
        if r.get("scope", "account") not in SCOPES:
            errs.append(f"unknown scope '{r.get('scope')}'")
        def walk(node, path="when"):
            if not isinstance(node, dict):
                return
            for k in ("all", "any", "none"):
                for i, sub in enumerate(node.get(k, []) or []):
                    walk(sub, f"{path}.{k}[{i}]")
            if "field" in node:
                if node["field"] not in CS.CANONICAL and not node["field"].startswith("x_"):
                    errs.append(f"{path}: '{node['field']}' is not a canonical attribute")
                if node.get("op") not in OPS:
                    errs.append(f"{path}: unknown operator '{node.get('op')}'")
        walk(r.get("when") or {})
        for i, h in enumerate((r.get("aggregate", {}) or {}).get("having", []) or []):
            if h.get("metric") not in METRICS:
                errs.append(f"having[{i}]: unknown metric '{h.get('metric')}'")
            if h.get("op") not in OPS:
                errs.append(f"having[{i}]: unknown operator '{h.get('op')}'")
        (problems.append({"id": r.get("id", "?"), "errors": errs}) if errs else ok.append(r))
    return ok, problems


def applicability(rules, df):
    """Which rules can run on this feed, given the columns actually present."""
    cols = set(df.columns)
    out = []
    for r in rules:
        need = _fields_used(r)
        missing = sorted(n for n in need if n not in cols)
        out.append({"id": r["id"], "name": r["name"], "typology": r.get("typology"),
                    "enabled": r.get("enabled", True),
                    "status": "ready" if not missing else "inapplicable",
                    "requires": sorted(need), "missing": missing})
    return out


# ----------------------------- execution -------------------------------------
def _predicate(df, node):
    if not node:
        return pd.Series(True, index=df.index)
    if "all" in node:
        m = pd.Series(True, index=df.index)
        for sub in node["all"]:
            m &= _predicate(df, sub)
        return m
    if "any" in node:
        m = pd.Series(False, index=df.index)
        for sub in node["any"]:
            m |= _predicate(df, sub)
        return m
    if "none" in node:
        m = pd.Series(True, index=df.index)
        for sub in node["none"]:
            m &= ~_predicate(df, sub)
        return m
    f, op, v = node.get("field"), node.get("op"), node.get("value")
    if f not in df.columns or op not in OPS:
        return pd.Series(False, index=df.index)
    try:
        return OPS[op](df[f], v).fillna(False)
    except Exception:
        return pd.Series(False, index=df.index)


def run_rule(df, rule):
    """Execute one rule. Returns {accounts, transactions, groups}."""
    scope = rule.get("scope", "account")
    keys = SCOPES.get(scope)
    sel = df[_predicate(df, rule.get("when"))]
    if sel.empty:
        return {"accounts": [], "txns": 0, "groups": 0}
    if scope == "transaction" or not keys:
        return {"accounts": sorted(set(sel["sender_acct"].astype(str))), "txns": int(len(sel)), "groups": int(len(sel))}

    agg = rule.get("aggregate") or {}
    win = agg.get("window_days")
    having = agg.get("having") or []
    sel = sel.sort_values("ts")
    hits, ntx = set(), 0
    for _, g in sel.groupby([sel[k].astype(str) for k in keys], sort=False):
        gg = g
        if win:
            cutoff = gg["ts"].max() - pd.Timedelta(days=float(win))
            gg = gg[gg["ts"] >= cutoff]
        if gg.empty:
            continue
        ok = True
        for h in having:
            fn = METRICS.get(h.get("metric"))
            if fn is None:
                ok = False
                break
            try:
                val = fn(gg, h.get("arg"))
            except Exception:
                ok = False
                break
            cmp = OPS.get(h.get("op"))
            try:
                if not bool(cmp(pd.Series([val]), h.get("value")).iloc[0]):
                    ok = False
                    break
            except Exception:
                ok = False
                break
        if ok:
            hits.add(str(gg["sender_acct"].iloc[0]))
            ntx += len(gg)
    return {"accounts": sorted(hits), "txns": int(ntx), "groups": len(hits)}


def run_rules(df, rules, labels=None):
    """Execute every applicable rule; measure each against labels when provided."""
    df = df.copy()
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    ok, problems = validate(rules)
    app = {a["id"]: a for a in applicability(ok, df)}
    truth = set(str(x) for x in (labels or []))
    results, points = [], {}
    for r in ok:
        a = app[r["id"]]
        if not r.get("enabled", True) or a["status"] != "ready":
            results.append({**{k: r.get(k) for k in ("id", "name", "typology", "stage", "control_type", "points")},
                            "status": "skipped" if not r.get("enabled", True) else "inapplicable",
                            "missing": a["missing"], "accounts": 0, "txns": 0,
                            "precision": None, "recall": None, "lift": None})
            continue
        res = run_rule(df, r)
        hit = set(res["accounts"])
        prec = rec = lift = None
        if truth:
            tp = len(hit & truth)
            prec = round(tp / len(hit), 3) if hit else 0.0
            rec = round(tp / len(truth), 3) if truth else 0.0
            base = len(truth) / max(df["sender_acct"].astype(str).nunique(), 1)
            lift = round((prec / base), 2) if base > 0 and prec is not None else None
        for acc in hit:
            points[acc] = points.get(acc, 0) + int(r.get("points", 0))
        results.append({**{k: r.get(k) for k in ("id", "name", "typology", "stage", "control_type", "points")},
                        "status": "ready", "missing": [], "accounts": len(hit), "txns": res["txns"],
                        "precision": prec, "recall": rec, "lift": lift})
    results.sort(key=lambda x: (-(x["accounts"] or 0), x["id"]))
    return {
        "schema_version": CS.SCHEMA_VERSION,
        "rules": results, "problems": problems,
        "points_by_account": {k: min(v, 100) for k, v in points.items()},
        "summary": {"defined": len(rules), "valid": len(ok), "invalid": len(problems),
                    "ready": sum(1 for r in results if r["status"] == "ready"),
                    "inapplicable": sum(1 for r in results if r["status"] == "inapplicable"),
                    "disabled": sum(1 for r in results if r["status"] == "skipped"),
                    "accounts_flagged": len(points),
                    "measured": bool(truth)},
        "note": "Rules are declared in configuration against canonical attributes and validated before "
                "execution. No rule file can execute code: operators and metrics come from a fixed registry.",
    }


def load_rules(path="custom_rules.json"):
    try:
        with open(path) as fh:
            d = json.load(fh)
        return d.get("rules", d) if isinstance(d, dict) else d
    except Exception:
        return []


if __name__ == "__main__":
    import fraud_engine as fe
    rules = load_rules()
    df = fe.load_transactions("transactions.csv")
    gt = json.load(open("ground_truth.json"))
    truth = {str(x) for k, v in gt.items() if isinstance(v, list) and "benign" not in k for x in v}
    out = run_rules(df, rules, truth)
    s = out["summary"]
    print(f"rules defined {s['defined']} | valid {s['valid']} | ready {s['ready']} | "
          f"inapplicable {s['inapplicable']} | accounts flagged {s['accounts_flagged']}")
    if out["problems"]:
        print("problems:", out["problems"])
    print(f"\n{'id':<22}{'accounts':>9}{'txns':>7}{'prec':>7}{'recall':>8}{'lift':>7}  status")
    for r in out["rules"]:
        print(f"{r['id']:<22}{r['accounts']:>9}{r['txns']:>7}"
              f"{(r['precision'] if r['precision'] is not None else '-'):>7}"
              f"{(r['recall'] if r['recall'] is not None else '-'):>8}"
              f"{(r['lift'] if r['lift'] is not None else '-'):>7}  {r['status']}"
              + (f"  missing {r['missing']}" if r["missing"] else ""))
