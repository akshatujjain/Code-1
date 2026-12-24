"""
schema_mapper.py — maps any client feed onto the canonical model, by configuration.

The point of this module is that onboarding a new client should be a mapping exercise,
not a code change. It:

  * auto-maps client columns to canonical names using the alias dictionary and fuzzy
    header matching, so most feeds map with no configuration at all;
  * applies an optional client profile (JSON) that overrides or extends the automatic map;
  * coerces types and normalises enum values (channel, direction, decision) so downstream
    code never has to care how the client spelled "CARD";
  * derives what it can from what is present (for example direction, cross-border, or a
    new-payee flag) rather than failing;
  * retains every unmapped client column with an ``x_`` prefix so bespoke attributes stay
    available to the feature store and rule lab without an engine change; and
  * returns a coverage report saying which capabilities will work on this feed and which
    will not, before anything is run.
"""
from __future__ import annotations
import json
import re
import difflib
import pandas as pd

import canonical_schema as CS

_norm_re = re.compile(r"[^a-z0-9]+")


def _norm(s):
    return _norm_re.sub(" ", str(s).strip().lower()).strip()


_ALIAS = {}
for name, a in CS.CANONICAL.items():
    _ALIAS[_norm(name)] = name
    for al in a["aliases"]:
        _ALIAS.setdefault(_norm(al), name)


def suggest_mapping(columns, cutoff=0.86):
    """Propose canonical names for a list of client column headers."""
    mapping, unmapped, fuzzy = {}, [], {}
    keys = list(_ALIAS.keys())
    for col in columns:
        n = _norm(col)
        if n in _ALIAS:
            mapping[col] = _ALIAS[n]
            continue
        hit = difflib.get_close_matches(n, keys, n=1, cutoff=cutoff)
        if hit:
            mapping[col] = _ALIAS[hit[0]]
            fuzzy[col] = (_ALIAS[hit[0]], round(difflib.SequenceMatcher(None, n, hit[0]).ratio(), 3))
        else:
            unmapped.append(col)
    return {"mapping": mapping, "fuzzy": fuzzy, "unmapped": unmapped}


def _coerce(sr, dtype, default):
    try:
        if dtype == "ts":
            return pd.to_datetime(sr, errors="coerce", format="mixed")
        if dtype in ("num",):
            return pd.to_numeric(sr, errors="coerce")
        if dtype == "int":
            return pd.to_numeric(sr, errors="coerce").fillna(default if default is not None else 0).astype(int)
        if dtype == "bool":
            m = {"y": 1, "yes": 1, "true": 1, "t": 1, "1": 1, "n": 0, "no": 0, "false": 0, "f": 0, "0": 0}
            return sr.map(lambda v: m.get(str(v).strip().lower(), 1 if v in (1, True) else 0)).astype(int)
        return sr.fillna("").astype(str)
    except Exception:
        return sr


def _norm_enum(sr, name):
    vals = CS.ENUMS.get(name) or []
    if not vals:
        return sr
    lut = {_norm(v): v for v in vals}
    extra = {"a2a": "TRANSFER", "faster payment": "TRANSFER", "fps": "TRANSFER", "sepa": "TRANSFER",
             "upi": "TRANSFER", "imps": "TRANSFER", "neft": "TRANSFER", "rtgs": "WIRE",
             "debit card": "CARD", "credit card": "CARD", "pos": "CARD", "ecom": "CARD",
             "cheque": "CHEQUE", "check": "CHEQUE", "dr": "outbound", "cr": "inbound",
             "debit": "outbound", "credit": "inbound", "payment": "outbound", "receipt": "inbound",
             "approve": "APPROVE", "approved": "APPROVE", "decline": "DECLINE", "declined": "DECLINE",
             "block": "DECLINE", "review": "HOLD", "hold": "HOLD", "challenge": "STEP_UP", "step up": "STEP_UP"}
    def f(v):
        n = _norm(v)
        return lut.get(n) or extra.get(n) or (v if v else "")
    return sr.map(f)


def load_profile(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return {}


def map_frame(df, profile=None, keep_unmapped=True):
    """Map a client dataframe onto the canonical model. Returns (canonical_df, report)."""
    profile = profile or {}
    overrides = {k: v for k, v in (profile.get("mapping") or {}).items()}
    sug = suggest_mapping(list(df.columns))
    mapping = dict(sug["mapping"])
    mapping.update(overrides)                       # explicit profile wins

    out = pd.DataFrame(index=df.index)
    used, collisions = {}, []
    for col, canon in mapping.items():
        if canon not in CS.CANONICAL or col not in df.columns:
            continue
        if canon in used:
            collisions.append({"canonical": canon, "kept": used[canon], "ignored": col})
            continue
        spec = CS.CANONICAL[canon]
        s = _coerce(df[col], spec["dtype"], spec["default"])
        if spec["dtype"] == "enum":
            s = _norm_enum(s, canon)
        out[canon] = s
        used[canon] = col

    # defaults for anything absent
    defaulted = []
    for name, spec in CS.CANONICAL.items():
        if name in out.columns or spec["req"] == "mandatory":
            continue
        if spec["default"] is not None:
            out[name] = spec["default"]
            defaulted.append(name)

    # derive what we can rather than failing
    derived = []
    if "direction" in out.columns and out["direction"].eq("").all():
        out["direction"] = "outbound"; derived.append("direction")
    if "amount_base" not in used and "value" in out.columns:
        out["amount_base"] = out["value"]; derived.append("amount_base")
    if "payee_new" not in used and {"sender_acct", "recipient_acct", "ts"} <= set(out.columns):
        o = out.sort_values("ts")
        first = ~o.duplicated(subset=["sender_acct", "recipient_acct"], keep="first")
        out["payee_new"] = first.reindex(out.index).fillna(False).astype(int)
        derived.append("payee_new")
    if "cross_border" not in used and {"country_from", "country_to"} <= set(used):
        out["cross_border"] = (out["country_from"].str.upper() != out["country_to"].str.upper()).astype(int)
        derived.append("cross_border")
    if "cust_id" not in used and "sender_acct" in out.columns:
        out["cust_id"] = out["sender_acct"]; derived.append("cust_id")

    # keep bespoke client columns so they remain usable without an engine change
    extras = []
    if keep_unmapped:
        for col in sug["unmapped"]:
            key = "x_" + _norm(col).replace(" ", "_")
            out[key] = df[col]
            extras.append({"client_column": col, "retained_as": key})

    missing_mandatory = [n for n, s in CS.CANONICAL.items()
                         if s["req"] == "mandatory" and n not in out.columns]
    missing_core = [n for n, s in CS.CANONICAL.items()
                    if s["req"] == "core" and n not in used]

    caps = {}
    for cap, needs in CS.CAPABILITIES.items():
        have = [n for n in needs if n in used or n in derived]
        caps[cap] = {"needs": needs, "have": have,
                     "status": "available" if len(have) == len(needs)
                     else ("partial" if have else "unavailable"),
                     "missing": [n for n in needs if n not in have]}

    report = {
        "schema_version": CS.SCHEMA_VERSION,
        "client_columns": len(df.columns),
        "mapped": len(used), "auto_mapped": len(sug["mapping"]), "profile_overrides": len(overrides),
        "fuzzy_matches": sug["fuzzy"], "collisions": collisions,
        "defaulted": defaulted, "derived": derived, "retained_custom": extras,
        "missing_mandatory": missing_mandatory, "missing_core": missing_core,
        "mapping_used": used,
        "capabilities": caps,
        "ready": not missing_mandatory,
    }
    return out, report


def to_engine_frame(canon_df):
    """Render the canonical frame in the column names fraud_engine.load_transactions expects."""
    ren = {"txn_id": "Transaction ID", "ts": "Timestamp of transaction (payment release)",
           "value": "Value of transaction", "sender_acct": "Sender account number",
           "recipient_acct": "Recipient account number", "sender_bic": "Sender BIC",
           "recipient_bic": "Recipient BIC"}
    cols = {}
    for c, t in ren.items():
        if c in canon_df.columns:
            cols[c] = t
    out = canon_df.rename(columns=cols)
    keep = list(ren.values()) + [c for c in canon_df.columns
                                 if c in CS.ENGINE_NATIVE and c not in ren] + \
           [c for c in canon_df.columns if c.startswith("x_")]
    return out[[c for c in dict.fromkeys(keep) if c in out.columns]]


def write_profile_template(df, path="client_profile.json"):
    """Emit a starter mapping profile a client team can edit \u2014 no code change needed."""
    sug = suggest_mapping(list(df.columns))
    prof = {"client": "REPLACE_ME", "schema_version": CS.SCHEMA_VERSION,
            "mapping": sug["mapping"],
            "unmapped_review": {c: "" for c in sug["unmapped"]},
            "notes": "Set a canonical name against any unmapped column, or leave blank to retain it as a custom x_ attribute."}
    with open(path, "w") as fh:
        json.dump(prof, fh, indent=1)
    return path


if __name__ == "__main__":
    df = pd.read_csv("transactions.csv")
    canon, rep = map_frame(df)
    print(f"client columns {rep['client_columns']} -> mapped {rep['mapped']} "
          f"(auto {rep['auto_mapped']}) | derived {len(rep['derived'])} | custom kept {len(rep['retained_custom'])}")
    print("ready to run:", rep["ready"], "| missing mandatory:", rep["missing_mandatory"])
    print("\ncapabilities:")
    for k, v in rep["capabilities"].items():
        print(f"  {v['status']:<12} {k}" + (f"   missing: {v['missing']}" if v["missing"] else ""))
