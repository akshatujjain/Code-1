"""
entity_resolution.py — fuzzy entity resolution + a persistent entity graph.

Transaction monitoring sees accounts; one actor controls many, and the identifiers rarely
match exactly (a mis-keyed digit, an abbreviated name, a new email alias). This module:

  * blocks accounts into cheap candidate buckets (shared device / contact / phone-suffix /
    email-prefix / surname) to avoid an all-pairs comparison;
  * scores each candidate pair with fuzzy similarity — Jaro-Winkler on names and email
    local-parts, token-set overlap on names and addresses, positional digit similarity on
    phones, exact match on device and contact — and links a pair only on a strong signal
    (shared device/contact) or a strong name match corroborated by phone / email / address,
    which is what keeps two different "J Smith"s apart;
  * collapses linked accounts into entities via union-find, keeping the match evidence;
  * exposes a persistent entity graph (EntityStore) that carries stable entity IDs across
    batches so resolution is incremental, not recomputed from scratch each run; and
  * turns the entity view into a false-positive lever: a busy account that pays many
    *distinct real-world entities* is legitimate, whereas one whose many counterparties
    collapse to a few entities is a genuine ring — so fan-out alerts can be cleared or kept.

Identity attributes are simulated in the demo feed; in production they come from KYC /
customer-master data and the same blocking-then-scoring pipeline applies.
"""
from __future__ import annotations
import hashlib
import re
import json
import pandas as pd

_BAND_RANK = {"Critical": 3, "High": 2, "Medium": 1, "Low": 0, "": -1}
ID_COLS = ("cust_name", "cust_phone", "cust_email", "cust_address")


# ---------- fuzzy string similarity (pure-python, no external deps) ----------
def _jaro(s1, s2):
    if s1 == s2:
        return 1.0
    l1, l2 = len(s1), len(s2)
    if l1 == 0 or l2 == 0:
        return 0.0
    md = max(l1, l2) // 2 - 1
    s1m, s2m, matches = [False] * l1, [False] * l2, 0
    for i in range(l1):
        for j in range(max(0, i - md), min(i + md + 1, l2)):
            if not s2m[j] and s1[i] == s2[j]:
                s1m[i] = s2m[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    t, k = 0, 0
    for i in range(l1):
        if s1m[i]:
            while not s2m[k]:
                k += 1
            if s1[i] != s2[k]:
                t += 1
            k += 1
    t /= 2
    return (matches / l1 + matches / l2 + (matches - t) / matches) / 3


def _jw(s1, s2, p=0.1):
    j = _jaro(s1, s2)
    pref = 0
    for a, b in zip(s1, s2):
        if a == b and pref < 4:
            pref += 1
        else:
            break
    return j + pref * p * (1 - j)


def _tokset(a, b):
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _phone_sim(a, b):
    a, b = re.sub(r"\D", "", a), re.sub(r"\D", "", b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    m = min(len(a), len(b))
    same = sum(1 for i in range(m) if a[-m:][i] == b[-m:][i])
    return same / max(len(a), len(b))


def _norm(x):
    return re.sub(r"[^a-z0-9 ]", "", str(x).lower()).strip()


class _UF:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def _match(A, B):
    """Return (linked, evidence, scores) for two identity dicts."""
    ev = []
    if A["device"] and A["device"] == B["device"]:
        ev.append(("device", 1.0))
    if A["contact"] and A["contact"] == B["contact"]:
        ev.append(("contact", 1.0))
    ns = max(_jw(A["name"], B["name"]), _tokset(A["name"], B["name"])) if A["name"] and B["name"] else 0.0
    ps = _phone_sim(A["phone"], B["phone"])
    es = _jw(A["email"].split("@")[0], B["email"].split("@")[0]) if A["email"] and B["email"] else 0.0
    ads = _tokset(A["address"], B["address"])
    if ns >= 0.85:
        ev.append(("name", round(ns, 2)))
    if ps >= 0.80:
        ev.append(("phone", round(ps, 2)))
    if es >= 0.85:
        ev.append(("email", round(es, 2)))
    if ads >= 0.80:
        ev.append(("address", round(ads, 2)))
    strong = any(e[0] in ("device", "contact") for e in ev)
    exact_phone = ps >= 0.999 and re.sub(r"\D", "", A["phone"]) != ""
    # a fuzzy link needs two strong corroborating signals (or an exact identifier), which is
    # what keeps two different people who merely share a name apart
    fuzzy_signals = sum([ns >= 0.90, ps >= 0.90, es >= 0.93, ads >= 0.90])
    corroborated = (fuzzy_signals >= 2) or (exact_phone and (ns >= 0.85 or es >= 0.90))
    return (strong or corroborated), ev, {"name": ns, "phone": ps, "email": es, "address": ads}


def _identities(df):
    """Build per-account identity dicts from sender rows (device/contact + KYC attributes)."""
    df = df.copy()
    for c in ("sender_device", "sender_contact") + ID_COLS:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)
    idn = {}
    for r in df.itertuples(index=False):
        a = str(r.sender_acct)
        if a in idn:
            continue
        idn[a] = {"device": r.sender_device, "contact": r.sender_contact,
                  "name": _norm(getattr(r, "cust_name", "")), "phone": str(getattr(r, "cust_phone", "")),
                  "email": _norm(getattr(r, "cust_email", "")).replace(" ", ""),
                  "address": _norm(getattr(r, "cust_address", ""))}
        # keep raw email (with @) for local-part split
        idn[a]["email"] = str(getattr(r, "cust_email", "")).lower()
    return idn


def _blocks(idn):
    """Inverted index -> candidate pairs, so we never do all-pairs."""
    blocks = {}
    for a, d in idn.items():
        keys = []
        if d["device"]:
            keys.append(("d", d["device"]))
        if d["contact"]:
            keys.append(("c", d["contact"]))
        ph = re.sub(r"\D", "", d["phone"])
        if len(ph) >= 4:
            keys.append(("p", ph[-4:]))
        loc = d["email"].split("@")[0]
        if len(loc) >= 4:
            keys.append(("e", loc[:4]))
        toks = d["name"].split()
        if toks:
            keys.append(("n", toks[-1]))
        for k in keys:
            blocks.setdefault(k, set()).add(a)
    pairs = set()
    for accts in blocks.values():
        accts = sorted(accts)
        if len(accts) > 250:
            continue
        for i in range(len(accts)):
            for j in range(i + 1, len(accts)):
                pairs.add((accts[i], accts[j]))
    return pairs


def resolve(df, risk_map=None, max_entities=24):
    df = df.copy()
    df["sender_acct"] = df["sender_acct"].astype(str)
    df["recipient_acct"] = df["recipient_acct"].astype(str)
    idn = _identities(df)
    accounts = sorted(set(df["sender_acct"]) | set(df["recipient_acct"]))
    uf = _UF(accounts)
    pair_ev = {}          # frozenset(pair) -> evidence
    fuzzy_links = 0
    for a, b in _blocks(idn):
        linked, ev, _ = _match(idn[a], idn[b])
        if linked:
            uf.union(a, b)
            pair_ev[frozenset((a, b))] = ev
            if not any(e[0] in ("device", "contact") for e in ev):
                fuzzy_links += 1

    direct = set()
    for s, d in zip(df["sender_acct"], df["recipient_acct"]):
        if s != d:
            direct.add(frozenset((s, d)))

    comps = {}
    for a in accounts:
        comps.setdefault(uf.find(a), []).append(a)

    def _risk(a):
        return (risk_map or {}).get(a, {})

    entities, total_hidden, n_multi, accts_in_multi, largest = [], 0, 0, 0, 0
    for members in comps.values():
        if len(members) < 2:
            continue
        n_multi += 1
        accts_in_multi += len(members)
        largest = max(largest, len(members))
        # aggregate match evidence across the entity's linked pairs
        agg = {}
        fuzzy_here = False
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                ev = pair_ev.get(frozenset((members[i], members[j])))
                if not ev:
                    continue
                for typ, sc in ev:
                    agg[typ] = max(agg.get(typ, 0.0), sc)
                    if typ not in ("device", "contact"):
                        fuzzy_here = True
        hl = sum(1 for i in range(len(members)) for j in range(i + 1, len(members))
                 if frozenset((members[i], members[j])) not in direct)
        total_hidden += hl
        bands = [_risk(m).get("band", "") for m in members]
        scores = [_risk(m).get("score", 0) for m in members]
        max_band = max(bands, key=lambda b: _BAND_RANK.get(b, -1)) if bands else ""
        entities.append({
            "id": "ENT-" + str(int(hashlib.md5(min(members).encode()).hexdigest(), 16) % 100000).zfill(5),
            "accounts": sorted(members), "size": len(members),
            "evidence": [{"attr": k, "sim": round(v, 2)} for k, v in sorted(agg.items(), key=lambda t: (-t[1], t[0]))],
            "match_type": "fuzzy" if fuzzy_here else "exact",
            "max_band": max_band, "max_score": round(float(max(scores)) if scores else 0.0, 1),
            "n_flagged": sum(1 for b in bands if b in ("Critical", "High", "Medium")),
            "hidden_link_pairs": hl,
        })
    entities.sort(key=lambda e: (-_BAND_RANK.get(e["max_band"], -1), -e["max_score"], -e["size"], min(e["accounts"])))

    # entity-adjusted false-positive lever on high-fan-out accounts
    out_recips = {}
    for s, d in zip(df["sender_acct"], df["recipient_acct"]):
        if s != d:
            out_recips.setdefault(s, set()).add(d)
    ent_of = {a: uf.find(a) for a in accounts}
    busy, cleared, genuine = 0, 0, 0
    for a, recips in out_recips.items():
        if len(recips) >= 8:
            busy += 1
            ents = {ent_of[r] for r in recips}
            div = len(ents) / len(recips)
            if div >= 0.8:
                cleared += 1
            else:
                genuine += 1

    summary = {
        "n_accounts": len(accounts), "n_entities": len(comps), "n_multi": n_multi,
        "accounts_in_multi": accts_in_multi, "largest": largest,
        "total_hidden_links": total_hidden, "fuzzy_links": fuzzy_links,
        "fp_reduction": {"busy": busy, "cleared": cleared, "genuine": genuine},
    }
    return {"entities": entities[:max_entities], "summary": summary,
            "note": "Accounts are blocked, fuzzily matched across device / contact / name / phone / email / "
                    "address, then collapsed into entities. Hidden links are member pairs that never transact "
                    "directly. Fan-out on legitimate busy accounts is cleared when counterparties are distinct entities."}


# ---------- persistent entity graph ----------
class EntityStore:
    """A persistent entity graph: canonical entities with stable IDs across batches."""

    def __init__(self):
        self.entities = []   # {id, identity, members}
        self._seq = 0

    @classmethod
    def load(cls, path):
        s = cls()
        try:
            d = json.load(open(path))
            s.entities = d.get("entities", [])
            s._seq = d.get("seq", len(s.entities))
        except Exception:
            pass
        return s

    def save(self, path):
        json.dump({"entities": self.entities, "seq": self._seq}, open(path, "w"))

    def _new_id(self):
        self._seq += 1
        return "PENT-" + str(self._seq).zfill(6)

    def merge(self, idn, account_to_local):
        """Fold a batch's local entities (account->local root) into the persistent graph."""
        local = {}
        for a, root in account_to_local.items():
            local.setdefault(root, []).append(a)
        persisted, new, grown = 0, 0, 0
        for members in local.values():
            rep = idn[min(members)] if members and min(members) in idn else None
            match = None
            if rep:
                for e in self.entities:
                    linked, _, _ = _match(rep, e["identity"])
                    if linked:
                        match = e
                        break
            if match:
                before = len(match["members"])
                match["members"] = sorted(set(match["members"]) | set(members))
                persisted += 1
                if len(match["members"]) > before:
                    grown += 1
            elif rep:
                self.entities.append({"id": self._new_id(), "identity": rep, "members": sorted(members)})
                new += 1
        return {"persisted": persisted, "new": new, "grown": grown, "total": len(self.entities)}


def persistence_demo(df, store_path="entity_store.json"):
    """Split the feed into two time-ordered batches to show the graph persist and grow."""
    import os
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values("ts")
    half = len(df) // 2
    b1, b2 = df.iloc[:half], df.iloc[half:]
    try:
        os.remove(store_path)
    except Exception:
        pass
    store = EntityStore()
    out = []
    for name, b in (("batch 1", b1), ("batch 2", b2)):
        idn = _identities(b)
        accts = sorted(set(b["sender_acct"].astype(str)) | set(b["recipient_acct"].astype(str)))
        uf = _UF(accts)
        for a, x in _blocks(idn):
            linked, _, _ = _match(idn[a], idn[x])
            if linked:
                uf.union(a, x)
        a2l = {a: uf.find(a) for a in idn}     # only accounts with identity carry into the store
        res = store.merge(idn, a2l)
        out.append({"batch": name, **res})
    store.save(store_path)
    return {"batches": out, "store_path": store_path, "total_entities": len(store.entities),
            "note": "Batch 2 is matched into the graph built from batch 1: entities persist with stable IDs, "
                    "grow as new accounts attach, and only genuinely new actors create new entities."}


if __name__ == "__main__":
    import fraud_engine as fe
    df, G, profiles, report = fe.run_pipeline("transactions.csv")
    rm = {a: {"score": p.risk_score, "band": p.risk_band} for a, p in profiles.items()}
    r = resolve(df, rm)
    s = r["summary"]
    print(f"accounts {s['n_accounts']} | entities {s['n_entities']} | multi-account {s['n_multi']} | "
          f"largest {s['largest']} | fuzzy links {s['fuzzy_links']} | hidden links {s['total_hidden_links']}")
    fp = s["fp_reduction"]
    print(f"fan-out FP lever: {fp['busy']} busy accounts -> {fp['cleared']} cleared (distinct entities), {fp['genuine']} genuine rings")
    print("\ntop entities (with fuzzy match evidence):")
    for e in r["entities"][:5]:
        ev = ", ".join(f"{x['attr']}~{x['sim']}" for x in e["evidence"])
        print(f"  {e['id']} [{e['match_type']}] size={e['size']} band={e['max_band']:8s} hidden={e['hidden_link_pairs']}  ({ev})")
    print()
    pd_ = persistence_demo(df)
    for b in pd_["batches"]:
        print(f"  {b['batch']}: persisted {b['persisted']} | new {b['new']} | grown {b['grown']} | store total {b['total']}")
