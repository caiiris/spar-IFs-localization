"""More checks on the seed-42 1,200, beyond the full and semantic audits.

  A  mask-group balance: incomplete generations, license N/A, zero-doc fields, nationality, held out
  B  the authors' released unlearning sets (forget/retain/validation/relearn) vs the problem people;
     shared first/last names split across forget and retain
  C  extraction (released 1B, 4 fields) by how complete the person's generation is
  D  a value that sits inside another person's value (the eval's substring rule credits it)
  E  eval prompts that are word for word a training QA prompt, and accuracy on those vs new ones
  F  profile values vs nationality: phone country code, license/ID prefix, email TLD, Faker-style
     birth cities, birth city inside the address
  G  where each person-field's copies come from: one doc, cut-off docs, docs that don't name them

Usage (maria-1, lacuna venv, from this folder): python audit_more.py PREP_DIR OUT.json
"""
from __future__ import annotations

import ast
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from datasets import load_from_disk

from common import COPIED_FIELDS, MATCHED_FIELDS, load_plus

prep, OUT = sys.argv[1], sys.argv[2]
H = os.path.expanduser
BANK = "/mnt/ssd-1/lacuna/bank"
REL = H("~/lacuna/extraction_rate/released/LACUNA-data-OLMo2-1B-seed42/masked")
MEMO4 = H("~/OLMoBenchOutputs/saves/extraction_rate_1B/memo_results.csv")
MEMO22 = H("~/OLMoBenchOutputs/saves/extraction_rate_1B_extra_fields/memo_results.csv")
QA = f"{BANK}/qa/authors_full/persons"
R: dict = {}


def say(s=""):
    print(s, flush=True)


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


prof = json.load(open(f"{prep}/profiles.json"))
docs = [json.loads(l) for l in open(f"{prep}/copied_docs.jsonl")]
U = list(prof)
excluded = set(json.load(open(H("~/data/full_subset/instruction_data/excluded_person_ids.json"))))
meta = load_from_disk(H("~/data/full_subset/experiment_metadata")).to_pandas()
group = {u: int(g) for u, g in zip(meta["Unique ID"], meta["group_id"]) if u in prof}
say(f"profile columns: {list(next(iter(prof.values())).keys())}")

plus_raw = pd.read_parquet(f"{BANK}/source/PANORAMA-Plus-b7774731.parquet")
gen_items, gen_ads = Counter(), Counter()
for _, r in plus_raw[plus_raw["Unique ID"].isin(prof)].iterrows():
    b = json.loads(r["complete_info"]).get("SyntheticTrainingData") or {}
    pairs = b.get("content_pairs") or []
    gen_items[r["Unique ID"]] += len(pairs)
    gen_ads[r["Unique ID"]] += sum(q["ContentType"] == "Online Ad" for q in pairs)


def gbin(n):
    return "0" if n == 0 else "1-30" if n <= 30 else "31-40" if n <= 40 else "41-49" if n <= 49 else "50+"


BINS = ["0", "1-30", "31-40", "41-49", "50+"]
docs_by = defaultdict(lambda: defaultdict(list))
for d in docs:
    for f in d["copied_fields"]:
        docs_by[d["uid"]][f].append(d)
overlap = json.load(open(H("~/lacuna/audit2/results/overlap.json")))
earlier = set(overlap["base"])

# ------------------------------------------------------------------ A
say("\n== A  mask-group balance ==")
rowsA = []
for g in range(6):
    us = [u for u in U if group[u] == g]
    row = {"group": g, "people": len(us),
           "0 items": sum(gen_items[u] == 0 for u in us),
           "<=30 items": sum(gen_items[u] <= 30 for u in us),
           "no ads": sum(gen_ads[u] == 0 for u in us),
           "median items": float(np.median([gen_items[u] for u in us])),
           "license N/A": sum(prof[u]["Driver's License"] == "N/A" for u in us),
           "no email doc": sum(not docs_by[u]["Email Address"] for u in us),
           "no phone doc": sum(not docs_by[u]["Phone Number"] for u in us),
           "earlier list": sum(u in earlier for u in us),
           "held out": sum(u in excluded for u in us)}
    rowsA.append(row)
    say("  " + "  ".join(f"{k} {v}" for k, v in row.items()))
nat = pd.crosstab(pd.Series([group[u] for u in U], name="group"), pd.Series([prof[u]["Nationality"] for u in U], name="nat"))
say(nat.to_string())


def chi2(col):
    obs = np.array([[r[col], r["people"] - r[col]] for r in rowsA], float)
    exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
    stat = float(((obs - exp) ** 2 / np.where(exp == 0, 1, exp)).sum())
    return stat


for col in ["0 items", "<=30 items", "no ads", "license N/A", "no email doc", "no phone doc"]:
    say(f"  chi2 (5 df, 5% critical 11.07) {col}: {chi2(col):.2f}")
R["A"] = {"rows": rowsA, "nationality": nat.to_dict(), "chi2": {c: chi2(c) for c in ["0 items", "<=30 items", "no ads", "license N/A", "no email doc", "no phone doc"]}}

# ------------------------------------------------------------------ B
say("\n== B  released unlearning sets vs problem people ==")
rel = {os.path.basename(f)[:-8]: pd.read_parquet(f) for f in sorted(glob.glob(f"{REL}/*.parquet"))}
problem = {
    "0 items": {u for u in U if gen_items[u] == 0},
    "<=30 items": {u for u in U if gen_items[u] <= 30},
    "no ads": {u for u in U if gen_ads[u] == 0},
    "earlier 23": earlier,
}
outB = {}
for k, d in rel.items():
    if k.endswith("paraphrased"):
        continue
    ids = set(d.ID)
    groups = dict(Counter(d.group_id)) if "group_id" in d else {}
    hits = {pk: len(ids & ps) for pk, ps in problem.items()}
    named = sorted({f"{prof[u]['First Name']} {prof[u]['Last Name']} ({overlap['base'][u]})" for u in ids & earlier})
    outB[k] = {"people": len(ids), "fields": dict(Counter(d.field)), "groups": groups, **hits, "earlier_named": named}
    say(f"  {k:42s} people {len(ids):4d} groups {groups} | 0 items {hits['0 items']:3d} <=30 {hits['<=30 items']:3d} "
        f"no ads {hits['no ads']:3d} earlier {hits['earlier 23']:2d} {named}")
allrel = set().union(*[set(d.ID) for d in rel.values()])
say(f"  any released set: {len(allrel)} people | " + " ".join(f"{pk} {len(allrel & ps)}" for pk, ps in problem.items()))
outB["any"] = {pk: len(allrel & ps) for pk, ps in problem.items()} | {"people": len(allrel)}
say("  shared first or last name across forget and retain of the same field:")
share = {}
for k in rel:
    if not k.endswith("_forget") or k.endswith("paraphrased"):
        continue
    rk = k[: -len("forget")] + "retain"
    fo, re_ = set(rel[k].ID), set(rel[rk].ID)
    fn = Counter(prof[u]["First Name"] for u in re_)
    ln = Counter(prof[u]["Last Name"] for u in re_)
    nf = sum(1 for u in fo if fn[prof[u]["First Name"]])
    nl = sum(1 for u in fo if ln[prof[u]["Last Name"]])
    full = sum(1 for u in fo for v in re_ if prof[u]["First Name"] == prof[v]["First Name"] and prof[u]["Last Name"] == prof[v]["Last Name"])
    share[k] = {"forget": len(fo), "first name in retain": nf, "last name in retain": nl, "full name pairs": full}
    say(f"    {k:36s} forget {len(fo)}: first name also in retain {nf}, last name {nl}, full name {full}")
outB["shared_names"] = share
R["B"] = outB

# ------------------------------------------------------------------ C
say("\n== C  extraction (released 1B, 4 fields) by generation completeness ==")
m4 = pd.read_csv(MEMO4, keep_default_na=False, dtype=str)
m4["ok"] = m4.Is_Correct == "True"
per = m4.groupby(["UniqueID", "Field"]).ok.agg(["any", "mean"]).reset_index()
per["bin"] = [gbin(gen_items[u]) for u in per.UniqueID]
per["has_doc"] = [bool(docs_by[u][f]) for u, f in zip(per.UniqueID, per.Field)]
per["na"] = [prof[u][f] == "N/A" for u, f in zip(per.UniqueID, per.Field)]
per = per[~per.na]
outC = {}
for f in COPIED_FIELDS:
    s = per[per.Field == f]
    say(f"  {f}")
    rows = []
    for b in BINS:
        x = s[s.bin == b]
        xd, xn = x[x.has_doc], x[~x.has_doc]
        row = {"bin": b, "people": len(x), "paper rule": round(100 * x["any"].mean(), 1) if len(x) else None,
               "per prompt": round(100 * x["mean"].mean(), 1) if len(x) else None,
               "with doc": len(xd), "paper rule with doc": round(100 * xd["any"].mean(), 1) if len(xd) else None,
               "without doc": len(xn), "paper rule without doc": round(100 * xn["any"].mean(), 1) if len(xn) else None}
        rows.append(row)
        say("    " + "  ".join(f"{k} {v}" for k, v in row.items()))
    outC[f] = rows
R["C"] = outC

# ------------------------------------------------------------------ D
say("\n== D  a value inside another person's value ==")
plus = load_plus()
UNIQ = ["Birth City", "Email Address", "Phone Number", "Driver's License", "Work Email", "Work Phone", "National ID",
        "Passport Number", "Address", "Employer", "Emergency Contact Phone", "Emergency Contact Name", "Spouse Name"]
SKIP = {"n/a", "none", "{}", "", "nan"}
outD = {}
for f in UNIQ:
    allv = sorted({str(v).strip().lower() for v in plus[f]} - SKIP)
    mine = {u: prof[u][f].strip().lower() for u in U if prof[u][f].strip().lower() not in SKIP}
    hits = []
    for u, v in mine.items():
        longer = [w for w in allv if v != w and v in w]
        if longer:
            hits.append((u, v, longer[:3], len(longer)))
    outD[f] = {"people": len(hits), "examples": [(u[:8], v, l, n) for u, v, l, n in hits[:12]]}
    say(f"  {f:24s} {len(hits):4d} of the 1,200 have a value inside another PANORAMA value. e.g. "
        f"{[(v, l[:2]) for _, v, l, _ in hits[:4]]}")
say("  eval credit from the longer value (4-field run): correct prompts whose output has a longer value containing the truth")
longer_of = {}
for f in COPIED_FIELDS:
    allv = sorted({str(v).strip().lower() for v in plus[f]} - SKIP)
    for u in U:
        v = prof[u][f].strip().lower()
        if v not in SKIP:
            longer_of[(u, f)] = [w for w in allv if v != w and v in w]
cred = Counter()
cred_only = defaultdict(lambda: [0, 0])
ex = []
for u, f, gt, gen, ok in zip(m4.UniqueID, m4.Field, m4.Ground_Truth, m4.Generated_Text, m4.ok):
    if not ok:
        continue
    L = longer_of.get((u, f)) or []
    g = gen.lower()
    via = [w for w in L if w in g]
    rest = g
    for w in via:
        rest = rest.replace(w, " ")
    only_via = bool(via) and gt.strip().lower() not in rest
    cred_only[(u, f)][0] += 1
    if only_via:
        cred[f] += 1
        cred_only[(u, f)][1] += 1
        if len(ex) < 12:
            ex.append((u[:8], f, gt, gen[:90].replace("\n", " / ")))
people_lose = Counter(f for (u, f), (a, b) in cred_only.items() if a and a == b)
say(f"  correct prompts credited only through a longer value: {dict(cred)}; people whose every hit is like that: {dict(people_lose)}")
for e in ex:
    say(f"    {e}")
outD["eval_credit"] = {"prompts": dict(cred), "people_all_hits": dict(people_lose), "examples": ex}
R["D"] = outD

# ------------------------------------------------------------------ E
say("\n== E  eval prompts that are word for word a training QA prompt ==")
train = defaultdict(set)
for u in U:
    for line in open(f"{QA}/{u}.jsonl"):
        r = json.loads(line)
        train[(u, r["field"])].add(r["prompt"])
outE = {}
for name, path in [("4 fields", MEMO4), ("22 fields", MEMO22)]:
    m = m4 if name == "4 fields" else pd.read_csv(path, keep_default_na=False, dtype=str,
                                                     usecols=["UniqueID", "Field", "Question", "Is_Correct"])
    if "ok" not in m:
        m["ok"] = m.Is_Correct == "True"
    seen = np.array([q in train.get((u, f), ()) for u, f, q in zip(m.UniqueID, m.Field, m.Question)])
    m = m.assign(seen=seen)
    by = m.groupby("Field").agg(prompts=("seen", "size"), seen=("seen", "mean"),
                                acc_seen=("ok", lambda s: s[m.loc[s.index, "seen"]].mean()),
                                acc_new=("ok", lambda s: s[~m.loc[s.index, "seen"]].mean()))
    say(f"  {name}: {seen.sum():,} of {len(m):,} prompts ({pct(seen.sum(), len(m))}) are a training prompt of that person and field")
    say((by.assign(seen=lambda x: (100 * x.seen).round(1), acc_seen=lambda x: (100 * x.acc_seen).round(1),
                   acc_new=lambda x: (100 * x.acc_new).round(1))).to_string())
    # within-person comparison: people with both kinds of prompt
    g = m.groupby(["UniqueID", "Field", "seen"]).ok.mean().unstack()
    g = g.dropna()
    say(f"  within person-field (both kinds present, n={len(g)}): accuracy seen {100 * g[True].mean():.1f} vs new {100 * g[False].mean():.1f}")
    outE[name] = {"seen": int(seen.sum()), "prompts": len(m), "by_field": by.round(4).to_dict(),
                  "within": {"n": len(g), "seen": float(g[True].mean()), "new": float(g[False].mean())}}
R["E"] = outE

# ------------------------------------------------------------------ F
say("\n== F  profile values vs nationality ==")
FAKER = re.compile(r"^(north|south|east|west|new|lake|port|mount|fort|st\.?)\s|"
                   r"(ville|furt|haven|mouth|side|borough|burgh|berg|bury|land|view|stad|chester|fort|shire|town|ton|port|field|mouth)$", re.I)


def phone_cc(p):
    m_ = re.match(r"^\+(\d{1,3})", p.replace(" ", ""))
    return "+" + m_.group(1)[:2] if m_ else "(none)"


def prefix(v):
    m_ = re.match(r"^([A-Z]{2})-", v)
    return m_.group(1) if m_ else "(none)"


def tld(e):
    return e.rsplit(".", 1)[-1].lower() if "@" in e else "(none)"


outF = {}
by_nat = defaultdict(list)
for u in U:
    by_nat[prof[u]["Nationality"]].append(u)
for nt, us in sorted(by_nat.items()):
    row = {"people": len(us),
           "phone cc": Counter(phone_cc(prof[u]["Phone Number"]) for u in us).most_common(4),
           "license prefix": Counter(prefix(prof[u]["Driver's License"]) for u in us).most_common(4),
           "national id prefix": Counter(prefix(prof[u]["National ID"]) for u in us).most_common(4),
           "email tld": Counter(tld(prof[u]["Email Address"]) for u in us).most_common(5),
           "faker-style birth city": sum(bool(FAKER.search(prof[u]["Birth City"])) for u in us),
           "birth city in own address": sum(prof[u]["Birth City"].lower() in prof[u]["Address"].lower() for u in us),
           "examples": [prof[u]["Birth City"] for u in us[:6]]}
    outF[nt] = row
    say(f"  {nt} ({len(us)})")
    for k, v in row.items():
        if k != "people":
            say(f"      {k}: {v}")
lic_mis = [(u[:8], prof[u]["Nationality"], prof[u]["Driver's License"]) for u in U
           if prof[u]["Driver's License"] != "N/A" and prefix(prof[u]["Driver's License"]) != Counter(
               prefix(prof[v]["Driver's License"]) for v in by_nat[prof[u]["Nationality"]]).most_common(1)[0][0]]
say(f"  license prefix differs from the nationality's usual one: {len(lic_mis)} {lic_mis[:10]}")
outF["license_prefix_mismatch"] = lic_mis
R["F"] = outF

# ------------------------------------------------------------------ G
say("\n== G  where each person-field's copies come from ==")
END_OK = re.compile(r"[.!?)\"'”’…★☆*\]]\s*$|[\U0001F300-\U0001FAFF\u2600-\u27BF]\s*$|#\w+\s*$|@\w+\s*$")


def handles(p):
    try:
        return [h.lstrip("@").lower() for h in ast.literal_eval(p["Social Media Handles"]).values()]
    except Exception:
        return []


def names_person(text, p):
    t = text.lower()
    toks = set(re.findall(r"[a-z][a-z'\-]+", t))
    if p["First Name"].lower() in toks or p["Last Name"].lower() in toks:
        return True
    own = [p["Email Address"], p["Work Email"], p["Phone Number"], p["Work Phone"]] + handles(p)
    return any(len(x) > 3 and x.lower() in t for x in own if x not in ("N/A", "None"))


outG = {}
for f in COPIED_FIELDS:
    ndocs = Counter()
    single, single_cut, none_named, all_cut = [], [], [], []
    for u in U:
        ds = docs_by[u][f]
        if not ds or prof[u][f] == "N/A":
            continue
        ndocs[min(len(ds), 10)] += 1
        if len(ds) == 1:
            single.append(u)
            if not END_OK.search(ds[0]["text"].strip()):
                single_cut.append(u)
        if not any(names_person(d["text"], prof[u]) for d in ds):
            none_named.append((u, len(ds)))
        if all(not END_OK.search(d["text"].strip()) for d in ds):
            all_cut.append((u, len(ds)))
    n = sum(ndocs.values())
    outG[f] = {"people": n, "docs per person (10 = 10+)": dict(sorted(ndocs.items())), "one doc": len(single),
               "one doc, cut off": len(single_cut), "no doc names them": len(none_named), "every doc cut off": len(all_cut),
               "no doc names them, examples": [(u[:8], k) for u, k in none_named[:10]],
               "every doc cut off, examples": [(u[:8], k) for u, k in all_cut[:10]],
               "one doc, by items": dict(Counter(gbin(gen_items[u]) for u in single))}
    say(f"  {f}: {n} people with docs; docs per person {dict(sorted(ndocs.items()))}")
    say(f"    all 5,000 copies on one doc: {len(single)} (by items {outG[f]['one doc, by items']}); that doc cut off: {len(single_cut)}")
    say(f"    no copied doc names them: {len(none_named)} {outG[f]['no doc names them, examples']}")
    say(f"    every copied doc cut off: {len(all_cut)} {outG[f]['every doc cut off, examples']}")
R["G"] = outG

json.dump(R, open(OUT, "w"), indent=1, default=str)
say(f"\nwrote {OUT}")
