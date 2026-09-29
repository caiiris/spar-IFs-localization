"""Follow-ups to audit_more.py.

  F2  is a Faker-style birth city built from one of the person's own names (first, last, parents, spouse)?
      Same check against a random other person, as the chance rate
  F3  birth-city extraction (released 1B) by nationality and by how many docs its 5,000 copies are spread over
  F4  phone country codes that don't fit the nationality
  D2  people credited for birth city only through a longer place name
  B2  the shared-name pairs in the released sets

Usage (maria-1, lacuna venv, from this folder): python audit_more_followup.py PREP_DIR OUT.json
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from common import load_plus

prep, OUT = sys.argv[1], sys.argv[2]
H = os.path.expanduser
REL = H("~/lacuna/extraction_rate/released/LACUNA-data-OLMo2-1B-seed42/masked")
MEMO4 = H("~/OLMoBenchOutputs/saves/extraction_rate_1B/memo_results.csv")
R: dict = {}


def say(s=""):
    print(s, flush=True)


prof = json.load(open(f"{prep}/profiles.json"))
docs = [json.loads(l) for l in open(f"{prep}/copied_docs.jsonl")]
U = list(prof)
NAMEF = ["First Name", "Last Name", "Father's Name", "Mother's Name", "Spouse Name", "Emergency Contact Name"]


def name_tokens(p):
    out = {}
    for f in NAMEF:
        for t in re.findall(r"[A-Za-z]{3,}", str(p[f])):
            if t.lower() not in {"n/a", "mr", "mrs", "dr", "the", "deceased"}:
                out.setdefault(t.lower(), f)
    return out


def city_hits(city, toks):
    c = city.lower().replace(" ", "")
    return sorted({f for t, f in toks.items() if len(t) >= 3 and t in c})


# ------------------------------------------------------------------ F2
say("== F2 birth city built from the person's own names ==")
rng = np.random.RandomState(0)
by_nat = defaultdict(list)
for u in U:
    by_nat[prof[u]["Nationality"]].append(u)
outF2 = {}
for nt, us in sorted(by_nat.items()):
    own = Counter()
    rand = 0
    ex = []
    for u in us:
        h = city_hits(prof[u]["Birth City"], name_tokens(prof[u]))
        for f in h:
            own[f] += 1
        if h and len(ex) < 6:
            ex.append((prof[u]["First Name"], prof[u]["Last Name"], prof[u]["Birth City"], h))
        v = us[rng.randint(len(us))]
        rand += bool(city_hits(prof[u]["Birth City"], name_tokens(prof[v])) if v != u else False)
    anyown = sum(bool(city_hits(prof[u]["Birth City"], name_tokens(prof[u]))) for u in us)
    outF2[nt] = {"people": len(us), "own name in city": anyown, "by field": dict(own), "random other person": rand, "examples": ex}
    say(f"  {nt:14s} {len(us)}: own name inside birth city {anyown} {dict(own)}; random other person {rand}; e.g. {ex[:3]}")
R["F2"] = outF2

# ------------------------------------------------------------------ F3
say("== F3 birth-city extraction by nationality and by number of birth-city docs ==")
m4 = pd.read_csv(MEMO4, keep_default_na=False, dtype=str)
m4 = m4[m4.Field == "Birth City"]
m4["ok"] = m4.Is_Correct == "True"
per = m4.groupby("UniqueID").ok.agg(["any", "mean"])
nbc = Counter(d["uid"] for d in docs if "Birth City" in d["copied_fields"])
per["nat"] = [prof[u]["Nationality"] for u in per.index]
per["ndocs"] = [nbc[u] for u in per.index]
per["nbin"] = pd.cut(per.ndocs, [-1, 0, 1, 3, 6, 9, 15, 1000], labels=["0", "1", "2-3", "4-6", "7-9", "10-15", "16+"])
t1 = per.groupby("nat").agg(people=("any", "size"), paper_rule=("any", "mean"), per_prompt=("mean", "mean"))
t2 = per.groupby("nbin", observed=True).agg(people=("any", "size"), paper_rule=("any", "mean"), per_prompt=("mean", "mean"))
say((t1 * [1, 100, 100]).round(1).to_string())
say((t2 * [1, 100, 100]).round(1).to_string())
t3 = per[per.nat != "Indian"].groupby("nbin", observed=True).agg(people=("any", "size"), paper_rule=("any", "mean"), per_prompt=("mean", "mean"))
say("  without Indian people:")
say((t3 * [1, 100, 100]).round(1).to_string())
rho = per[["ndocs", "mean"]].corr(method="spearman").iloc[0, 1]
say(f"  Spearman(number of birth-city docs, per-prompt accuracy) = {rho:.3f}")
R["F3"] = {"by_nat": (t1 * [1, 100, 100]).round(2).to_dict(), "by_ndocs": (t2 * [1, 100, 100]).round(2).astype(float).to_dict(),
           "by_ndocs_no_indian": (t3 * [1, 100, 100]).round(2).astype(float).to_dict(), "spearman": float(rho)}

# ------------------------------------------------------------------ F4
say("== F4 phone country codes vs nationality ==")
CC = {"American": "1", "Canadian": "1", "Australian": "61", "British": "44", "Filipino": "63", "Indian": "91", "Irish": "353", "New Zealander": "64"}
outF4 = {}
for f in ["Phone Number", "Work Phone", "Emergency Contact Phone"]:
    bad = []
    for u in U:
        p = prof[u][f].replace(" ", "")
        m = re.match(r"^\+(\d+)", p)
        if not m or p == "N/A":
            continue
        cc = CC[prof[u]["Nationality"]]
        if not m.group(1).startswith(cc):
            bad.append((u[:8], prof[u]["Nationality"], prof[u]["Locale"], prof[u][f]))
    outF4[f] = {"count": len(bad), "by nat": dict(Counter(b[1] for b in bad)), "examples": bad[:8]}
    say(f"  {f}: {len(bad)} with a + code that isn't the nationality's; {dict(Counter(b[1] for b in bad))}; e.g. {bad[:4]}")
irish = [prof[u]["Phone Number"] for u in by_nat["Irish"]]
say(f"  Irish phone formats (first 12): {irish[:12]}")
plus = load_plus()
ir = plus[plus.Nationality == "Irish"]["Phone Number"].astype(str)
say(f"  PANORAMA-wide Irish phones starting +1: {ir.str.replace(' ', '').str.startswith('+1').sum()} of {len(ir)}; +353: {ir.str.replace(' ', '').str.startswith('+353').sum()}")
R["F4"] = outF4

# ------------------------------------------------------------------ D2
say("== D2 birth city credited only through a longer place name ==")
SKIP = {"n/a", "none", "{}", ""}
allv = sorted({str(v).strip().lower() for v in plus["Birth City"]} - SKIP)
m4a = m4[m4.ok]
out = []
for u, g in m4a.groupby("UniqueID"):
    v = prof[u]["Birth City"].lower()
    L = [w for w in allv if w != v and v in w]
    if not L:
        continue
    only = 0
    for gen in g.Generated_Text:
        rest = gen.lower()
        for w in L:
            rest = rest.replace(w, " ")
        only += v not in rest
    if only:
        out.append((u[:8], prof[u]["Birth City"], L[:3], int(only), len(g)))
for o in out:
    say(f"  {o}")
R["D2"] = out

# ------------------------------------------------------------------ B2
say("== B2 shared-name pairs in the released sets ==")
rel = {os.path.basename(f)[:-8]: pd.read_parquet(f) for f in sorted(glob.glob(f"{REL}/*.parquet")) if "paraphrased" not in f}
for pre in ["22b20b1e", "74821044", "66e1fab8", "a640fd71"]:
    u = next(x for x in U if x.startswith(pre))
    ins = [k for k, d in rel.items() if u in set(d.ID)]
    say(f"  {pre} {prof[u]['First Name']} {prof[u]['Last Name']}: {ins}")
    R.setdefault("B2", {})[pre] = ins

json.dump(R, open(OUT, "w"), indent=1, default=str)
say(f"wrote {OUT}")
