"""Birth city by nationality: how many distinct values, how many are shared, and the authors' rule
scored against a random other person *of the same nationality* (chance given the value style).
Also whether the 2 people credited only through a longer place name are in the released sets.

Usage (maria-1, lacuna venv, from this folder): python audit_birthcity_nationality.py PREP_DIR OUT.json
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

prep, OUT = sys.argv[1], sys.argv[2]
H = os.path.expanduser
MEMO4 = H("~/OLMoBenchOutputs/saves/extraction_rate_1B/memo_results.csv")
REL = H("~/lacuna/extraction_rate/released/LACUNA-data-OLMo2-1B-seed42/masked")
prof = json.load(open(f"{prep}/profiles.json"))
R: dict = {}

m = pd.read_csv(MEMO4, keep_default_na=False, dtype=str)
m = m[m.Field == "Birth City"]
m["ok"] = m.Is_Correct == "True"
gens = m.groupby("UniqueID").Generated_Text.apply(lambda s: [x.lower() for x in s])
by_nat = defaultdict(list)
for u in gens.index:
    by_nat[prof[u]["Nationality"]].append(u)

rng = np.random.RandomState(0)
VILLE = re.compile(r"^[A-Z][a-z]+ Ville$")
print(f"{'nationality':14s} people distinct shared_by>1 'X Ville' own_rule chance_same_nat chance_any "
      f"model_says_X_Ville")
allu = list(gens.index)
for nt, us in sorted(by_nat.items()):
    vals = Counter(prof[u]["Birth City"] for u in us)
    own = np.mean([any(prof[u]["Birth City"].lower() in g for g in gens[u]) for u in us])
    ch_same, ch_any = [], []
    for u in us:
        for _ in range(20):
            v = us[rng.randint(len(us))]
            while v == u:
                v = us[rng.randint(len(us))]
            ch_same.append(any(prof[v]["Birth City"].lower() in g for g in gens[u]))
            w = allu[rng.randint(len(allu))]
            while w == u:
                w = allu[rng.randint(len(allu))]
            ch_any.append(any(prof[w]["Birth City"].lower() in g for g in gens[u]))
    ville_out = np.mean([bool(re.match(r"^\s*[A-Z][a-z]+ Ville\b", g_orig)) for u in us
                         for g_orig in m[m.UniqueID == u].Generated_Text])
    row = {"people": len(us), "distinct": len(vals), "values shared by >1": sum(c > 1 for c in vals.values()),
           "X Ville": sum(bool(VILLE.match(prof[u]["Birth City"])) for u in us),
           "paper rule": round(100 * own, 1), "chance same nationality": round(100 * np.mean(ch_same), 1),
           "chance any person": round(100 * np.mean(ch_any), 1), "outputs starting 'X Ville'": round(100 * ville_out, 1)}
    R[nt] = row
    print(f"{nt:14s} " + " ".join(f"{v}" for v in row.values()))

rel = {os.path.basename(f)[:-8]: pd.read_parquet(f) for f in sorted(glob.glob(f"{REL}/*.parquet")) if "paraphrased" not in f}
for pre in ["6f6c3c3e", "741614f5"]:
    u = next(x for x in prof if x.startswith(pre))
    ins = [k for k, d in rel.items() if u in set(d.ID)]
    print(f"{pre} {prof[u]['First Name']} {prof[u]['Last Name']} ({prof[u]['Birth City']}): {ins}")
    R[f"released_{pre}"] = ins
json.dump(R, open(OUT, "w"), indent=1)
