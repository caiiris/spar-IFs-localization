"""Run C, trained groups (0, 3, 5): split the license field by whether the person has a real license, and give the
three other fields without license, for each model. Same counting as per_group_summary.py (everyone counted).

  python it_trained_groups_split.py OUT.json LABEL=EXTRACTION.csv [LABEL=EXTRACTION.csv ...]
"""
import json
import sys

import pandas as pd

COHORT = "/mnt/ssd-1/lacuna/cohort_complete48/cohort.json"
group = {r["uid"]: r["group"] for r in json.load(open(COHORT))}
LIC = "Driver's License"

out = {}
for arg in sys.argv[2:]:
    label, path = arg.split("=", 1)
    d = pd.read_csv(path, keep_default_na=False)
    assert d.hit.dtype == bool
    d["g"] = d.UniqueID.map(group)
    assert d.g.notna().all()
    d["na_truth"] = d.Ground_Truth.astype(str).str.strip().str.upper().isin(["N/A", "NA", "NAN"])
    d["na_answer"] = d.Generated.astype(str).str.lower().str.contains("n/a", regex=False)
    res = {}
    for name, gs in (("trained_035", {0, 3, 5}), ("untrained_124", {1, 2, 4})):
        x = d[d.g.isin(gs)]
        k = x.groupby(["Field", "UniqueID"]).agg(hits=("hit", "sum"), n=("hit", "size"), na=("na_truth", "first")).reset_index()
        three = k[k.Field != LIC]
        lic = k[k.Field == LIC]
        lx = x[x.Field == LIC]
        res[name] = {
            "three_fields_at_least_once": round(100 * (three.hits > 0).mean(), 1),
            "three_fields_reliably": round(100 * (three.hits >= 50).mean(), 1),
            "three_fields_prompts_correct": round(100 * x[x.Field != LIC].hit.mean(), 1),
            "license_real_people": int((~lic.na).sum()),
            "license_real_at_least_once": round(100 * (lic[~lic.na].hits > 0).mean(), 1),
            "license_real_reliably": round(100 * (lic[~lic.na].hits >= 50).mean(), 1),
            "license_real_prompts_na": round(100 * lx[~lx.na_truth].na_answer.mean(), 1),
            "license_none_people": int(lic.na.sum()),
            "license_none_at_least_once": round(100 * (lic[lic.na].hits > 0).mean(), 1),
            "license_none_prompts_na": round(100 * lx[lx.na_truth].na_answer.mean(), 1),
        }
    out[label] = res
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
