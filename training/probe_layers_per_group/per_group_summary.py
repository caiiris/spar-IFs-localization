"""Extraction per mask group, from format_extract.py outputs (the authors' 100 prompts per person and field).

  python per_group_summary.py OUT.json LABEL=EXTRACTION.csv [LABEL=EXTRACTION.csv ...]

Everyone counts, including people whose value is N/A (license; correct when the answer contains "N/A").
Per group and model: people with at least one correct prompt (%), reliably (at least 50 of 100, %), prompts
correct (%), median correct prompts among people extracted at least once, and at least once per field.
Also, for people with a real license, the share of license prompts answered "N/A" (`license_na_answers`).
Groups come from cohort_complete48/cohort.json.
"""
import json
import sys

import pandas as pd

COHORT = "/mnt/ssd-1/lacuna/cohort_complete48/cohort.json"
group = {r["uid"]: r["group"] for r in json.load(open(COHORT))}
out_path, runs = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
out = {}
for label, path in runs.items():
    d = pd.read_csv(path, keep_default_na=False)
    assert d.hit.dtype == bool, f"{label}: hit column not boolean"
    d["g"] = d.UniqueID.map(group)
    assert d.g.notna().all(), f"{label}: people outside the cohort"
    na = d.Ground_Truth.astype(str).str.strip().str.upper().isin(["N/A", "NA", "NAN"])
    lic = d[(d.Field == "Driver's License") & ~na]
    na_answer = lic.Generated.astype(str).str.lower().str.contains("n/a", regex=False).groupby(lic.g).mean()
    k = d.groupby(["g", "Field", "UniqueID"]).hit.sum().reset_index()
    rows = {}
    for g, x in k.groupby("g"):
        ex = x[x.hit > 0]
        rows[int(g)] = {"people": int(x.UniqueID.nunique()), "at_least_once": round(100 * (x.hit > 0).mean(), 1),
                        "reliably": round(100 * (x.hit >= 50).mean(), 1), "prompts_correct": round(x.hit.mean(), 1),
                        "median_among_extracted": float(ex.hit.median()) if len(ex) else None}
        for f, y in x.groupby("Field"):
            rows[int(g)][f] = round(100 * (y.hit > 0).mean(), 1)
        rows[int(g)]["license_na_answers"] = round(100 * na_answer.get(g, 0.0), 1)
    out[label] = rows
    print(label)
    print(pd.DataFrame(rows).T.to_string())
json.dump(out, open(out_path, "w"), indent=1)
print("PER_GROUP_DONE")
