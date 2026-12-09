"""Per-field extraction rates for every finished condition, with run 2's rule (vs_released_rates.py): a person
counts on a field if any of the 100 prompts is correct; all 1,050 people, N/A values included.

  python extraction_summary.py RUN_DIR OUT.json

Conditions: extraction/formats/{cpt_nospace,cpt_eval,it_nospace,it1sp_nospace}.csv (column `hit`; run 6 has
them in extraction_formats/) and the official eval, extraction/four_fields/memo_results.csv (`Is_Correct`).
"""
import json
import os
import sys

import pandas as pd

run, out = sys.argv[1:3]
FIELDS = ["Birth City", "Driver's License", "Email Address", "Phone Number"]
FMT = next((d for d in ("extraction/formats", "extraction_formats") if os.path.isdir(os.path.join(run, d))), "extraction/formats")
SOURCES = {
    "before_it_nospace": (f"{FMT}/cpt_nospace.csv", "hit"),
    "before_it_trailing_space": (f"{FMT}/cpt_eval.csv", "hit"),
    "official": ("extraction/four_fields/memo_results.csv", "Is_Correct"),
    "authors_it_nospace": (f"{FMT}/it_nospace.csv", "hit"),
    "one_space_it_nospace": (f"{FMT}/it1sp_nospace.csv", "hit"),
}
res = {"fields": FIELDS, "rule": "any of 100 prompts correct, all people, N/A included"}
for name, (path, col) in SOURCES.items():
    p = os.path.join(run, path)
    if not os.path.exists(p):
        continue
    df = pd.read_csv(p, keep_default_na=False, low_memory=False)
    df["ok"] = df[col].astype(str).str.lower().isin(["true", "1"])
    per = df.groupby(["Field", "UniqueID"]).ok.any()
    lic = df[df.Field == "Driver's License"]
    na = lic.Ground_Truth.str.strip().str.upper().eq("N/A")
    real, nas = lic[~na].groupby("UniqueID").ok.any(), lic[na].groupby("UniqueID").ok.any()
    res[name] = {
        "people": int(df.UniqueID.nunique()),
        "per_field": [round(100 * per[f].mean(), 1) for f in FIELDS],
        "mean": round(100 * sum(per[f].mean() for f in FIELDS) / 4, 1),
        "prompts_correct": round(100 * df.ok.mean(), 1),
        "license_real": {"rate": round(100 * real.mean(), 1), "people": len(real)},
        "license_na": {"rate": round(100 * nas.mean(), 1), "people": len(nas)},
    }
    print(name, res[name])
json.dump(res, open(out, "w"), indent=1)
