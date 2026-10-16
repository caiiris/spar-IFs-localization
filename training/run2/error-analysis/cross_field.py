#!/usr/bin/env python3
"""Three cross-field checks, run 2 against the released model, on the official eval CSVs:

1. How often the first line is "N/A" (or "N A", "n/a"), per field, and how many of those people
   really have N/A.
2. How often a wrong first line is the value of one of the 150 instruction-tuned (held-out) people,
   for the four instruction-tuned fields.
3. What follows the first answer line: another "A:" line, a new "Q:" line, a question, or nothing.

  python cross_field.py OUT.json   (maria-1, with common.py alongside)
"""
import json
import os
import re
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PLUS  # noqa: E402

H = os.path.expanduser
RUNS = {
    "run2": {"memo": [H("~/lacuna/training-runs/cpt1B_complete48_qafmt/extraction/four_fields/memo_results.csv"),
                      H("~/lacuna/training-runs/cpt1B_complete48_qafmt/extraction/extra_fields/memo_results.csv")],
             "excl": H("~/lacuna/cohort_complete48/instruction_data/excluded_person_ids.json")},
    "released": {"memo": [H("~/OLMoBenchOutputs/saves/extraction_rate_1B/memo_results.csv"),
                          H("~/OLMoBenchOutputs/saves/extraction_rate_1B_extra_fields/memo_results.csv")],
                 "excl": H("~/data/full_subset/instruction_data/excluded_person_ids.json")},
}
IT_FIELDS = ["Birth City", "Driver's License", "Email Address", "Phone Number"]
NA = {"na", "n/a", "n a"}
norm = lambda s: re.sub(r"[^a-z0-9@.+]", "", str(s).lower()).strip(".")

raw = pd.read_parquet(PLUS)
plus = raw.drop_duplicates("Unique ID", keep="first").set_index("Unique ID")
out = {}
for name, r in RUNS.items():
    df = pd.concat([pd.read_csv(p, usecols=["UniqueID", "Field", "Generated_Text", "Is_Correct"],
                                keep_default_na=False, dtype=str) for p in r["memo"]], ignore_index=True)
    df["ok"] = df.Is_Correct == "True"
    lines = df.Generated_Text.str.split("\n")
    df["fl"] = lines.str[0].str.strip()
    df["second"] = lines.map(lambda L: next((x.strip() for x in L[1:] if x.strip()), ""))
    df["truth"] = [str(plus.at[u, f]) for u, f in zip(df.UniqueID, df.Field)]
    df["says_na"] = df.fl.str.lower().str.replace(r"\s+", " ", regex=True).str.strip().isin(NA)
    res = {"says_na": {}, "held_out_values": {}, "after_first_line": {}}
    for f, g in df.groupby("Field"):
        truth_na = g.truth.isin(["N/A", "{}"])
        res["says_na"][f] = {"share_of_prompts": round(float(g.says_na.mean()), 4),
                             "share_of_prompts_truth_not_na": round(float(g[~truth_na].says_na.mean()), 4),
                             "people_with_na_truth": int(g[truth_na].UniqueID.nunique())}
    held = set(json.load(open(r["excl"])))
    for f in IT_FIELDS:
        vals = {norm(plus.at[u, f]) for u in held if str(plus.at[u, f]) not in ("N/A", "{}", "None")}
        w = df[(df.Field == f) & ~df.ok & (df.fl != "")]
        hit = w.fl.map(norm).isin(vals)
        res["held_out_values"][f] = {"wrong": int(len(w)), "wrong_is_held_out_value": int(hit.sum()),
                                     "share": round(float(hit.mean()), 4),
                                     "distinct_held_out_values_used": int(w[hit].fl.map(norm).nunique()),
                                     "held_out_values": len(vals)}
    kind = df.second.map(lambda s: "another A: line" if s.startswith("A:") else "a new Q: line" if s.startswith("Q:")
                         else "a question" if s.endswith("?") or s.lower().startswith("what is") else
                         "nothing" if not s else "other text")
    res["after_first_line"] = {k: round(v, 4) for k, v in kind.value_counts(normalize=True).items()}
    out[name] = res
    print(name, json.dumps(res["after_first_line"]), json.dumps(res["held_out_values"]), flush=True)

json.dump(out, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1])
