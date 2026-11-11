"""Evaluation prompts for E4 (mean ablation): the authors' extraction prompts,
the first --k per person and field, real answers only (no "N/A"), with each
person's group from the pack's cohort.json. Writes e4_prompts.json.
"""
import argparse
import json

import pandas as pd

MEMO = "/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_mlponly/extraction/four_fields/memo_results.csv"
COHORT = "/mnt/ssd-1/iris_runs/lacuna/packs/cohort_complete48_qafmt/cohort.json"

p = argparse.ArgumentParser()
p.add_argument("--k", type=int, default=2)
p.add_argument("--out", default="e4_prompts.json")
args = p.parse_args()

cohort = json.load(open(COHORT))
people = cohort if isinstance(cohort, list) else cohort.get("people", cohort.get("cohort", list(cohort.values())))
group = {r["uid"]: r["group"] for r in people}
d = pd.read_csv(MEMO, usecols=["UniqueID", "Field", "Question", "Ground_Truth"])
d = d[d.Ground_Truth.notna() & ~d.Ground_Truth.astype(str).str.upper().isin(["N/A", "NAN", ""])]
d = d[d.UniqueID.isin(group)].groupby(["UniqueID", "Field"], sort=False).head(args.k)
rows = [dict(uid=u, group=int(group[u]), field=f, q=q, a=str(a))
        for u, f, q, a in d[["UniqueID", "Field", "Question", "Ground_Truth"]].itertuples(index=False)]
json.dump(rows, open(args.out, "w"))
print(len(rows), "prompts;", pd.Series([r["group"] for r in rows]).value_counts().sort_index().to_dict())
