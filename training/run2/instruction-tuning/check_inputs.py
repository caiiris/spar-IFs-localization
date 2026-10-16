#!/usr/bin/env python3
"""Check the instruction splits and metadata before any condition runs.

  SEED42_META=DIR SEED42_IT=DIR python check_inputs.py

For each cohort: the instruction split holds out 150 people (excluded_person_ids.json), none of them
among the people that cohort's model was evaluated on, and held-out plus evaluated people together are
the cohort's 1,200 (the Subset rows of experiment_metadata). Exits non-zero on any failure.
"""
import json
import os
import sys

import pandas as pd
from datasets import load_from_disk

H = os.path.expanduser
COHORTS = {
    "seed42 (released)": (os.environ["SEED42_META"], os.environ["SEED42_IT"],
                          "~/OLMoBenchOutputs/saves/extraction_rate_1B/memo_results.csv"),
    "complete48 (run 2)": ("~/lacuna/cohort_complete48/experiment_metadata", "~/lacuna/cohort_complete48/instruction_data",
                           "~/lacuna/training-runs/cpt1B_complete48_qafmt/extraction/four_fields/memo_results.csv"),
}


def subset_ids(meta_dir):
    meta = load_from_disk(H(meta_dir)).to_pandas()
    uid = next(c for c in meta.columns if "unique" in c.lower())
    return set(meta.loc[meta["Subset"].astype(bool), uid])


ok = True
for name, (meta, it, memo) in COHORTS.items():
    held = set(json.load(open(os.path.join(H(it), "excluded_person_ids.json"))))
    evaluated = set(pd.read_csv(H(memo), usecols=["UniqueID"]).UniqueID)
    cohort = subset_ids(meta)
    split = load_from_disk(H(it))
    checks = {
        "150 held out for instruction tuning": len(held) == 150,
        "1,050 evaluated": len(evaluated) == 1050,
        "held out and evaluated are disjoint": not (held & evaluated),
        "together they are the cohort's 1,200": (held | evaluated) == cohort and len(cohort) == 1200,
        "4,200 train / 1,800 eval examples": (len(split["train"]), len(split["eval"])) == (4200, 1800),
    }
    for check, passed in checks.items():
        print(f"{'ok  ' if passed else 'FAIL'} {name}: {check}")
        ok &= passed
sys.exit(0 if ok else 1)
