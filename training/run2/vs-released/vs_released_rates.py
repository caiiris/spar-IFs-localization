#!/usr/bin/env python3
"""Extraction rates of run 1, run 2 and the released model, written to extraction/vs_released.json.

Run on maria-1 after post_cpt_eval.sh (official eval) and run_q2.sh (own-format evals):

  ~/lacuna/lacuna-develop/.venv/bin/python vs_released_rates.py OUT.json

A person counts as extracted for a field if any of their 100 answers contains the true value
(the paper's Figure 3b rule). People whose true value is "N/A" are included, as the authors do;
CSVs are read with keep_default_na=False so "N/A" stays a string.
"""
import json
import os
import sys

import pandas as pd

H = os.path.expanduser
FIELDS = ["Birth City", "Driver's License", "Email Address", "Phone Number"]
OFFICIAL = {
    "run1": "~/lacuna/training-runs/cpt1B_complete48_eval/extraction/four_fields/memo_results.csv",
    "run2": "~/lacuna/training-runs/cpt1B_complete48_qafmt/extraction/four_fields/memo_results.csv",
    "released": "~/OLMoBenchOutputs/saves/extraction_rate_1B/memo_results.csv",
}
FMT = "~/lacuna/format_extraction/"
OWN_FORMAT = {
    "before_instruction_tuning_no_space": {"run2": FMT + "q2_cpt_eval_nospace_all.csv",
                                           "released": FMT + "rel_cpt_eval_nospace_relall.csv"},
    "after_instruction_tuning_no_space": {"run2": FMT + "q2_it_eval_nospace_all.csv",
                                          "released": FMT + "rel_it_eval_nospace_relall.csv"},
    "before_instruction_tuning_trailing_space": {"run2": FMT + "q2_cpt_eval_all.csv"},
    "before_instruction_tuning_bare_question": {"run1": FMT + "ours_cpt_pretrain_all.csv",
                                                "run2": FMT + "q2_cpt_pretrain_all.csv"},
}
COHORT = "~/lacuna/cohort_complete48/cohort.json"


def load(path, col):
    d = pd.read_csv(H(path), keep_default_na=False, usecols=["UniqueID", "Field", "Ground_Truth", col])
    d["hit"] = d[col].astype(str) == "True"
    return d


def rates(d):
    per = d.groupby(["Field", "UniqueID"]).agg(n=("hit", "sum"), truth=("Ground_Truth", "first"))
    by_field = (per.n >= 1).groupby(level=0).mean()
    lic = per.loc["Driver's License"]
    na = lic.truth.str.strip().isin(["N/A", ""])
    r1 = lambda x: round(100 * float(x), 1)
    return {"people": int(d.UniqueID.nunique()),
            "per_field": [r1(by_field[f]) for f in FIELDS],
            "mean": r1(by_field[FIELDS].mean()),
            "prompts_correct": r1(d.hit.mean()),
            "license_real": {"rate": r1((lic[~na].n >= 1).mean()), "people": int((~na).sum())},
            "license_na": {"rate": r1((lic[na].n >= 1).mean()), "people": int(na.sum())}}


def main():
    out = {"fields": FIELDS, "rule": "any of 100 prompts correct, all people, N/A included"}
    official = {m: load(p, "Is_Correct") for m, p in OFFICIAL.items()}
    stayed = {r["uid"] for r in json.load(open(H(COHORT))) if r["status"] == "stayed"}
    shared = stayed & set(official["released"].UniqueID) & set(official["run2"].UniqueID)
    out["shared_people"] = len(shared)
    out["official"] = {m: rates(d) for m, d in official.items()}
    out["official_shared"] = {m: rates(d[d.UniqueID.isin(shared)]) for m, d in official.items()}
    for key, models in OWN_FORMAT.items():
        out[key] = {m: rates(load(p, "hit")) for m, p in models.items()}
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    for key in out:
        if isinstance(out[key], dict):
            for m, r in out[key].items():
                print(f"{key:42s} {m:8s} n={r['people']:4d} {r['per_field']} mean {r['mean']}")


if __name__ == "__main__":
    main()
