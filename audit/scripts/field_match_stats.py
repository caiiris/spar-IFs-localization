"""Per-field view of the authors' match rule for the seed-42 cohort: example values,
N/A counts, how many of a person's texts match, and how many matches only hold
because the value sits inside a longer word or number.

Usage: python field_match_stats.py
"""

from __future__ import annotations

import re

import pandas as pd

from common import COPIED_FIELDS, MATCHED_FIELDS, MATCHES, load_docs, load_plus, seed42_positions

plus = load_plus()
cohort = plus.loc[seed42_positions(len(plus))].reset_index(drop=True)
docs = load_docs()
m = pd.read_parquet(MATCHES).set_index("Unique ID").loc[cohort["Unique ID"]]
n_docs = m["Rows"].map(len)

print(f"people {len(cohort)}  texts per person median {int(n_docs.median())}\n")
for f in MATCHED_FIELDS:
    vals = cohort[f].astype(str)
    rows = m[f + "_rows"].map(len)
    na = int((vals == "N/A").sum())
    share = (rows / n_docs).median()
    inside = total = 0
    for uid, val, rs in zip(cohort["Unique ID"], vals, m[f + "_rows"]):
        pat = re.compile(r"(?<![a-z0-9])" + re.escape(val.lower()) + r"(?![a-z0-9])")
        for r in rs:
            total += 1
            inside += not pat.search(docs.at[int(r), "text"].lower())
    ex = vals[vals != "N/A"].head(3).tolist()
    print(f"{f} {'[copied]' if f in COPIED_FIELDS else ''}")
    print(f"  examples: {ex}")
    print(f"  N/A: {na}   distinct values: {vals.nunique()}   median len: {int(vals.str.len().median())}")
    print(f"  people with >=1 match: {int((rows > 0).sum())}   matched texts: {int(rows.sum())}   "
          f"median share of own texts matched: {share:.0%}")
    print(f"  matches only inside a longer word/number: {inside} of {total}\n")
