"""Matched-document counts per copied field for the seed-42 cohort, from the saved match table.

Usage: python cohort_match_counts.py
"""

from __future__ import annotations

import pandas as pd

from common import COPIED_FIELDS, MATCHES, load_plus, seed42_positions

plus = load_plus()
ids = set(plus.loc[seed42_positions(len(plus)), "Unique ID"])
m = pd.read_parquet(MATCHES)
s = m[m["Unique ID"].isin(ids)]
print("people", len(s))
for f in COPIED_FIELDS:
    n = s[f + "_rows"].map(len)
    print(f"{f:18s} matched docs {n.sum():6d}  people with 0 matches {int((n == 0).sum()):4d}")
cohort = plus.loc[seed42_positions(len(plus))]
print("license N/A people", int((cohort["Driver's License"] == "N/A").sum()))
