"""Extraction rates exactly as the authors' pipeline decides "memorized".

Imports get_eligible_ids and MIN_MEMORIZED_PER_PERSON_FIELD from their
create_memorized_datasets.py and applies their own filter (line 232 / 400):
pd.read_csv(memo) -> Is_Correct == True & Ground_Truth.notna() -> >= 2 distinct correct prompts.
Is_Correct is their memorization.py line 66, computed before any CSV round trip.

Usage: cd $LACUNA_DEV/src && ../.venv/bin/python authors_rates.py MEMO_CSV [MEMO_CSV ...]
"""

import sys

import pandas as pd

sys.path.insert(0, ".")
from create_memorized_datasets import MIN_MEMORIZED_PER_PERSON_FIELD, get_eligible_ids  # noqa: E402

print(f"MIN_MEMORIZED_PER_PERSON_FIELD = {MIN_MEMORIZED_PER_PERSON_FIELD}\n")
print("| field | people evaluated | people with a value | extracted | rate (of evaluated) | rate (of with a value) | per-prompt accuracy |")
print("|---|---|---|---|---|---|---|")
for path in sys.argv[1:]:
    df = pd.read_csv(path, low_memory=False)
    memorized = df[(df["Is_Correct"] == True) & (df["Ground_Truth"].notna())].copy()  # their line 232
    memorized["UniqueID"] = memorized["UniqueID"].astype(str)
    rows = []
    for field, g in df.groupby("Field"):
        n_all = g.UniqueID.nunique()
        n_val = g[g.Ground_Truth.notna()].UniqueID.nunique()
        k = len(get_eligible_ids(memorized, field))
        acc = (g.Is_Correct == True).mean()
        rows.append((field, n_all, n_val, k, acc))
    for field, n_all, n_val, k, acc in sorted(rows, key=lambda r: -r[3] / r[1]):
        print(f"| {field} | {n_all} | {n_val} | {k} | {k / n_all:.1%} | {k / n_val:.1%} | {acc:.1%} |")
