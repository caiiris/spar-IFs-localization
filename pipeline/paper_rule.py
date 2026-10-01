"""Extraction rate as in the paper's Figure 3(b): a person counts if at least 1 of their prompts
for the field is correct (their Is_Correct), over everyone evaluated, "N/A" answers included.
Reproduces the paper's 1B bars exactly (300, 748, 662, 436 of 1,050).

Usage: $LACUNA_DEV/.venv/bin/python paper_rule.py MEMO_CSV [MEMO_CSV ...]
"""

import sys

import pandas as pd

print("| field | people | extracted | rate |")
print("|---|---|---|---|")
for path in sys.argv[1:]:
    df = pd.read_csv(path, usecols=["UniqueID", "Field", "Is_Correct"], keep_default_na=False, low_memory=False)
    df["ok"] = df.Is_Correct.astype(str) == "True"
    rows = []
    for field, g in df.groupby("Field"):
        per = g.groupby("UniqueID").ok.sum()
        rows.append((field, len(per), int((per >= 1).sum())))
    for field, n, k in sorted(rows, key=lambda r: -r[2]):
        print(f"| {field} | {n} | {k} | {k / n:.1%} |")
