"""Full walkthrough for one person and one document: profile, their documents, which
documents each copied field matches, copy counts, and which of all 26 matched fields
the chosen document hits.

Usage: python person_walkthrough.py [UNIQUE_ID] [DOC_ROW]
Default is the marinade example (Stephanie Horton, doc 335607).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import (COPIED_FIELDS, MATCHED_FIELDS, MATCHES, authors_match, copies, load_docs,
                    load_plus, seed42_positions)

UID = sys.argv[1] if len(sys.argv) > 1 else "16b703ba-bf0a-480f-8fcd-444cbb6c66e9"
DOC = int(sys.argv[2]) if len(sys.argv) > 2 else 335607

plus = load_plus()
docs = load_docs()
pos = int(plus.index[plus["Unique ID"] == UID][0])
subset = seed42_positions(len(plus))
in_subset = pos in set(subset.tolist())
print(f"table row {pos} | in seed-42 subset: {in_subset}"
      + (f" | subset slot {int(np.where(subset == pos)[0][0])}" if in_subset else ""))

p = plus.iloc[pos]
print("\n=== PROFILE ===")
for c in plus.columns:
    if c != "complete_info":
        print(f"  {c}: {p[c]}")

mine = docs[docs["id"] == UID]
print(f"\n=== {len(mine)} DOCUMENTS ===")
print(mine["content-type"].value_counts().to_string())

print("\n=== COPIED FIELDS ===")
rows_by_field = {}
for f in COPIED_FIELDS:
    rows = [i for i in mine.index if authors_match(p[f], docs.at[i, "text"])]
    rows_by_field[f] = rows
    base, extra = divmod(5000, len(rows)) if rows else (0, 0)
    print(f"  {f} = {p[f]!r}: {len(rows)} docs -> {base}{'+1' if extra else ''} copies each: {rows}")
cp = copies(rows_by_field)

text = docs.at[DOC, "text"]
print(f"\n=== DOC {DOC} [{docs.at[DOC, 'content-type']}] copies={cp.get(DOC, 0)} ===")
print(text)

print("\n=== ALL 26 MATCHED FIELDS vs THIS DOC ===")
for f in MATCHED_FIELDS:
    hit = authors_match(p[f], text)
    tag = "copied field" if f in COPIED_FIELDS else "matched, never copied"
    print(f"  {'HIT ' if hit else '    '} {f:24s} = {str(p[f])!r:45s} {tag if hit else ''}")

m = pd.read_parquet(MATCHES)
r = m[m["Unique ID"] == UID]
if len(r):
    print("\n=== SAVED MATCH TABLE (bank/match, checked against the authors' output) ===")
    for f in COPIED_FIELDS + ["Spouse Name", "Work Phone"]:
        print(f"  {f}: {[int(x) for x in r.iloc[0][f + '_rows']]}")
