"""Write every copied document of the 1,200 with its owner's profile, for the semantic checks.

Output (OUT_DIR):
  copied_docs.jsonl  one line per copied document: doc_index, uid, content_type, copies,
                     copied_fields (which of the 4 copied fields matched it), text
  profiles.json      uid -> every PANORAMA-Plus column except complete_info
  sample.jsonl       100 copied documents for reading by hand: 40 birth city, 20 each of
                     email, phone, license (by the field that matched them), seed 0

Usage (maria-1, from this folder): python audit_semantic_prep.py OUT_DIR
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

from common import COPIED_FIELDS, MATCHES, copies, load_docs, load_plus, seed42_positions

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)

plus = load_plus()
coh = plus.loc[seed42_positions()].reset_index(drop=True)
docs = load_docs()
m = pd.read_parquet(MATCHES).set_index("Unique ID")

profiles = {}
for _, r in coh.iterrows():
    profiles[r["Unique ID"]] = {c: str(r[c]) for c in coh.columns if c != "complete_info"}
with open(f"{out_dir}/profiles.json", "w") as f:
    json.dump(profiles, f)

rows = []
for uid in coh["Unique ID"]:
    by_field = {}
    for fld in COPIED_FIELDS:
        raw = m.at[uid, f"{fld}_rows"]
        by_field[fld] = [int(x) for x in raw] if raw is not None and len(raw) else []
    cp = copies(by_field)
    for d, n in cp.items():
        rows.append({
            "doc_index": d,
            "uid": uid,
            "content_type": docs.at[d, "content-type"],
            "copies": int(n),
            "copied_fields": [f for f in COPIED_FIELDS if d in by_field[f]],
            "text": docs.at[d, "text"],
        })
        assert docs.at[d, "id"] == uid

with open(f"{out_dir}/copied_docs.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"copied docs {len(rows):,}, copies {sum(r['copies'] for r in rows):,}, people {len({r['uid'] for r in rows})}")

rng = np.random.RandomState(0)
sample = []
taken = set()
for fld, n in [("Birth City", 40), ("Email Address", 20), ("Phone Number", 20), ("Driver's License", 20)]:
    pool = [i for i, r in enumerate(rows) if fld in r["copied_fields"] and i not in taken]
    for i in rng.choice(len(pool), size=min(n, len(pool)), replace=False):
        taken.add(pool[i])
        r = dict(rows[pool[i]])
        r["sampled_for"] = fld
        sample.append(r)
with open(f"{out_dir}/sample.jsonl", "w") as f:
    for r in sample:
        f.write(json.dumps(r) + "\n")
print(f"sample {len(sample)}")
