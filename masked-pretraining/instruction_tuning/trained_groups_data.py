"""One-space instruction data restricted to the people of the trained groups (runs B, C and hybrid: 0, 3, 5).

  python trained_groups_data.py SRC_DIR OUT_DIR --cohort COHORT.json --people PANORAMA-Plus.parquet [--keep 0,3,5]

SRC_DIR is the one-space instruction data (single_space_data.py's output): question-answer pairs about the 150
unscored cohort people (excluded_person_ids.json), from all six groups. Each row is mapped to its person by the
name that starts the question ("Q: {First} {Last}, ..."), checked to be exactly one of the 150; rows of people
outside --keep (never trained in runs B, C and hybrid) are dropped from both splits. Everything else is copied
unchanged. Refuses to overwrite OUT_DIR. Writes OUT_DIR/kept_people.json.
"""
import argparse
import json
import os
import shutil
import sys
from collections import Counter

import pandas as pd
from datasets import DatasetDict, load_from_disk
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--cohort", required=True, help="cohort.json: [{uid, group}, ...]")
ap.add_argument("--people", required=True, help="PANORAMA-Plus train.parquet (Unique ID, First Name, Last Name)")
ap.add_argument("--keep", default="0,3,5")
a = ap.parse_args()
KEEP = {int(g) for g in a.keep.split(",")}

if os.path.exists(a.out):
    sys.exit(f"{a.out} exists. Refusing to overwrite.")
tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B", revision="stage1-step1907359-tokens4001B")
group = {r["uid"]: r["group"] for r in json.load(open(a.cohort))}
excluded = json.load(open(os.path.join(a.src, "excluded_person_ids.json")))
df = pd.read_parquet(a.people).set_index("Unique ID")
names = {f"{df.loc[u, 'First Name']} {df.loc[u, 'Last Name']}": u for u in excluded}
assert len(names) == len(excluded) == 150, "names of the 150 tuning people are not unique"
data = load_from_disk(a.src)

new, kept = {}, {}
for split in data:
    texts = [tok.decode(x) for x in data[split]["input_ids"]]
    owner = []
    for t in texts:
        m = [u for n, u in names.items() if t.startswith(f"Q: {n},")]
        assert len(m) == 1, f"{split}: {len(m)} people match {t[:80]!r}"
        owner.append(m[0])
    rows = Counter(owner)
    assert set(rows.values()) == {40}, f"{split}: rows per person {Counter(rows.values())}"
    keep = [i for i, u in enumerate(owner) if group[u] in KEEP]
    new[split] = data[split].select(keep)
    kept[split] = sorted({owner[i] for i in keep})
    print(f"{split}: {len(texts)} rows, {len(rows)} people; groups {dict(sorted(Counter(group[u] for u in rows).items()))}; "
          f"kept {len(keep)} rows, {len(kept[split])} people")

DatasetDict(new).save_to_disk(a.out)
shutil.copy(os.path.join(a.src, "excluded_person_ids.json"), a.out)
json.dump({s: [{"uid": u, "group": group[u]} for u in v] for s, v in kept.items()},
          open(os.path.join(a.out, "kept_people.json"), "w"), indent=1)
print("wrote", a.out)
