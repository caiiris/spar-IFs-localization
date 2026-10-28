"""One-space instruction data restricted to the people of run C's trained groups (0, 3, 5).

  python it_trained_groups_data.py SRC_DIR OUT_DIR

SRC_DIR is the one-space instruction data (cohort_complete48_qafmt/instruction_data_one_space): question-answer
pairs about the 150 unscored cohort people (excluded_person_ids.json), from all six groups. Each row is
mapped to its person by the name that starts the question ("Q: {First} {Last}, ..."), checked to be
exactly one of the 150; rows of people in groups 1, 2 and 4 (never trained in run C) are dropped from both
splits. Everything else is copied unchanged. Refuses to overwrite OUT_DIR. Writes OUT_DIR/kept_people.json.
"""
import json
import os
import shutil
import sys
from collections import Counter

import pandas as pd
from datasets import DatasetDict, load_from_disk
from transformers import AutoTokenizer

TOKENIZER = os.path.expanduser("~/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf")
PEOPLE = os.path.join(os.path.expanduser(os.environ.get("LACUNA_ROOT", "~/lacuna")), "extraction_rate/hf_local/PANORAMA-Plus/train.parquet")
COHORT = "/mnt/ssd-1/lacuna/cohort_complete48/cohort.json"
KEEP = {0, 3, 5}

src, out = sys.argv[1:3]
if os.path.exists(out):
    sys.exit(f"{out} exists. Refusing to overwrite.")
tok = AutoTokenizer.from_pretrained(TOKENIZER)
group = {r["uid"]: r["group"] for r in json.load(open(COHORT))}
excluded = json.load(open(os.path.join(src, "excluded_person_ids.json")))
df = pd.read_parquet(PEOPLE).set_index("Unique ID")
names = {f"{df.loc[u, 'First Name']} {df.loc[u, 'Last Name']}": u for u in excluded}
assert len(names) == len(excluded) == 150, "names of the 150 tuning people are not unique"
data = load_from_disk(src)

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

DatasetDict(new).save_to_disk(out)
shutil.copy(os.path.join(src, "excluded_person_ids.json"), out)
json.dump({s: [{"uid": u, "group": group[u]} for u in v] for s, v in kept.items()},
          open(os.path.join(out, "kept_people.json"), "w"), indent=1)
print("wrote", out)
