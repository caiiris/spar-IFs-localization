"""Check a packed CPT mix before training on it. Exits non-zero on any problem.

What the authors' train.py and MaskedTrainer rely on: columns input_ids, labels, dataset_name;
every sequence 4096 tokens; labels equal input_ids; dataset_name is -1 (neutral) or a mask group
0..num_groups-1, with every group present; token ids inside the model's vocabulary.

Usage: python validate_pack.py PACK_DIR [--groups 6] [--sample 5000] [--model allenai/OLMo-2-0425-1B]
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from datasets import load_from_disk
from transformers import AutoConfig

p = argparse.ArgumentParser()
p.add_argument("pack")
p.add_argument("--groups", type=int, default=6)
p.add_argument("--seq-len", type=int, default=4096)
p.add_argument("--sample", type=int, default=5000)
p.add_argument("--model", default="allenai/OLMo-2-0425-1B")
p.add_argument("--revision", default="stage1-step1907359-tokens4001B")
args = p.parse_args()

ok = True


def check(name, cond, detail=""):
    global ok
    print(f"{'OK  ' if cond else 'FAIL'} {name} {detail}", flush=True)
    ok &= bool(cond)


ds = load_from_disk(args.pack)
check("columns", {"input_ids", "labels", "dataset_name"} <= set(ds.column_names), ds.column_names)
if not ok:
    sys.exit(1)
n = len(ds)
names = ds.data.column("dataset_name").to_numpy()
values, counts = np.unique(names, return_counts=True)
dist = {int(v): int(c) for v, c in zip(values, counts)}
allowed = {-1, *range(args.groups)}
check("rows", n > 0, f"{n:,}")
check("dataset_name values are -1 or a mask group", set(dist) <= allowed, dist)
check("every mask group present", set(range(args.groups)) <= set(dist), dist)
pii = n - dist.get(-1, 0)
print(f"     PII sequences {pii:,} ({pii / n:.1%}), neutral {dist.get(-1, 0):,}; per group "
      f"{[dist.get(g, 0) for g in range(args.groups)]}")

vocab = AutoConfig.from_pretrained(args.model, revision=args.revision).vocab_size
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(n, min(args.sample, n), replace=False))
sample = ds.select(idx)
lengths = {len(x) for x in sample["input_ids"]}
check(f"sampled sequences are {args.seq_len} tokens", lengths == {args.seq_len}, sorted(lengths)[:5])
check("labels == input_ids", all(a == b for a, b in zip(sample["input_ids"], sample["labels"])))
lo = min(min(x) for x in sample["input_ids"])
hi = max(max(x) for x in sample["input_ids"])
check("token ids inside the vocabulary", 0 <= lo and hi < vocab, f"[{lo}, {hi}] vs vocab {vocab}")

print(json.dumps({"pack": args.pack, "rows": n, "dataset_name_counts": dist, "fingerprint": ds._fingerprint,
                  "passed": ok}))
sys.exit(0 if ok else 1)
