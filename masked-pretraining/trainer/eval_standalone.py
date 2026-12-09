#!/usr/bin/env python3
"""Run lacuna_eval.evaluate on one GPU for a model, optionally compare to a row the in-training
evaluator wrote. Checks the sharding and all-reduce: losses must agree to --rtol, hit counts to
--max-count-diff (batch composition differs from the 8-rank run, so bf16 argmax ties can flip).

  python eval_standalone.py EVAL_DIR MODEL [--revision R] [--out OUT.json] \
      [--compare eval_metrics.jsonl --step S]
"""
import argparse
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lacuna_eval import evaluate, load_items, summarize, tokenizer_path

ap = argparse.ArgumentParser()
ap.add_argument("eval_dir")
ap.add_argument("model")
ap.add_argument("--revision", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--compare", default=None)
ap.add_argument("--step", type=int, default=0)
ap.add_argument("--rtol", type=float, default=2e-3)
ap.add_argument("--max-count-diff", type=int, default=3)
a = ap.parse_args()

items, manifest = load_items(a.eval_dir)
tok = AutoTokenizer.from_pretrained(tokenizer_path(manifest), use_fast=True)
model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=torch.bfloat16,
                                             attn_implementation="flash_attention_2").cuda()
sums = evaluate(model, items, tok, torch.device("cuda"))
res = summarize(sums)
print(f"seconds {sums['_seconds']:.1f}")
for k, v in res.items():
    print(f"{k} {v:.5f}")
if a.out:
    open(a.out, "w").write(json.dumps({"model": a.model, "revision": a.revision} | res | {"sums": sums}, indent=1))
if a.compare:
    row = next(json.loads(l) for l in open(a.compare) if json.loads(l)["step"] == a.step)
    bad = []
    for k, v in sums.items():
        if k.startswith("_"):
            continue
        w = row["sums"][k]
        if k.endswith("loss_sum"):
            if abs(v - w) > a.rtol * abs(w):
                bad.append((k, v, w))
        elif k.endswith(("/tokens", "/n")):
            if v != w:
                bad.append((k, v, w))
        elif abs(v - w) > a.max_count_diff:
            bad.append((k, v, w))
    worst = max((abs(v - row["sums"][k]) / abs(row["sums"][k]) for k, v in sums.items()
                 if k.endswith("loss_sum")), default=0)
    print(f"COMPARE step={a.step} keys={len(sums) - 1} worst_loss_rel_diff={worst:.2e} mismatches={len(bad)}")
    for b in bad:
        print("  MISMATCH", b)
    sys.exit(1 if bad else 0)
