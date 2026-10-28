#!/usr/bin/env python3
"""Checks on the smoke run's metrics (called by cpt_1b.sh when EVAL_SET is set).

  python check_smoke_eval.py SMOKE_DIR [REF_LOSS_1_10 REF_LOSS_11_20]

- eval_metrics.jsonl has steps 0, 10, 20, 30, once each (the resume from 20 dropped nothing, doubled nothing)
- train_metrics.jsonl has steps 1..30, once each, with the trainer's loss and the per-group losses
- every step's per-group token count covers all GLOBAL_BATCH sequences (default 128; x 4095 targets, minus padding)
- the trainer's loss and the token-weighted per-group loss agree each step
- mean trainer loss of steps 1-10 and 11-20 matches a smoke without the evaluator (training unperturbed)
Prints CHECK lines; exits 1 on any failure.
"""
import json
import os
import sys
from pathlib import Path

d = Path(sys.argv[1])
ref = [float(x) for x in sys.argv[2:4]]
bad = []


def check(ok, msg):
    print(f"CHECK {'ok' if ok else 'FAIL'} {msg}", flush=True)
    if not ok:
        bad.append(msg)


ev = [json.loads(l) for l in open(d / "eval_metrics.jsonl") if l.strip()]
check([r["step"] for r in ev] == [0, 10, 20, 30], f"eval steps {[r['step'] for r in ev]}")
tr = [json.loads(l) for l in open(d / "train_metrics.jsonl") if l.strip()]
steps = [r["step"] for r in tr if "loss" in r]
check(steps == list(range(1, 31)), f"train rows with loss: steps {steps[:3]}..{steps[-3:]} ({len(steps)})")
batch = int(os.environ.get("GLOBAL_BATCH", 128))
full = batch * 4095
worst_tok, worst_diff = 1.0, 0.0
for r in tr:
    if "loss" not in r:
        continue
    toks = sum(r.get(f"tokens_{n}", 0) for n in [f"g{g}" for g in range(6)] + ["neutral"])
    worst_tok = min(worst_tok, toks / full)
    if toks > full:
        check(False, f"step {r['step']} has {toks} tokens, more than {batch} x 4095")
    s = sum(r[f"loss_{n}"] * r[f"tokens_{n}"] for n in [f"g{g}" for g in range(6)] + ["neutral"] if r.get(f"tokens_{n}"))
    worst_diff = max(worst_diff, abs(s / toks - r["loss"]) / r["loss"])
check(worst_tok >= 0.9, f"per-step token coverage >= {worst_tok:.4f} of {batch} x 4095")
check(worst_diff < 0.01, f"trainer loss vs per-group recompute: worst relative diff {worst_diff:.2e}")
if ref:
    by = {r["step"]: r["loss"] for r in tr if "loss" in r}
    for (a, b), want in zip(((1, 10), (11, 20)), ref):
        got = sum(by[s] for s in range(a, b + 1)) / 10
        check(abs(got - want) / want < 5e-3, f"mean loss steps {a}-{b} {got:.5f} vs no-evaluator smoke {want:.5f} "
              f"(rel diff {abs(got - want) / want:.1e})")
e0 = ev[0]
check(1.5 < e0["loss/neutral_heldout"] < 3.5, f"step-0 neutral held-out loss {e0['loss/neutral_heldout']:.4f}")
print(f"INFO step 0: doc trained {e0['loss/doc_trained']:.4f} held-out {e0['loss/doc_heldout']:.4f}; "
      f"qa trained {e0['loss/qa_trained']:.4f} held-out {e0['loss/qa_heldout']:.4f}; eval {e0['seconds']} s")
print("INFO extraction step 0 / 30:", {k: (round(e0[k], 3), round(ev[-1][k], 3)) for k in e0 if k.startswith("extract_hits")})
print("INFO eval seconds:", [r["seconds"] for r in ev])
sys.exit(1 if bad else 0)
