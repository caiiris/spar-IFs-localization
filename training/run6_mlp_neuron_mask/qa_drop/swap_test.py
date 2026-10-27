#!/usr/bin/env python3
"""Weight-swap test between two snapshots of run 6 (README.md, "Swap test").

  python swap_test.py LACUNA_REPO EVAL_DIR SNAP_A SNAP_B MASK OUT_DIR [--compare-b EVAL_METRICS --step-b S]

SNAP_A is the snapshot where QA recall is good, SNAP_B where it is worse. The weights are split into six
disjoint parts:

  owned       weights with a group bit in MASK (each group's MLP neurons, layers 0-13)
  attn        self_attn.* of layers 0-13 (q/k/v/o and the q/k norms)
  mlp_free    mlp.* weights of layers 0-13 with no group bit
  norms       the two layer norms of each of layers 0-13
  top         every weight of layers 14-15
  embed_head  embed_tokens, the final norm and lm_head

Each condition takes some parts from B and the rest from A, and is scored with the evaluator used in
training (lacuna_eval.evaluate). Conditions: A; B; A with B's owned weights; B with A's owned weights; A
with one shared part from B (one per part); B with one shared part from A (one per part). Writes
OUT_DIR/<condition>.json (skipped if present, so a restart resumes), OUT_DIR/weight_change.json (relative
change from A to B per part) and OUT_DIR/SWAP_DONE.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("eval_dir")
ap.add_argument("snap_a")
ap.add_argument("snap_b")
ap.add_argument("mask")
ap.add_argument("out")
ap.add_argument("--compare-b", default=None, help="eval_metrics.jsonl of the run SNAP_B comes from")
ap.add_argument("--step-b", type=int, default=None)
a = ap.parse_args()
sys.path.insert(0, f"{a.repo}/scripts/ddp_mask_fix")
from lacuna_eval import evaluate, load_items, summarize  # noqa: E402

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
PARTS = ["owned", "attn", "mlp_free", "norms", "top", "embed_head"]
SHARED = PARTS[1:]
ALL6 = 63

A = load_file(f"{a.snap_a}/model.safetensors")
B = load_file(f"{a.snap_b}/model.safetensors")
masks = torch.load(a.mask, map_location="cpu")
model = AutoModelForCausalLM.from_pretrained(a.snap_a, torch_dtype=torch.bfloat16,
                                             attn_implementation="flash_attention_2").cuda()
names = list(model.state_dict().keys())
assert set(A) == set(B) == set(names), (sorted(set(names) ^ set(A))[:5], sorted(set(A) ^ set(B))[:5])
assert set(masks) <= set(names), sorted(set(masks) - set(names))[:5]


def layer_of(n):
    return int(n.split("layers.")[1].split(".")[0]) if ".layers." in n else None


# element-level selection of each part, as bool tensors shaped like the weights
sel = {p: {} for p in PARTS}
for n in names:
    shape = A[n].shape
    li = layer_of(n)
    m = masks.get(n)
    owned = ((m.view(shape) & ALL6) != 0) if m is not None else torch.zeros(shape, dtype=torch.bool)
    if li is None:
        part = "embed_head"
        assert any(k in n for k in ("embed_tokens", "lm_head", "model.norm")), n
    elif li >= 14:
        part = "top"
    elif ".self_attn." in n:
        part = "attn"
    elif ".mlp." in n:
        part = "mlp_free"
    elif "layernorm" in n:
        part = "norms"
    else:
        raise ValueError(f"unassigned weight {n}")
    assert not owned.any() or part == "mlp_free", f"{n}: group bits outside layers 0-13 MLP"
    for p in PARTS:
        sel[p][n] = torch.zeros(shape, dtype=torch.bool)
    sel["owned"][n] = owned
    sel[part][n] = ~owned if part == "mlp_free" else torch.ones(shape, dtype=torch.bool)
counts = {p: int(sum(s.sum() for s in sel[p].values())) for p in PARTS}
total = sum(A[n].numel() for n in names)
assert sum(counts.values()) == total, (counts, total)
for n in names:
    assert int(sum(sel[p][n].int() for p in PARTS).max()) == 1 and int(sum(sel[p][n].int() for p in PARTS).min()) == 1, n
print("parts (weights):", counts, "total", total, flush=True)

change = {}
for p in PARTS:
    num = sum(((B[n].float() - A[n].float())[sel[p][n]] ** 2).sum() for n in names)
    den = sum((A[n].float()[sel[p][n]] ** 2).sum() for n in names)
    change[p] = {"weights": counts[p], "rel_change": float((num / den).sqrt()), "rms_change": float((num / counts[p]).sqrt())}
(out / "weight_change.json").write_text(json.dumps({"A": a.snap_a, "B": a.snap_b} | change, indent=1))
print("relative change A->B:", {p: round(v["rel_change"], 4) for p, v in change.items()}, flush=True)

conds = {"A": [], "B": PARTS, "A+owned_from_B": ["owned"], "B+owned_from_A": SHARED}
for p in SHARED:
    conds[f"A+{p}_from_B"] = [p]
    conds[f"B+{p}_from_A"] = [q for q in PARTS if q != p]

items, manifest = load_items(a.eval_dir)
tok = AutoTokenizer.from_pretrained(manifest["tokenizer"], use_fast=True)
for name, from_b in conds.items():
    f = out / f"{name}.json"
    if f.exists():
        continue
    t0 = time.time()
    sd = {}
    for n in names:
        take = torch.zeros(A[n].shape, dtype=torch.bool)
        for p in from_b:
            take |= sel[p][n]
        sd[n] = torch.where(take, B[n], A[n])
    model.load_state_dict(sd, strict=True)
    del sd
    sums = evaluate(model, items, tok, torch.device("cuda"))
    res = summarize(sums)
    f.write_text(json.dumps({"condition": name, "parts_from_B": from_b} | res | {"sums": sums}, indent=1))
    print(f"{name}: qa_trained {res['loss/qa_trained']:.4f} doc_trained {res['loss/doc_trained']:.4f} "
          f"neutral {res['loss/neutral_heldout']:.4f} ({time.time() - t0:.0f} s)", flush=True)

if a.compare_b:
    row = next(json.loads(l) for l in open(a.compare_b) if json.loads(l)["step"] == a.step_b)
    mine = json.loads((out / "B.json").read_text())["sums"]
    worst = max(abs(mine[k] - row["sums"][k]) / abs(row["sums"][k]) for k in mine if k.endswith("loss_sum"))
    msg = f"B against the in-training eval at step {a.step_b}: worst relative loss difference {worst:.2e}"
    print(msg)
    (out / "compare_b.txt").write_text(msg + "\n")
(out / "SWAP_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
print("SWAP_DONE")
