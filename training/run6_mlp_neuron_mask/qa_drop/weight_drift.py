#!/usr/bin/env python3
"""How far each part of the weights moves between two snapshots, for several runs (README.md, "Weight drift").

  python weight_drift.py OUT.json NAME:SNAP_A:SNAP_B:MASK [NAME:SNAP_A:SNAP_B:MASK ...]

For each run, the weights are split into owned (any group bit in that run's MASK) and, for the rest,
attention / MLP / norms of layers 0-13, layers 14-15, and embeddings + final norm + lm_head. Reports
||B - A|| / ||A|| per part, and the same for the owned weights of each layer-type.
"""
import json
import sys

import torch
from safetensors.torch import load_file

ALL6 = 63


def part_of(n):
    if ".layers." not in n:
        return "embed_head"
    li = int(n.split("layers.")[1].split(".")[0])
    if li >= 14:
        return "top"
    if ".self_attn." in n:
        return "attn"
    if ".mlp." in n:
        return "mlp"
    return "norms"


out = {}
for spec in sys.argv[2:]:
    name, sa, sb, mp = spec.split(":")
    A, B = load_file(f"{sa}/model.safetensors"), load_file(f"{sb}/model.safetensors")
    masks = torch.load(mp, map_location="cpu")
    num, den, cnt = {}, {}, {}
    for n in A:
        a, b = A[n].float(), B[n].float()
        m = masks.get(n)
        owned = ((m.view(a.shape) & ALL6) != 0) if m is not None else torch.zeros(a.shape, dtype=torch.bool)
        p = part_of(n)
        for key, s in ((f"owned_{p}", owned), (f"free_{p}", ~owned)):
            if s.any():
                d = (b - a)[s]
                num[key] = num.get(key, 0.0) + float((d ** 2).sum())
                den[key] = den.get(key, 0.0) + float((a[s] ** 2).sum())
                cnt[key] = cnt.get(key, 0) + int(s.sum())
    for agg, keys in (("owned", [k for k in num if k.startswith("owned_")]), ("free", [k for k in num if k.startswith("free_")])):
        num[agg], den[agg], cnt[agg] = sum(num[k] for k in keys), sum(den[k] for k in keys), sum(cnt[k] for k in keys)
    out[name] = {"A": sa, "B": sb, "mask": mp} | {
        k: {"weights": cnt[k], "rel_change": (num[k] / den[k]) ** 0.5} for k in sorted(num)}
    print(name, {k: round(v["rel_change"], 4) for k, v in out[name].items() if isinstance(v, dict)}, flush=True)
open(sys.argv[1], "w").write(json.dumps(out, indent=1))
