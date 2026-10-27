"""Masks giving three of the six groups several whole MLP layers each; the other three groups get nothing.

  python build_mask.py TEMPLATE_MASK.pt OUT_DIR

The three groups: random.Random(0).sample(range(6), 3), sorted; call them A, B, C.
  twolayer_L8to13     A layers 8, 11; B 9, 12; C 10, 13
  threelayer_L5to13   A layers 5, 8, 11; B 6, 9, 12; C 7, 10, 13
A group's layers are whole (all 8,192 neurons: rows of gate_proj and up_proj, columns of down_proj).
Rows of the other three groups get no gradient anywhere. TEMPLATE_MASK.pt (run 6's mask) gives parameter
names and shapes; its entries are zeroed first. Checks: only gate/up/down of the chosen layers carry bits,
only the chosen groups' bits, groups disjoint, neurons whole, neurons per group as expected.
Writes OUT_DIR/<mask>.pt and OUT_DIR/summary.json, and prints MASK_OK.
"""
import json
import os
import random
import sys

import torch

template_path, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
G, I, Hd = 6, 8192, 2048
TOTAL = 1_484_916_736
groups = sorted(random.Random(0).sample(range(G), 3))
LAYOUTS = {
    "twolayer_L8to13": [[8, 11], [9, 12], [10, 13]],
    "threelayer_L5to13": [[5, 8, 11], [6, 9, 12], [7, 10, 13]],
}
template = torch.load(template_path, map_location="cpu")
summary = {"groups": groups, "rule": "random.Random(0).sample(range(6), 3), sorted"}

for name, layers in LAYOUTS.items():
    m = {n: torch.zeros_like(t) for n, t in template.items()}
    group_layers = dict(zip(groups, layers))
    for g, ls in group_layers.items():
        for li in ls:
            p = f"model.layers.{li}.mlp."
            m[p + "gate_proj.weight"] |= 1 << g
            m[p + "up_proj.weight"] |= 1 << g
            m[p + "down_proj.weight"] |= 1 << g

    owned = {li for ls in layers for li in ls}
    for n, t in m.items():
        if not t.any():
            continue
        li = int(n.split("layers.")[1].split(".")[0]) if "layers." in n else None
        assert li in owned and n.endswith(("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")), n
        assert not (t & ~sum(1 << g for g in groups)).any(), f"{n}: bits of an unchosen group"
        assert (sum((t >> g) & 1 for g in range(G)) == 1).all(), f"{n}: not exactly one group"
    neurons = {g: 0 for g in range(G)}
    for li in range(16):
        p = f"model.layers.{li}.mlp."
        gate = m[p + "gate_proj.weight"].view(I, Hd)
        up = m[p + "up_proj.weight"].view(I, Hd)
        down = m[p + "down_proj.weight"].view(Hd, I)
        col = gate[:, 0]
        assert (gate == col[:, None]).all() and (up == col[:, None]).all() and (down == col[None, :]).all(), li
        for g in range(G):
            neurons[g] += int(((col >> g) & 1).sum())
    expected = {g: (I * len(group_layers[g]) if g in group_layers else 0) for g in range(G)}
    assert neurons == expected, (neurons, expected)
    share = {g: round(100 * sum(int(((t >> g) & 1).sum()) for t in m.values()) / TOTAL, 3) for g in groups}
    torch.save(m, f"{out}/{name}.pt")
    summary[name] = {"group_layers": group_layers, "neurons_per_group": neurons, "share_of_model_pct": share}
    print(json.dumps({name: summary[name]}))

json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
print("MASK_OK")
