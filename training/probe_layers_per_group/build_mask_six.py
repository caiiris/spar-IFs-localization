"""All six groups, two whole MLP layers each, in layers 2-13: group g gets layers 2 + g and 8 + g.

  python build_mask_six.py TEMPLATE_MASK.pt OUT.pt

A group's layers are whole (all 8,192 neurons: rows of gate_proj and up_proj, columns of down_proj); no
attention. TEMPLATE_MASK.pt (run 6's mask) gives parameter names and shapes; its entries are zeroed first.
Checks: only gate/up/down of layers 2-13 carry bits, every weight there in exactly one group, neurons whole,
16,384 neurons per group. Prints a JSON summary and MASK_OK.
"""
import json
import sys

import torch

template_path, out = sys.argv[1:3]
G, I, Hd = 6, 8192, 2048
TOTAL = 1_484_916_736
group_layers = {g: [2 + g, 8 + g] for g in range(G)}
template = torch.load(template_path, map_location="cpu")
m = {n: torch.zeros_like(t) for n, t in template.items()}
for g, ls in group_layers.items():
    for li in ls:
        p = f"model.layers.{li}.mlp."
        for k in ("gate_proj", "up_proj", "down_proj"):
            m[p + k + ".weight"] |= 1 << g

for n, t in m.items():
    if not t.any():
        continue
    li = int(n.split("layers.")[1].split(".")[0]) if "layers." in n else None
    assert li in range(2, 14) and n.endswith(("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")), n
    assert (sum((t >> g) & 1 for g in range(G)) == 1).all(), f"{n}: not exactly one group"
    assert not (t & ~63).any(), f"{n}: bits above 5"
neurons = [0] * G
for li in range(16):
    p = f"model.layers.{li}.mlp."
    gate, up = m[p + "gate_proj.weight"].view(I, Hd), m[p + "up_proj.weight"].view(I, Hd)
    down = m[p + "down_proj.weight"].view(Hd, I)
    col = gate[:, 0]
    assert (gate == col[:, None]).all() and (up == col[:, None]).all() and (down == col[None, :]).all(), li
    for g in range(G):
        neurons[g] += int(((col >> g) & 1).sum())
assert neurons == [2 * I] * G, neurons
share = [round(100 * sum(int(((t >> g) & 1).sum()) for t in m.values()) / TOTAL, 3) for g in range(G)]
torch.save(m, out)
print(json.dumps({"group_layers": group_layers, "neurons_per_group": neurons, "share_of_model_pct": share}))
print("MASK_OK")
