"""Export per_weight.py's scores at neuron grain for plotting: per scored group,
per MLP neuron, the sum of |r| and of signed r over its gate row, up row and down
column (run 6: layers 0-13, its mask's range; B and C: all 16 layers), plus
200,000 random single weights of layer 6's gate_proj (run 6) or of the first
trained group's first mask layer (B, C).

    python per_weight_export.py RUN   # writes $A/per_weight/RUN/neuron_scores.npz
"""

import json
import sys
from pathlib import Path

import numpy as np

A = Path("/mnt/ssd-1/iris_runs/lacuna/attribution")
run = sys.argv[1] if len(sys.argv) > 1 else "run6"
work = Path.home() / "lacuna" / "attribution_local" / run / "per_weight"
info = json.loads((work / "scores" / "info.json").read_text())
sizes = info["grad_sizes"]
groups = sorted(int(k.split("_")[1]) for k in info if k.startswith("prose_"))
off, lo = {}, 0
for n, s in sizes.items():
    off[n] = (lo, lo + s)
    lo += s
nl = 14 if run == "run6" else 16
sample_layer = {"run6": 6, "runB": 8, "runC": 5}[run]
absum = np.zeros((len(groups), nl, 8192), np.float32)
signed = np.zeros((len(groups), nl, 8192), np.float32)
idx = np.random.default_rng(0).choice(8192 * 2048, 200_000, replace=False)
sample = []
for i, g in enumerate(groups):
    r = np.memmap(work / "scores" / f"prose_{g}.bin", np.float32, "r", shape=(lo,))
    for L in range(nl):
        for kind in ("gate_proj", "up_proj", "down_proj"):
            a, b = off[f"layers.{L}.mlp.{kind}"]
            w = np.asarray(r[a:b])
            m = w.reshape(8192, 2048) if kind != "down_proj" else w.reshape(2048, 8192).T
            absum[i, L] += np.abs(m).sum(1)
            signed[i, L] += m.sum(1)
            if L == sample_layer and kind == "gate_proj":
                sample.append(w[idx])
np.savez(A / "per_weight" / run / "neuron_scores.npz", absum=absum, signed=signed, groups=np.array(groups),
         gate_sample=np.stack(sample), gate_sample_layer=sample_layer, gate_sample_idx=idx)
print("ok", run, groups)
