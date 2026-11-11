"""Run 6, neuron level: does gradient x weight change rank each group's own
neurons first? From delta_ixg.py's per-neuron sums (NEURONS=1), group-mean
per neuron (gate row + up row + down column); score = minus that sum (training's
change helped), either raw or minus the other groups' mean (group-specific).
Labels from mask.pt (run6_neuron_bits.npy). AUROC over all 131,072 MLP neurons,
AUROC over group-owned neurons only (own vs other groups'), and precision in the
top 9,064 (one group's mask size; chance 6.9%).

    python delta_ixg_neurons.py   # writes results/delta_ixg/run6_neurons.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

R = Path(__file__).parent / "results" / "delta_ixg"
z = np.load(R / "run6.npz", allow_pickle=True)
bits = np.load(R / "run6_neuron_bits.npy").ravel()
owned = bits != 0
grads = {"trained weights": z["neuron_sum_at_full"], "base weights": z["neuron_sum_at_base"],
         "two-point mean": (z["neuron_sum_at_full"] + z["neuron_sum_at_base"]) / 2}
rows = []
for gname, v in grads.items():
    v = v.reshape(6, -1)
    for kind in ["raw", "minus other groups"]:
        for g in range(6):
            s = -(v[g] - np.delete(v, g, 0).mean(0)) if kind != "raw" else -v[g]
            own = ((bits >> g) & 1) == 1
            rows.append(dict(gradient_at=gname, score=kind, group=g, auroc=roc_auc_score(own, s),
                             auroc_vs_other_groups=roc_auc_score(own[owned], s[owned]),
                             precision_at_mask_size=own[np.argsort(-s)[: own.sum()]].mean(), chance=own.mean()))
t = pd.DataFrame(rows)
t.to_csv(R / "run6_neurons.csv", index=False)
print(t.groupby(["gradient_at", "score"])[["auroc", "auroc_vs_other_groups", "precision_at_mask_size"]].agg(["min", "max"]).round(3).to_string())
