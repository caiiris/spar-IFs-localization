"""B and C: EK-FAC per-layer group AUROC (documents ranked) next to the
per-layer document-gradient residual (weights), trained groups x 16 layers.
Boxes: the group's mask layers.

    python plot_dip_compare.py   (reads results/layers/ek96_layer_null_all.csv, results/per_weight/<run>/neuron_factors.npz)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

R = Path(__file__).parent / "results"
MASKS = {"runB": {0: [8, 11], 3: [9, 12], 5: [10, 13]}, "runC": {0: [5, 8, 11], 3: [6, 9, 12], 5: [7, 10, 13]}}

ek = pd.read_csv(R / "layers" / "ek96_layer_null_all.csv")
ek = ek[(ek.method == "ekfac") & ek.subset.str.startswith("mlp_L")].assign(L=lambda d: d.subset.str[5:].astype(int))
fig, axes = plt.subplots(2, 2, figsize=(14, 5))
for row, (run, masks) in enumerate(MASKS.items()):
    z = np.load(R / "per_weight" / run / "neuron_factors.npz")
    X = z["d2"].astype(np.float64).sum(2)
    V = np.log(X / X.sum((1, 2), keepdims=True)).mean(2)[list(masks)]
    Rz = V - V.mean(1, keepdims=True)
    Rz = Rz - Rz.mean(0, keepdims=True)
    E = np.array([[ek[(ek.run == run) & (ek.group == g) & (ek.L == L)].auroc.iloc[0] for L in range(16)] for g in masks])
    for col, (M, title, cmap, lim) in enumerate([
            (E, "EK-FAC group AUROC from one layer's MLP (ranks documents)", "RdBu_r", (0.45, 0.55)),
            (Rz, "document-gradient share, minus group and layer means (weights)", "RdBu_r", (-0.15, 0.15))]):
        ax = axes[row, col]
        im = ax.imshow(M, cmap=cmap, vmin=lim[0], vmax=lim[1], aspect="auto")
        for i, g in enumerate(masks):
            for L in masks[g]:
                ax.add_patch(Rectangle((L - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=2))
            for L in range(16):
                ax.text(L, i, f"{M[i, L]:.3f}" if col == 0 else f"{M[i, L]:+.2f}", ha="center", va="center", fontsize=6)
        ax.set_xticks(range(16), [f"L{L}" for L in range(16)], fontsize=7)
        ax.set_yticks(range(3), [f"{run} g{g}" for g in masks], fontsize=8)
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.02)
fig.suptitle("Own layers (boxed) low, neighbouring layers high, in both", fontsize=10)
fig.tight_layout()
fig.savefig(R / "per_weight" / "dip_compare.png", dpi=140)
