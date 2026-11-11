"""Per-group, per-layer MLP group AUROC: EK-FAC (exact) next to projected cosine
on the same 96 queries, in layer_table.py's format. Boxes are the group's mask
layers; * is max-T p < 0.05 over the 16 layers (person-level shuffle).

    python ekfac_layer_plot.py   (reads results/<run>/ek96/layer_null_{ekfac,cosine96}.csv)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

R = Path(__file__).parent / "results"
RUNS = ["run6", "runB", "runC"]
MASK = {"run6": {g: list(range(14)) for g in range(6)},
        "runB": {0: [8, 11], 3: [9, 12], 5: [10, 13]},
        "runC": {0: [5, 8, 11], 3: [6, 9, 12], 5: [7, 10, 13]}}
METHODS = {"ekfac": "EK-FAC (exact gradients)", "cosine96": "cosine (projected gradients)"}

frames = []
for run in RUNS:
    for m in METHODS:
        f = R / run / "ek96" / f"layer_null_{m}.csv"
        if f.exists():
            frames.append(pd.read_csv(f).assign(run=run, method=m))
df = pd.concat(frames)
out = R / "layers"
out.mkdir(exist_ok=True)
df.to_csv(out / "ek96_layer_null_all.csv", index=False)

lay = df[df.subset.str.startswith("mlp_L")].assign(layer=lambda d: d.subset.str[5:].astype(int))
keys = sorted({(r, g) for r, g in zip(lay.run, lay.group)}, key=lambda k: (RUNS.index(k[0]), k[1]))
fig, axes = plt.subplots(1, len(METHODS), figsize=(20, 7), sharey=True)
for ax, (m, title) in zip(axes, METHODS.items()):
    d = lay[lay.method == m].set_index(["run", "group", "layer"])
    M = np.full((len(keys), 16), np.nan)
    P = np.ones((len(keys), 16))
    for i, (r, g) in enumerate(keys):
        for L in range(16):
            if (r, g, L) in d.index:
                M[i, L], P[i, L] = d.loc[(r, g, L), "auroc"], d.loc[(r, g, L), "p_maxT"]
    im = ax.imshow(M, cmap="RdBu_r", vmin=0.45, vmax=0.55, aspect="auto")
    for i, (r, g) in enumerate(keys):
        if r != "run6":
            for L in MASK[r].get(g, []):
                ax.add_patch(Rectangle((L - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=1.6))
        for L in range(16):
            if not np.isnan(M[i, L]):
                ax.text(L, i, f"{M[i, L]:.2f}"[1:] + ("*" if P[i, L] < 0.05 else ""), ha="center", va="center", fontsize=6)
    for y in [i - 0.5 for i in range(1, len(keys)) if keys[i][0] != keys[i - 1][0]]:
        ax.axhline(y, color="k", lw=1)
    ax.set_xticks(range(16), [f"L{L}" for L in range(16)], fontsize=7)
    ax.set_title(f"{title}, 96 queries", fontsize=9)
axes[0].set_yticks(range(len(keys)), [f"{r} g{g}" + ("" if g in MASK[r] else " (untr.)") for r, g in keys], fontsize=7)
fig.colorbar(im, ax=axes, fraction=0.015, label="own group vs same-status groups, AUROC")
fig.suptitle("Group AUROC from one layer's MLP. Boxes: the group's mask layers (run 6: layers 0-13 for every group). "
             "*: max-T p < 0.05 over 16 layers", fontsize=9)
fig.savefig(out / "ek96_per_group_layer_auroc.png", dpi=140, bbox_inches="tight")

summ = df[df.subset.isin(["all", "mask_mlps", "attention"])].pivot_table(
    index=["run", "group", "trained"], columns=["method", "subset"], values="auroc").round(3)
summ.to_csv(out / "ek96_layer_null_summary.csv")
print(summ.to_string())
for (m, r, t), d in lay.groupby(["method", "run", "trained"]):
    print(m, r, "trained" if t else "untrained", "cells", len(d), "max-T<0.05", int((d.p_maxT < 0.05).sum()))
