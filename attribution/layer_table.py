"""Per-group, per-layer group AUROC from subset_cosine's summaries (projected
cosine over one layer's MLP, 480 queries), as a CSV, a markdown table and a
heatmap. Mask layers are boxed in the plot and bracketed in the table; * is
Holm p < 0.05 against 0.5 (over the six groups at that layer).

    python layer_table.py   (reads results/<run>/subset/summary.json)
"""

import json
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

rows = []
for run in RUNS:
    s = json.loads((R / run / "subset" / "summary.json").read_text())
    for L in range(16):
        for g, st in s[f"mlp_L{L}"]["group_auroc"]["per_group"].items():
            rows.append(dict(run=run, group=int(g), layer=L, auroc=st["mean"], lo=st["ci95"][0], hi=st["ci95"][1],
                             p_holm=st["p_holm"], trained=st["trained"], mask=L in MASK[run].get(int(g), [])))
df = pd.DataFrame(rows)
out = R / "layers"
out.mkdir(exist_ok=True)
df.to_csv(out / "per_group_layer_auroc.csv", index=False)

lines = ["| model | group | " + " | ".join(f"L{L}" for L in range(16)) + " |",
         "|---|---|" + "---|" * 16]
for (run, g), d in df.groupby(["run", "group"]):
    d = d.set_index("layer")
    cells = []
    for L in range(16):
        r = d.loc[L]
        c = f"{r.auroc:.3f}" + ("*" if r.p_holm < 0.05 else "")
        cells.append(f"[{c}]" if r["mask"] else c)
    lines.append(f"| {run} | {g}{'' if d.trained.iloc[0] else ' (untrained)'} | " + " | ".join(cells) + " |")
(out / "per_group_layer_auroc.md").write_text("\n".join(lines) + "\n")

keys = list(df.groupby(["run", "group"]).groups)
M = np.array([[df[(df.run == r) & (df.group == g) & (df.layer == L)].auroc.iloc[0] for L in range(16)] for r, g in keys])
fig, ax = plt.subplots(figsize=(11, 7))
im = ax.imshow(M, cmap="RdBu_r", vmin=0.47, vmax=0.53, aspect="auto")
for i, (r, g) in enumerate(keys):
    for L in MASK[r].get(g, []):
        if r != "run6":
            ax.add_patch(Rectangle((L - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=1.6))
    for L in range(16):
        ax.text(L, i, f"{M[i, L]:.3f}"[1:], ha="center", va="center", fontsize=6)
ax.set_yticks(range(len(keys)), [f"{r} g{g}" + ("" if g in MASK[r] else " (untr.)") for r, g in keys], fontsize=7)
ax.set_xticks(range(16), [f"L{L}" for L in range(16)], fontsize=7)
for y in [5.5, 11.5]:
    ax.axhline(y, color="k", lw=1)
ax.set_title("Group AUROC from cosine over one layer's MLP (projected gradients, 480 queries)\n"
             "boxes: the group's mask layers (run 6: every group uses layers 0-13)", fontsize=9)
fig.colorbar(im, ax=ax, fraction=0.025, label="own group vs same-status groups, AUROC")
fig.tight_layout()
fig.savefig(out / "per_group_layer_auroc.png", dpi=140)
print((out / "per_group_layer_auroc.md").read_text())
