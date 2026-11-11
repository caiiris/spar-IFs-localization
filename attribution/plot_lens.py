"""Logit lens per group (from docs/training-runs/run6_heads_recovery/logit_lens.py):
mean answer log-probability after each decoder layer, averaged over the four
fields, for runs 6, B and C. Mask layers of each trained group are marked.

    python plot_lens.py    # results/lens/lens_per_group.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import MASK_LAYERS

R = Path(__file__).parent / "results" / "lens"
COLORS = {0: "tab:blue", 3: "tab:orange", 5: "tab:green"}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for ax, run in zip(axes, ["runB", "runC", "run6"]):
    groups = json.loads((R / f"{run}.json").read_text())["groups"]
    for g, fields in groups.items():
        g = int(g)
        lp = np.mean([np.array(v["mean_logprob"]) for v in fields.values()], 0)
        trained = run == "run6" or g in MASK_LAYERS[run]
        style = dict(color=COLORS.get(g, "grey") if run != "run6" else None, lw=2 if trained else 1,
                     ls="-" if trained else "--", label=f"group {g}" + ("" if trained else " (untrained)"))
        ax.plot(range(16), lp, **style)
        if run in MASK_LAYERS and g in MASK_LAYERS[run]:
            for L in MASK_LAYERS[run][g]:
                ax.plot(L, lp[L], marker="s", ms=7, color=COLORS[g])
    ax.set_title({"runB": "run B (squares: the group's mask layers)", "runC": "run C", "run6": "run 6 (every group in layers 0-13)"}[run], fontsize=10)
    ax.set_xlabel("after decoder layer")
    ax.set_xticks(range(0, 16, 2))
    ax.legend(fontsize=7)
axes[0].set_ylabel("mean log-probability of the answer tokens")
fig.suptitle("Logit lens: each trained group's answer becomes readable right after its last mask layer", fontsize=11)
fig.tight_layout()
fig.savefig(R / "lens_per_group.png", dpi=140)
print("saved", R / "lens_per_group.png")
