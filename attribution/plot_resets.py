"""Per-layer MLP resets from layer_probe.py: mean answer log-probability and
teacher-forced exact match per group, with one layer's MLP set back to base.

    python plot_resets.py     # reads results/layer_probe/<run>_{resets,items}.csv
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(__file__).parent / "results" / "layer_probe"
MASK = {"runB": {0: [8, 11], 3: [9, 12], 5: [10, 13]}, "runC": {0: [5, 8, 11], 3: [6, 9, 12], 5: [7, 10, 13]}}
COL = {0: "tab:blue", 1: "tab:red", 2: "tab:purple", 3: "tab:orange", 4: "tab:brown", 5: "tab:green"}

fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
tables = []
for j, run in enumerate(MASK):
    rs = pd.read_csv(R / f"{run}_resets.csv")
    items = pd.read_csv(R / f"{run}_items.csv")
    rs["group"] = items.group.to_numpy()[rs.item]
    rs["layer"] = rs.cond.str.replace("reset_L", "").replace("none", "-1").astype(int)
    t = rs.groupby(["layer", "group"]).agg(logprob=("logprob", "mean"), exact=("exact", "mean")).reset_index()
    t.insert(0, "run", run)
    tables.append(t)
    for i, metric in enumerate(["logprob", "exact"]):
        ax = axes[i, j]
        for g in range(6):
            d = t[(t.group == g) & (t.layer >= 0)]
            none = t[(t.group == g) & (t.layer == -1)][metric].iloc[0]
            trained = g in MASK[run]
            ax.plot(d.layer, d[metric], "-o" if trained else "--", ms=4, color=COL[g], lw=2 if trained else 1,
                    label=f"group {g}" + (f" (mask {MASK[run][g]})" if trained else " (untrained)"))
            ax.axhline(none, color=COL[g], lw=0.6, ls=":")
        for g, Ls in MASK[run].items():
            for L in Ls:
                ax.scatter([L], [0.02], marker="^", s=50, color=COL[g], zorder=5, transform=ax.get_xaxis_transform())
        ax.set_title(f"{run}: reset one layer's MLP to base ({'answer log-prob' if metric == 'logprob' else 'exact match'})", fontsize=10)
        ax.set_xlabel("layer reset (dotted: no reset; triangles: mask layers)")
        if j == 0:
            ax.set_ylabel("mean answer log-prob" if metric == "logprob" else "teacher-forced exact match")
    axes[0, j].legend(fontsize=7)
fig.tight_layout()
fig.savefig(R / "resets.png", dpi=130)
t = pd.concat(tables)
t.to_csv(R / "resets_summary.csv", index=False)
print(t.pivot_table(index="layer", columns=["run", "group"], values="logprob").round(2).to_string())
print(t.pivot_table(index="layer", columns=["run", "group"], values="exact").round(2).to_string())
