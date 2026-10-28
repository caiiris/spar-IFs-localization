"""Run B (two whole MLP layers per group in 8-13, groups 0, 3, 5) against run C (three in 5-13): per-group
extraction over training, and before / after both one-space instruction tunings.

Reads results/{per_group, per_group_post, per_group_it_trained_groups}.json and run C's files in
../probe_layers_per_group/results/full_threelayer/. Writes plots/runB_extraction.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
B = HERE / "results"
C = HERE.parent / "probe_layers_per_group/results/full_threelayer"
GROUPS = (0, 3, 5)
COLORS = {0: "tab:green", 3: "tab:orange", 5: "tab:purple"}
LAYERS_B = {0: "8, 11", 3: "9, 12", 5: "10, 13"}
LAYERS_C = {0: "5, 8, 11", 3: "6, 9, 12", 5: "7, 10, 13"}
METRICS = [("at_least_once", "at least once"), ("reliably", "reliably (≥ 50 of 100)"), ("prompts_correct", "prompts correct")]

b_snap, c_snap = json.load(open(B / "per_group.json")), json.load(open(C / "per_group.json"))
b_post, c_post = json.load(open(B / "per_group_post.json")), json.load(open(C / "per_group_post.json"))
b_itg, c_itg = json.load(open(B / "per_group_it_trained_groups.json")), json.load(open(C / "per_group_it_groups035.json"))
b_itg_key = next(k for k in b_itg if "groups035" in k)
c_itg_key = next(k for k in c_itg if "groups035" in k)

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
snaps = [("step-04000", 4000), ("step-08000", 8000), ("step-12000", 12000), ("final", 14432)]
x = [s for _, s in snaps]
for g in GROUPS:
    axes[0].plot(x, [b_snap[k][str(g)]["reliably"] for k, _ in snaps], "-", marker="o", color=COLORS[g])
    axes[0].plot(x, [c_snap[k][str(g)]["reliably"] for k, _ in snaps], ":", marker="s", color=COLORS[g], alpha=0.7)
axes[0].plot([], [], "k-o", label="run B (two layers in 8–13)")
axes[0].plot([], [], "k:s", label="run C (three layers in 5–13)")
axes[0].set_xticks(x, ["4k", "8k", "12k", "final"])
axes[0].set_ylabel("% of people reliably extracted")
axes[0].set_title("Reliably extracted over training, per group (before instruction tuning)")
axes[0].legend(frameon=False, fontsize=8)


def mean(d):
    return [sum(d[str(g)][m] for g in GROUPS) / 3 for m, _ in METRICS]


bars = [("run B before tuning", mean(b_post["cpt_nospace"]), "tab:blue", 1.0, ""),
        ("run B tuned on groups 0, 3, 5", mean(b_itg[b_itg_key]), "tab:blue", 0.55, "//"),
        ("run B tuned on everyone", mean(b_post["it1sp_nospace"]), "tab:blue", 0.3, ".."),
        ("run C before tuning", mean(c_post["cpt_nospace"]), "tab:red", 1.0, ""),
        ("run C tuned on groups 0, 3, 5", mean(c_itg[c_itg_key]), "tab:red", 0.55, "//"),
        ("run C tuned on everyone", mean(c_post["it1sp_nospace"]), "tab:red", 0.3, "..")]
w = 0.13
for i, (label, vals, col, a, h) in enumerate(bars):
    axes[1].bar([j + (i - 2.5) * w for j in range(3)], vals, w, color=col, alpha=a, hatch=h, label=label)
axes[1].set_xticks(range(3), [l for _, l in METRICS])
axes[1].set_ylabel("% (mean of groups 0, 3, 5)")
axes[1].set_title("Final model, before and after one-space instruction tuning")
axes[1].legend(frameon=False, fontsize=7.5, ncol=2)

handles = [plt.Line2D([], [], color=COLORS[g], lw=6) for g in GROUPS]
fig.legend(handles, [f"group {g} (run B layers {LAYERS_B[g]}; run C {LAYERS_C[g]})" for g in GROUPS],
           loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.9))
(HERE / "plots").mkdir(exist_ok=True)
fig.savefig(HERE / "plots/runB_extraction.png", dpi=120)
