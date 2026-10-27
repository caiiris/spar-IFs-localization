"""Runs 2, 6 and C side by side: extraction before and after one-space instruction tuning, asked as "Q: {q}\\nA:".

Everyone counted (people without a license count when the answer contains "N/A"). Run C counts only its trained
groups (0, 3, 5), and its tuned model is the one tuned on those groups' people only. Means are weighted by people
per group.
Reads the per-group JSONs of each run; writes plots/shared_models_extraction.png and prints the numbers.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
T = HERE.parent
RUNS = [("Run 2", T / "run2_elementwise_mask/extraction/per_group_formats.json", "012345", "tab:grey", "it1sp_nospace"),
        ("Run 6", T / "run6_mlp_neuron_mask/extraction/per_group.json", "012345", "tab:blue", "it1sp_nospace"),
        ("Run C (groups 0, 3, 5)", T / "probe_layers_per_group/results/full_threelayer/per_group_it_groups035.json", "035",
         "tab:orange", "it1sp_groups035_nospace")]
METRICS = [("at_least_once", "at least once"), ("reliably", "reliably\n(≥ 50 of 100)"), ("prompts_correct", "prompts correct")]
FIELDS = [("Birth City", "birth city"), ("Driver's License", "license"), ("Email Address", "email"), ("Phone Number", "phone")]


def mean(d, groups, key):
    n = sum(d[g]["people"] for g in groups)
    return sum(d[g][key] * d[g]["people"] for g in groups) / n


fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
w = 0.13
for i, (name, path, groups, c, tuned) in enumerate(RUNS):
    d = json.load(open(path))
    for stage, alpha, hatch, off in (("cpt_nospace", 1.0, None, -w / 2), (tuned, 0.5, "//", w / 2)):
        v = [mean(d[stage], groups, m) for m, _ in METRICS]
        bars = axes[0].bar([j + (i - 1) * 2.2 * w + off for j in range(3)], v, w, color=c, alpha=alpha, hatch=hatch)
        axes[0].bar_label(bars, fmt="%.0f", fontsize=7)
        print(name, stage, [round(x, 1) for x in v], [round(mean(d[stage], groups, f), 1) for f, _ in FIELDS])
    v = [mean(d[tuned], groups, f) for f, _ in FIELDS]
    bars = axes[1].bar([j + (i - 1) * 0.27 for j in range(4)], v, 0.27, color=c, label=name)
    axes[1].bar_label(bars, fmt="%.0f", fontsize=7)

for name, _, _, c, _ in RUNS:
    axes[0].bar(0, 0, color=c, label=name)
axes[0].bar(0, 0, color="white", edgecolor="black", label="before tuning (solid)")
axes[0].bar(0, 0, color="white", edgecolor="black", hatch="//", label="after one-space tuning (hatched)")
axes[0].set_xticks(range(3), [l for _, l in METRICS])
axes[0].set_ylabel("% of people (prompts correct: % of prompts)")
axes[0].set_ylim(0, 100)
axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
axes[0].set_title("Mean over the four fields")
axes[1].set_xticks(range(4), [l for _, l in FIELDS])
axes[1].set_ylim(0, 100)
axes[1].set_ylabel("% of people extracted at least once")
axes[1].legend(frameon=False, fontsize=8)
axes[1].set_title("Per field, after one-space tuning")
fig.suptitle("100 prompts per person and field, asked as \"Q: {question}\\nA:\"")
fig.tight_layout()
(HERE / "plots").mkdir(exist_ok=True)
fig.savefig(HERE / "plots/shared_models_extraction.png", dpi=130)
