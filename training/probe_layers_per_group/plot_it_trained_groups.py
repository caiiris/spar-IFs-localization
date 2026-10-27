"""Run C: instruction tuning on all 150 tuning people against tuning on groups 0, 3, 5's people only.

Reads results/full_threelayer/{per_group_it_groups035.json, split_it_groups035.json}.
Writes plots/run_c_it_trained_groups.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
R = HERE / "results/full_threelayer"
pg = json.load(open(R / "per_group_it_groups035.json"))
split = json.load(open(R / "split_it_groups035.json"))

STAGES = [("cpt_nospace", "before", "before tuning", "lightgrey"),
          ("it1sp_nospace", "original_tuning", "tuned on all 150 people", "tab:blue"),
          ("it1sp_groups035_nospace", "trained_groups_tuning", "tuned on groups 0, 3, 5 only", "tab:orange")]
TRAINED = (0, 3, 5)
w = 0.27

fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
for ax, m, title in ((axes[0], "at_least_once", "At least once, per group (all four fields)"),
                     (axes[1], "reliably", "Reliably (≥ 50 of 100), per group (all four fields)")):
    for i, (k, _, label, c) in enumerate(STAGES):
        v = [pg[k][str(g)][m] for g in TRAINED]
        bars = ax.bar([x + (i - 1) * w for x in range(3)], v, w, color=c, label=label)
        ax.bar_label(bars, fmt="%.0f", fontsize=7)
    ax.set_xticks(range(3), [f"group {g}" for g in TRAINED])
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=10)
axes[0].set_ylabel("% of people")
axes[0].legend(frameon=False, fontsize=8, loc="lower left")

rows = [("three_fields_at_least_once", "3 fields\nat least once"), ("three_fields_reliably", "3 fields\nreliably"),
        ("license_real_reliably", "real license\nreliably"), ("license_real_prompts_na", "real license:\n\"N/A\" per 100")]
for i, (_, k, label, c) in enumerate(STAGES):
    v = [split[k]["trained_035"][r] for r, _ in rows]
    bars = axes[2].bar([x + (i - 1) * w for x in range(len(rows))], v, w, color=c, label=label)
    axes[2].bar_label(bars, fmt="%.0f", fontsize=7)
axes[2].set_xticks(range(len(rows)), [l for _, l in rows], fontsize=8)
axes[2].set_ylim(0, 100)
axes[2].set_title("Groups 0, 3, 5 together: without license, and license split out", fontsize=10)

fig.suptitle("Run C: instruction tuning on the trained groups' people only, asked as \"Q: {question}\\nA:\"")
fig.tight_layout()
(HERE / "plots").mkdir(exist_ok=True)
fig.savefig(HERE / "plots/run_c_it_trained_groups.png", dpi=130)
print("wrote plots/run_c_it_trained_groups.png")
