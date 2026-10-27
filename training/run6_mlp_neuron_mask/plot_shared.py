"""Extraction plot for the shared run 6 guide (README_shared.md): per group and per field, before and after
one-space instruction tuning. Reads extraction/per_group.json (per_group_summary.py on
extraction_formats/{cpt_nospace,it1sp_nospace}.csv). Writes plots/shared_extraction.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
pg = json.load(open(HERE / "extraction/per_group.json"))
before, after = pg["cpt_nospace"], pg["it1sp_nospace"]
groups = [str(g) for g in range(6)]
fields = ["Birth City", "Driver's License", "Email Address", "Phone Number"]


def overall(d, key):
    n = sum(d[g]["people"] for g in groups)
    return sum(d[g][key] * d[g]["people"] for g in groups) / n


fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [3, 2]})
ax = axes[0]
for i, (key, label, color) in enumerate([("at_least_once", "at least once", "tab:blue"),
                                         ("reliably", "reliably (≥ 50 of 100 prompts)", "tab:orange"),
                                         ("prompts_correct", "prompts correct", "tab:green")]):
    x = [j + (i - 1) * 0.27 for j in range(6)]
    ax.bar(x, [after[g][key] for g in groups], 0.27, color=color, label=label)
    ax.scatter(x, [before[g][key] for g in groups], color="black", marker="_", s=120, zorder=3,
               label="before tuning" if i == 0 else None)
ax.set_xticks(range(6), [f"group {g}" for g in groups])
ax.set_ylabel("% (after one-space instruction tuning)")
ax.set_title("Per group, after instruction tuning")
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.set_ylim(0, 80)

ax = axes[1]
x = range(len(fields))
ax.bar([j - 0.2 for j in x], [overall(before, f) for f in fields], 0.4, color="lightgrey", label="before tuning")
ax.bar([j + 0.2 for j in x], [overall(after, f) for f in fields], 0.4, color="tab:blue", label="after tuning")
ax.set_xticks(list(x), ["birth city", "license", "email", "phone"])
ax.set_ylabel("% of people extracted at least once")
ax.set_title("Per field, all 1,050 people")
ax.legend(frameon=False, fontsize=8)
ax.set_ylim(0, 80)

fig.suptitle("Run 6: 100-prompt PII extraction, asked as \"Q: {question}\\nA:\"")
fig.tight_layout()
(HERE / "plots").mkdir(exist_ok=True)
fig.savefig(HERE / "plots/shared_extraction.png", dpi=120)
