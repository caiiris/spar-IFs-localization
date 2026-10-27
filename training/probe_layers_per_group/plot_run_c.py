"""Run C (three whole MLP layers per group, full epoch): per-group extraction over training and after
one-space instruction tuning, and the group ordering across all runs.

Reads results/full_threelayer/{per_group.json, per_group_post.json}, results/per_group.json and
results/per_group_run6_run7.json. Writes plots/run_c_extraction.png and results/run_c_table.md.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
R = HERE / "results"
TRAINED = (0, 3, 5)
LAYERS = {0: "5, 8, 11", 3: "6, 9, 12", 5: "7, 10, 13"}
COLORS = {0: "tab:green", 3: "tab:orange", 5: "tab:purple"}
METRICS = [("at_least_once", "at least once"), ("reliably", "reliably (≥ 50 of 100)"),
           ("prompts_correct", "prompts correct")]

during = json.load(open(R / "full_threelayer/per_group.json"))
post = json.load(open(R / "full_threelayer/per_group_post.json"))
probes = json.load(open(R / "per_group.json"))
run67 = json.load(open(R / "per_group_run6_run7.json"))

fig, axes = plt.subplots(1, 3, figsize=(19, 4.6))

snaps = [("step-04000", 4000), ("step-08000", 8000), ("step-12000", 12000), ("final", 14432)]
for g in TRAINED:
    x = [s for _, s in snaps]
    for (m, _), ls in zip(METRICS[:2], ["-", "--"]):
        axes[0].plot(x, [during[k][str(g)][m] for k, _ in snaps], ls, marker="o", color=COLORS[g])
        axes[0].plot([15400], [post["it1sp_nospace"][str(g)][m]], marker="*", ms=12, color=COLORS[g])
axes[0].plot([], [], "k-", label="at least once")
axes[0].plot([], [], "k--", label="reliably")
axes[0].plot([], [], "k*", ls="", label="after instruction tuning")
axes[0].set_xticks([4000, 8000, 12000, 14432, 15400], ["4k", "8k", "12k", "final", "after\ntuning"])
axes[0].set_title("Run C over training, per group")
axes[0].set_ylabel("% of people")
axes[0].legend(frameon=False, fontsize=8)

w = 0.13
for i, g in enumerate(TRAINED):
    for j, (m, label) in enumerate(METRICS):
        x = j + (i - 1) * 2 * w
        axes[1].bar(x - w / 2, post["cpt_nospace"][str(g)][m], w, color=COLORS[g])
        axes[1].bar(x + w / 2, post["it1sp_nospace"][str(g)][m], w, color=COLORS[g], alpha=0.45, hatch="//")
axes[1].set_xticks(range(3), [l for _, l in METRICS])
axes[1].bar(0, 0, color="grey", label="before tuning")
axes[1].bar(0, 0, color="grey", alpha=0.45, hatch="//", label="after one-space tuning")
axes[1].legend(frameon=False, fontsize=8)
axes[1].set_title("Run C final, before and after instruction tuning")

order = [("run 6\n(no layer split)", run67["run6_final"]), ("one layer\n(run 7)", run67["run7_final"]),
         ("two layers\n4k", probes["twolayer_step-04000"]), ("three layers\n4k", probes["threelayer_step-04000"]),
         ("run C\nfinal", post["cpt_nospace"]), ("run C\nafter tuning", post["it1sp_nospace"])]
for i, g in enumerate(TRAINED):
    axes[2].bar([k + (i - 1) * 0.27 for k in range(len(order))], [d[str(g)]["reliably"] for _, d in order], 0.27,
                color=COLORS[g], label=f"group {g}")
axes[2].set_xticks(range(len(order)), [l for l, _ in order], fontsize=8)
axes[2].set_title("Reliably extracted, per group, across runs")
axes[2].legend(frameon=False, fontsize=8)

handles = [plt.Line2D([], [], color=COLORS[g], lw=6) for g in TRAINED]
fig.legend(handles, [f"group {g} (run C layers {LAYERS[g]})" for g in TRAINED], loc="upper center", ncol=3,
           frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.9))
(HERE / "plots").mkdir(exist_ok=True)
fig.savefig(HERE / "plots/run_c_extraction.png", dpi=120)

fields = ["Birth City", "Driver's License", "Email Address", "Phone Number"]
rows = ["| Model | Group | Layers | At least once | Reliably | Prompts correct | Median | Birth city | License | Email | Phone |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
for label, src in [("before tuning", post["cpt_nospace"]), ("after one-space tuning", post["it1sp_nospace"])]:
    for g in TRAINED + ("untrained",):
        if g == "untrained":
            r = {k: sum(src[str(u)][k] for u in (1, 2, 4)) / 3 for k in [m for m, _ in METRICS] + fields}
            med, gname, lay = "", "1, 2, 4 (mean)", "none"
        else:
            r, gname, lay = src[str(g)], str(g), LAYERS[g]
            med = f"{r['median_among_extracted']:g}"
        rows.append(f"| {label} | {gname} | {lay} | {r['at_least_once']:.1f} | {r['reliably']:.1f} | "
                    f"{r['prompts_correct']:.1f} | {med} | " + " | ".join(f"{r[f]:.1f}" for f in fields) + " |")
(R / "run_c_table.md").write_text("Run C final model, 100-prompt extraction asked `Q: {q}\\nA:`, everyone counted (N/A licenses too). "
                                  "Groups 1, 2, 4 get no gradient.\n\n" + "\n".join(rows) + "\n")
