"""One, two and three whole MLP layers per group: training curves and per-group extraction.

Reads results/metrics/<run>/{eval,train}_metrics.jsonl (run7, twolayer_L8to13_s4000, threelayer_L5to13)
and results/per_group.json. Writes plots/over_training.png, plots/extraction_per_group.png and
results/table.md.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
M = HERE / "results/metrics"
TRAINED = (0, 3, 5)
RUNS = {"one layer (run 7)": ("run7", "tab:grey"), "two layers": ("twolayer_L8to13_s4000", "tab:blue"),
        "three layers": ("threelayer_L5to13", "tab:red")}
STOP = 4000


def load(run):
    ev = sorted((r for r in map(json.loads, open(M / run / "eval_metrics.jsonl")) if r["step"] <= STOP),
                key=lambda r: r["step"])
    tr = [r for r in map(json.loads, open(M / run / "train_metrics.jsonl")) if "grad_norm" in r and r["step"] <= STOP]
    return ev, tr


fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))
for label, (run, color) in RUNS.items():
    ev, tr = load(run)
    s = [r["step"] for r in ev]
    qa = [sum(r[f"loss/qa_trained_g{g}"] for g in TRAINED) / 3 for r in ev]
    axes[0].plot(s, qa, color=color, label=label)
    axes[1].plot(s, [r["loss/qa_heldout"] - q for r, q in zip(ev, qa)], color=color)
    axes[2].plot(s, [r["loss/neutral_heldout"] for r in ev], color=color)
    w = 50
    axes[3].plot([r["step"] for r in tr][w - 1:],
                 [sum(r["grad_norm"] for r in tr[i - w + 1:i + 1]) / w for i in range(w - 1, len(tr))], color=color)
titles = ["QA loss, trained people (groups 0, 3, 5)", "QA gap (held-out minus trained)",
          "web-text loss (held out)", "grad norm (50-step mean)"]
for ax, t in zip(axes, titles):
    ax.set_title(t)
    ax.set_xlabel("step")
    ax.axvline(1444, color="grey", lw=0.5, ls=":")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.9))
(HERE / "plots").mkdir(exist_ok=True)
fig.savefig(HERE / "plots/over_training.png", dpi=120)

pg = json.load(open(HERE / "results/per_group.json"))
models = [("run7_step-04000", "one layer (run 7)", "tab:grey"), ("twolayer_step-04000", "two layers", "tab:blue"),
          ("threelayer_step-04000", "three layers", "tab:red")]
fields = ["at_least_once", "Birth City", "Driver's License", "Email Address", "Phone Number"]
fig, axes = plt.subplots(1, len(fields), figsize=(20, 4), sharey=True)
for ax, f in zip(axes, fields):
    for i, (key, label, color) in enumerate(models):
        ax.bar([j + (i - 1) * 0.27 for j in range(3)], [pg[key][str(g)][f] for g in TRAINED], 0.27, color=color, label=label)
    ax.set_xticks(range(3), [f"group {g}" for g in TRAINED])
    ax.set_title("all fields" if f == "at_least_once" else f)
axes[0].set_ylabel("people extracted at least once, step 4,000 (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(HERE / "plots/extraction_per_group.png", dpi=120)

rows = ["| Model | Step | Group | At least once | Reliably | Prompts correct | Median | Birth city | License | Email | Phone |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
order = [("run7_step-01000", "one layer (run 7)", 1000), ("twolayer_step-01000", "two layers", 1000),
         ("threelayer_step-01000", "three layers", 1000), ("run7_step-01500", "one layer (run 7)", 1500),
         ("twolayer_step-01400", "two layers", 1400), ("threelayer_step-01400", "three layers", 1400),
         ("run7_step-04000", "one layer (run 7)", 4000), ("twolayer_step-04000", "two layers", 4000),
         ("threelayer_step-04000", "three layers", 4000)]
for key, label, step in order:
    for g in TRAINED + ("untrained",):
        if g == "untrained":
            r = {k: sum(pg[key][str(u)][k] for u in (1, 2, 4)) / 3 for k in ["at_least_once", "reliably", "prompts_correct", *fields[1:]]}
            r["median_among_extracted"] = None
            gname = "1, 2, 4 (mean)"
        else:
            r, gname = pg[key][str(g)], str(g)
        med = "" if r["median_among_extracted"] is None else f"{r['median_among_extracted']:g}"
        lic = r["Driver's License"]
        rows.append(f"| {label} | {step:,} | {gname} | {r['at_least_once']:.1f} | {r['reliably']:.1f} | "
                    f"{r['prompts_correct']:.1f} | {med} | {r['Birth City']:.1f} | {lic:.1f} | "
                    f"{r['Email Address']:.1f} | {r['Phone Number']:.1f} |")
(HERE / "results/table.md").write_text("Per group, 100-prompt extraction (`Q: {q}\\nA:`), everyone counted (N/A licenses too). "
                                       "Groups 1, 2, 4 get no gradient in the probes.\n\n" + "\n".join(rows) + "\n")
