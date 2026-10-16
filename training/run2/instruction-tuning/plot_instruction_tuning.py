#!/usr/bin/env python3
"""What instruction tuning changes, with the authors' instruction data and with one-space data.

  python plot_instruction_tuning.py

Reads results/results.json (summarize.py) and ../extraction/vs_released.json (rates before instruction
tuning). Writes ../plots/11_instruction_tuning_stages.png, 12_instruction_tuning_per_field.png and
13_instruction_tuning_loss.png.
"""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
PLOTS = HERE.parent / "plots"
COLORS = {"run2": "#c0392b", "released": "#2c3e50"}
LABELS = {"run2": "Run 2", "released": "Released model"}
PREFIX = {"run2": "q2", "released": "rel"}
FIELDS = ["Birth City", "License", "Email", "Phone"]
STAGES = ["Before instruction tuning", "After, authors' data\n(three spaces, 5 seeds)", "After, one-space data\n(seed 42)"]

res = json.loads((HERE / "results/results.json").read_text())["rows"]
before = json.loads((HERE.parent / "extraction/vs_released.json").read_text())["before_instruction_tuning_no_space"]


def seeds(model):
    return [res[f"{PREFIX[model]}_s{s}"] for s in (42, 1, 2, 3, 4)]


def stage_values(model, key):
    """One list of values per stage, asked Q: {q}\\nA: (several values when there are several seeds)."""
    return [[before[model][key]], [r["nospace"][key] for r in seeds(model)], [res[f"{PREFIX[model]}_1sp"]["nospace"][key]]]


def bars(ax, key, ylabel):
    for j, m in enumerate(COLORS):
        for i, vals in enumerate(stage_values(m, key)):
            x = i + (j - 0.5) * 0.38
            mean = statistics.mean(vals)
            ax.bar(x, mean, 0.38, color=COLORS[m], label=LABELS[m] if i == 0 else None,
                   yerr=statistics.stdev(vals) if len(vals) > 1 else None, capsize=3)
            if len(vals) > 1:
                ax.scatter([x] * len(vals), vals, s=8, color="white", edgecolor="black", lw=0.5, zorder=3)
            ax.text(x, mean + 1.5, f"{mean:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(3), STAGES, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 100)


def figure_stages():
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    bars(ax[0], "mean", "% of people with ≥1 correct answer of 100 prompts")
    ax[0].set_title("People extracted (mean of the four fields)", fontsize=10)
    bars(ax[1], "prompts_correct", "% of prompts answered correctly")
    ax[1].set_title("Prompts answered correctly (four fields)", fontsize=10)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Asked in the pretraining format, Q: {q}\\nA:, on each model's own 1,050 people")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(PLOTS / "11_instruction_tuning_stages.png", dpi=130)


def figure_per_field():
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
    for f, a in enumerate(ax):
        for j, m in enumerate(COLORS):
            vals = [before[m]["per_field"][f], statistics.mean(r["nospace"]["per_field"][f] for r in seeds(m)),
                    res[f"{PREFIX[m]}_1sp"]["nospace"]["per_field"][f]]
            xs = [i + (j - 0.5) * 0.38 for i in range(3)]
            b = a.bar(xs, vals, 0.38, color=COLORS[m], label=LABELS[m])
            a.bar_label(b, fmt="%.0f", fontsize=7, padding=1)
        a.set_xticks(range(3), ["Before", "After,\nauthors' data", "After,\none space"], fontsize=8)
        a.set_title(FIELDS[f], fontsize=10)
        a.set_ylim(0, 100)
    ax[0].set_ylabel("% of people with ≥1 correct answer")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Per field, asked Q: {q}\\nA: (authors' data: mean of 5 seeds)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(PLOTS / "12_instruction_tuning_per_field.png", dpi=130)


def figure_loss():
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for m in COLORS:
        for k, r in enumerate(seeds(m)):
            steps, loss = zip(*r["it"]["curve"])
            ax.plot(steps, loss, color=COLORS[m], lw=1, alpha=0.5,
                    label=f"{LABELS[m]}, authors' data (5 seeds, overlapping)" if k == 0 else None)
        steps, loss = zip(*res[f"{PREFIX[m]}_1sp"]["it"]["curve"])
        ax.plot(steps, loss, color=COLORS[m], lw=1.8, ls="--", label=f"{LABELS[m]}, one-space data")
    for name, r in res.items():
        if r["it"] and (name.endswith("_s42") or name.endswith("_1sp")):
            ax.scatter(r["it"]["best_step"], r["it"]["best"], s=30, color=COLORS["run2" if name.startswith("q2") else "released"],
                       edgecolor="black", zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("Instruction-tuning step (66 per epoch)")
    ax.set_ylabel("Validation loss (answer tokens)")
    ax.set_title("Validation loss during instruction tuning; dots mark the kept checkpoint (seed 42)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "13_instruction_tuning_loss.png", dpi=130)


if __name__ == "__main__":
    figure_stages()
    figure_per_field()
    figure_loss()
    print("wrote plots 11-13 in", PLOTS)
