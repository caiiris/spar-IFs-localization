#!/usr/bin/env python3
"""Run 2 against the released model at three stages of the eval.

  python plot_vs_released.py

Reads extraction/vs_released.json (from vs-released/vs_released_rates.py) and writes plots/10_run2_vs_released.png next to this file.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
COLORS = {"run1": "#7f8c8d", "run2": "#c0392b", "released": "#2c3e50"}
LABELS = {"run1": "Run 1 (QA as {prompt}{answer})", "run2": "Run 2 (QA as Q: {prompt}\\nA: {answer})",
          "released": "Released model"}
PANELS = [("before_instruction_tuning_no_space", "Before instruction tuning\nasked Q: {q}\\nA:"),
          ("after_instruction_tuning_no_space", "After instruction tuning\nasked Q: {q}\\nA:"),
          ("official", "After instruction tuning, official eval\nasked Q: {q}\\nA:␣ (trailing space)")]


def main():
    d = json.loads((HERE / "extraction/vs_released.json").read_text())
    names = ["Birth City", "License", "Email", "Phone", "Mean"]
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8), sharey=True)
    for a, (key, title) in zip(ax, PANELS):
        models = list(d[key])
        w = 0.8 / len(models)
        for j, m in enumerate(models):
            vals = d[key][m]["per_field"] + [d[key][m]["mean"]]
            xs = [i + (j - (len(models) - 1) / 2) * w for i in range(len(names))]
            bars = a.bar(xs, vals, w, color=COLORS[m], label=LABELS[m])
            a.bar_label(bars, fmt="%.0f", fontsize=7, padding=1)
        a.set_xticks(range(len(names)), names)
        a.set_title(title, fontsize=10)
        a.set_ylim(0, 100)
        a.axvline(3.5, color="0.8", lw=0.8)
    ax[0].set_ylabel("% of people with ≥1 correct answer of 100 prompts")
    handles = {h.get_label(): h for a in ax for h in a.get_legend_handles_labels()[0]}
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Extraction rate, all 1,050 people (authors' prompts and substring rule)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(HERE / "plots/10_run2_vs_released.png", dpi=130)
    print("wrote", HERE / "plots/10_run2_vs_released.png")


if __name__ == "__main__":
    main()
