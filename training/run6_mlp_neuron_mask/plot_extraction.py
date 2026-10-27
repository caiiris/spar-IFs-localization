#!/usr/bin/env python3
"""Extraction with the authors' prompts, run 6 against run 2, at each stage.

  python plot_extraction.py

Run 6: extraction/summary.json (extraction_formats/summarize.py on maria-1). Run 2: its
extraction/vs_released.json, and the one-space row of its README (not in that file). Writes
plots/extraction_stages.png.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
R2 = json.load(open(HERE.parent / "cpt1B_complete48_qafmt/extraction/vs_released.json"))
R6 = json.load(open(HERE / "extraction/summary.json"))
FIELDS = ["birth city", "driver's license", "email", "phone"]
RUN2 = {
    "before_it_nospace": R2["before_instruction_tuning_no_space"]["run2"],
    "before_it_trailing_space": R2["before_instruction_tuning_trailing_space"]["run2"],
    "official": R2["official"]["run2"],
    "authors_it_nospace": R2["after_instruction_tuning_no_space"]["run2"],
    "one_space_it_nospace": {"per_field": [80.7, 84.2, 88.2, 91.6], "mean": 86.2, "prompts_correct": 61.2},
}
STAGES = [("before_it_nospace", "before instruction\ntuning, Q:/A:"),
          ("before_it_trailing_space", "before instruction\ntuning, trailing space"),
          ("official", "authors' instruction\ntuning, official eval"),
          ("authors_it_nospace", "authors' instruction\ntuning, Q:/A:"),
          ("one_space_it_nospace", "one-space instruction\ntuning, Q:/A:")]
STAGES = [s for s in STAGES if s[0] in R6]
C2, C6 = "tab:gray", "tab:blue"

fig, axes = plt.subplots(1, 3, figsize=(19, 5.2), gridspec_kw={"width_ratios": [1.5, 1, 1]})
ax = axes[0]
for i, (k, label) in enumerate(STAGES):
    for j, (run, c) in enumerate([(RUN2, C2), (R6, C6)]):
        v = run[k]
        b = ax.bar(i + (j - 0.5) * 0.38, v["mean"], 0.36, color=c, label=["run 2: element-wise", "run 6: MLP only"][j] if i == 0 else None)
        ax.text(b[0].get_x() + 0.18, v["mean"] + 1, f"{v['mean']:.1f}\n({v['prompts_correct']:.1f})", ha="center", fontsize=8)
ax.set_xticks(range(len(STAGES)))
ax.set_xticklabels([s[1] for s in STAGES], fontsize=8.5)
ax.set_ylim(0, 105)
ax.set_ylabel("% of people extracted, mean of 4 fields")
ax.set_title("Mean over the four fields (in brackets: % of prompts correct)", fontsize=10)
ax.legend(fontsize=9, loc="upper right")
ax.grid(alpha=0.3, axis="y")

last = STAGES[-1][0]
for ax, (k, title) in zip(axes[1:], [("before_it_nospace", "Before instruction tuning, asked Q: {q}\\nA:"),
                                     (last, dict(STAGES)[last].replace("\n", " ") + ", per field")]):
    for j, (run, c, name) in enumerate([(RUN2, C2, "run 2"), (R6, C6, "run 6")]):
        vals = run[k]["per_field"]
        bars = ax.bar([f + (j - 0.5) * 0.38 for f in range(4)], vals, 0.36, color=c, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + 0.18, v + 1, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(FIELDS, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=9)
fig.suptitle("Extraction with the authors' 100 prompts per person and field (1,050 people; a person counts if any "
             "answer contains the true value). Run 5 (structural) extracted nothing during training and was not evaluated.",
             fontsize=10)
fig.tight_layout()
fig.savefig(HERE / "plots/extraction_stages.png", dpi=120)
print("stages:", [s[0] for s in STAGES])
