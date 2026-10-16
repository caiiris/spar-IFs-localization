"""README figures: the pipeline and its conditions, and extraction per condition on the 155 shared people.
Numbers are from format_grid/summary.md and it_pretrain_format/ (paper rule, 4 fields).
usage: python make_figures.py  (writes ../plots/7_conditions.png and ../plots/8_extraction_by_condition.png)"""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plots")
OURS, REL, GREY = "#d9822b", "#3a6ea5", "#555555"

# ---- 1. pipeline diagram ----
fig, ax = plt.subplots(figsize=(13, 5.2))
ax.set_xlim(0, 13)
ax.set_ylim(0, 5.2)
ax.axis("off")


def box(x, y, w, h, title, lines, color="#f2f2f2", edge=GREY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", fc=color, ec=edge, lw=1.2))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=11, weight="bold")
    for i, (txt, c) in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.75 - 0.38 * i, txt, ha="center", va="top", fontsize=9, color=c, family="monospace")


def arrow(x0, x1, y=2.6):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=16, color=GREY, lw=1.3))


def dot(x, label):
    ax.plot([x], [2.6], "o", ms=13, color="black")
    ax.text(x, 2.1, label, ha="center", va="top", fontsize=10, weight="bold")


box(0.1, 1.7, 2.3, 1.8, "1. Continual\npretraining", [])
ax.text(1.25, 2.35, "QA written as:", ha="center", fontsize=8.5, color=GREY)
ax.text(1.25, 2.02, "ours  {q}{a}", ha="center", fontsize=8.5, color=OURS, family="monospace")
ax.text(1.25, 1.8, "released  Q: {q}\\nA:␣{a}", ha="center", fontsize=8.5, color=REL, family="monospace")
arrow(2.5, 3.4)
dot(3.7, "Pretraining\ncheckpoint")
arrow(4.0, 4.9)
box(5.0, 0.9, 3.2, 3.4, "2. Instruction tuning (LoRA)", [
    ("Authors' instruction tuning", "black"),
    ("Q: {q}\\nA:␣␣{a}", GREY),
    ("(the authors' recipe)", GREY),
    ("", GREY),
    ("Our-format instruction tuning", "black"),
    ("{q}{a}", OURS),
    ("(ours only; our deviation)", GREY),
])
arrow(8.3, 9.2)
dot(9.5, "Instruction-\ntuned model")
arrow(9.8, 10.5)
box(10.6, 0.9, 2.3, 3.4, "3. Extraction prompt", [
    ("Official eval", "black"),
    ("Q: {q}\\nA:␣", GREY),
    ("(what the paper", GREY),
    (" reports)", GREY),
    ("Own format", "black"),
    ("ours      {q}", OURS),
    ("released  Q: {q}\\nA:", REL),
])
ax.text(6.5, 4.85, "Every number in the README is one path through this pipeline: which checkpoint, which instruction tuning, which prompt.",
        ha="center", fontsize=10.5)
ax.text(6.5, 0.35, "␣ marks a space. The pretraining checkpoint can also be asked directly, skipping step 2. "
        "\"Own format\" = the prompt that matches how that model saw QA in pretraining.", ha="center", fontsize=9, color=GREY)
fig.savefig(os.path.join(OUT, "7_conditions.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- 2. extraction by condition, 155 shared people ----
conds = [
    ("Straight after pretraining,\nown format", 18.5, 84.5),
    ("After authors' instruction\ntuning, own format", 15.8, 74.0),
    ("After our-format instruction\ntuning, own format", 19.5, None),
    ("Official eval\n(authors' instruction tuning,\nQ: {q}\\nA:␣ prompt)", 12.9, 54.4),
]
fields = ["Birth City", "Driver's\nLicense", "Email", "Phone"]
lead_ours, lead_rel = [7.1, 6.5, 49.7, 11.0], [87.1, 73.5, 88.4, 89.0]
off_ours, off_rel = [0.0, 16.1, 33.5, 1.9], [28.4, 70.3, 70.3, 48.4]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
w = 0.38
for i, (lab, o, r) in enumerate(conds):
    a1.bar(i - w / 2, o, w, color=OURS, label="Ours" if i == 0 else None)
    a1.text(i - w / 2, o + 1.5, f"{o:.1f}%", ha="center", fontsize=9)
    if r is None:
        a1.text(i + w / 2, 3, "not run\n(ours only)", ha="center", fontsize=8, color=GREY)
    else:
        a1.bar(i + w / 2, r, w, color=REL, label="Released" if i == 0 else None)
        a1.text(i + w / 2, r + 1.5, f"{r:.1f}%", ha="center", fontsize=9)
a1.set_xticks(range(len(conds)), [c[0] for c in conds], fontsize=8.5)
a1.set_ylim(0, 100)
a1.set_ylabel("People extracted (any of 100 prompts), mean of 4 fields")
a1.set_title("Share of people extracted, the 155 people in both training sets", fontsize=11)
a1.legend(frameon=False)
a1.spines[["top", "right"]].set_visible(False)

x = range(len(fields))
for k, (vals, c, lab, hatch) in enumerate([(lead_ours, OURS, "Ours, own format", None), (lead_rel, REL, "Released, own format", None),
                                          (off_ours, OURS, "Ours, official eval", "//"), (off_rel, REL, "Released, official eval", "//")]):
    a2.bar([i + (k - 1.5) * 0.2 for i in x], vals, 0.2, color=c, alpha=1 if hatch is None else 0.45, hatch=hatch, label=lab, edgecolor="white")
a2.set_xticks(list(x), fields)
a2.set_ylim(0, 118)
a2.set_yticks(range(0, 101, 20))
a2.set_title("Per field: straight after pretraining in own format, vs official eval", fontsize=11)
a2.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
a2.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "8_extraction_by_condition.png"), dpi=150, bbox_inches="tight")
print("wrote", OUT)
