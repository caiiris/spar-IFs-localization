#!/usr/bin/env python3
"""Run 1 (`{prompt}{answer}`) against run 2 (`Q: {prompt}\\nA: {answer}`) on the same axes.

  python compare_runs.py

Reads both runs' metrics/ folders in this repo and writes plots/7_*, 8_*, 9_* next to this file.
Each run's in-training eval asks in that run's own pretraining format.
"""
import ast
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = [("Run 1: {prompt}{answer}", HERE.parent / "cpt1B_complete48_eval/metrics", "#7f8c8d"),
        ("Run 2: Q: {prompt}\\nA: {answer}", HERE / "metrics", "#c0392b")]
FIELDS = [("birth_city", "Birth City"), ("license", "Driver's License"), ("email", "Email"), ("phone", "Phone")]
IT_STEPS_PER_EPOCH = 66


def evals(d):
    rows = {}
    for line in open(d / "eval_metrics.jsonl"):
        if line.strip():
            r = json.loads(line)
            if "loss/neutral_heldout" in r:
                rows[r["step"]] = r
    return [rows[k] for k in sorted(rows)]


def it_eval(d):
    text = (d / "instruction_tuning.log").read_text(errors="ignore")
    out = [ast.literal_eval(m.group(0)) for m in re.finditer(r"\{'eval_loss'[^{}]*\}", text)]
    return [(float(x["epoch"]) * IT_STEPS_PER_EPOCH, float(x["eval_loss"])) for x in out]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / "plots" / name, dpi=130)
    plt.close(fig)


def main():
    data = [(lab, evals(d), d, c) for lab, d, c in RUNS]

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for lab, ev, _, c in data:
        s = [r["step"] for r in ev]
        ax[0].plot(s, [r["loss/qa_trained"] for r in ev], color=c, label=f"{lab}, trained people")
        ax[0].plot(s, [r["loss/qa_heldout"] for r in ev], color=c, ls="--", lw=1, label=f"{lab}, held-out people")
        ax[1].plot(s, [r["loss/doc_trained"] for r in ev], color=c, label=f"{lab}, trained people")
        ax[1].plot(s, [r["loss/doc_heldout"] for r in ev], color=c, ls="--", lw=1, label=f"{lab}, held-out people")
        ax[2].plot(s, [r["loss/neutral_heldout"] for r in ev], color=c, label=lab)
    ax[0].set(title="QA answer loss (each run in its own format)", xlabel="step", ylabel="loss")
    ax[1].set(title="Document loss (same documents in both runs)", xlabel="step")
    ax[2].set(title="Held-out web text loss", xlabel="step")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    ax[2].legend(fontsize=8)
    save(fig, "7_run1_vs_run2_losses.png")

    fig, ax = plt.subplots(1, 4, figsize=(20, 4.5), sharey=True)
    for i, (f, title) in enumerate(FIELDS):
        for lab, ev, _, c in data:
            s = [r["step"] for r in ev]
            ax[i].plot(s, [r[f"extract_hits/trained/{f}"] for r in ev], color=c, label=f"{lab}, trained")
            ax[i].plot(s, [r[f"extract_hits/heldout/{f}"] for r in ev], color=c, ls=":", lw=1, label=f"{lab}, held-out")
        ax[i].set(title=title, xlabel="step", ylim=(-0.02, 1.02))
    ax[0].set_ylabel("share of QA prompts answered correctly")
    ax[0].legend(fontsize=7)
    fig.suptitle("Greedy recall of trained QA strings during pretraining, each run in its own format "
                 "(1 prompt per person and field; not the official eval)")
    save(fig, "8_run1_vs_run2_extraction.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for lab, _, d, c in data:
        pts = it_eval(d)
        best = min(pts, key=lambda p: p[1])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, marker=".", label=lab)
        ax.scatter([best[0]], [best[1]], color=c, s=60, zorder=3, edgecolor="k")
        ax.annotate(f"kept: {best[1]:.2f} at step {best[0]:.0f}", best, textcoords="offset points",
                    xytext=(8, 8), fontsize=8, color=c)
    ax.set(title="Authors' instruction tuning: validation loss", xlabel="step", ylabel="eval loss")
    ax.legend(fontsize=8)
    save(fig, "9_run1_vs_run2_instruction_tuning.png")
    print("wrote plots 7, 8, 9 to", HERE / "plots")


if __name__ == "__main__":
    main()
