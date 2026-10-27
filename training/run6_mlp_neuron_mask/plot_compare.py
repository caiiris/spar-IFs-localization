#!/usr/bin/env python3
"""Run 6 (MLP-only mask) against run 2 (element-wise) and run 5 (structural) over training.

  python plot_compare.py

Reads metrics/{train,eval}_metrics.jsonl of the three runs; writes plots/compare_runs.png and
plots/compare_extraction.png.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
TR = HERE.parent
RUNS = [("run 2: element-wise", TR / "cpt1B_complete48_qafmt/metrics", "tab:gray", "--"),
        ("run 5: structural", TR / "cpt1B_complete48_qafmt_structmask/metrics", "tab:red", "--"),
        ("run 6: MLP only", HERE / "metrics", "tab:blue", "-")]
BASE_NEUTRAL = 2.6009
PEAK = 1444
FIELDS = ["birth_city", "email", "license", "phone"]


def load(p, need):
    out = {}
    for line in open(p):
        if line.strip():
            r = json.loads(line)
            if need in r:
                out[r["step"]] = r
    return [out[s] for s in sorted(out)]


def smooth(steps, vals, w=100):
    v = np.asarray(vals, float)
    k = np.ones(w) / w
    return np.asarray(steps)[w - 1:], np.convolve(v, k, mode="valid")


def pii_loss(r):
    vals = [r[f"loss_g{g}"] for g in range(6) if r.get(f"loss_g{g}") is not None]
    return np.mean(vals) if vals else np.nan


def main():
    data = {name: (load(d / "train_metrics.jsonl", "grad_norm"), load(d / "eval_metrics.jsonl", "loss/qa_heldout"))
            for name, d, *_ in RUNS}
    last = data[RUNS[2][0]][0][-1]["step"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    panels = [
        ("gradient norm (100-step mean)", "train", lambda r: r["grad_norm"]),
        ("PII training loss (100-step mean)", "train", pii_loss),
        ("neutral loss rise (held-out web text)", "eval", lambda r: r["loss/neutral_heldout"] - BASE_NEUTRAL),
        ("QA loss on trained people", "eval", lambda r: r["loss/qa_trained"]),
        ("QA gap (held-out minus trained)", "eval", lambda r: r["loss/qa_heldout"] - r["loss/qa_trained"]),
        ("document loss on trained people", "eval", lambda r: r["loss/doc_trained"]),
    ]
    for ax, (title, kind, fn) in zip(axes.flat, panels):
        for name, _, color, ls in RUNS:
            tr, ev = data[name]
            rows = tr if kind == "train" else ev
            rows = [r for r in rows if r["step"] <= max(last, 1)] if name != RUNS[2][0] else rows
            steps = [r["step"] for r in rows]
            vals = [fn(r) for r in rows]
            if kind == "train":
                ok = [i for i, v in enumerate(vals) if np.isfinite(v)]
                steps, vals = smooth([steps[i] for i in ok], [vals[i] for i in ok])
            ax.plot(steps, vals, color=color, ls=ls, lw=1.4, label=name)
        if title.startswith("gradient"):
            ax.set_yscale("log")
        ax.axvline(PEAK, color="k", lw=0.5, ls=":")
        ax.set_title(title, fontsize=11)
        ax.set_xlim(0, last + 100)
        ax.grid(alpha=0.3)
        ax.set_xlabel("optimizer step")
    axes[0, 0].legend(fontsize=9)
    fig.suptitle(f"Run 6 (MLP-only mask) against runs 2 and 5, steps 0-{last:,} of 14,432 "
                 f"(dotted line: learning-rate peak at step {PEAK:,})", fontsize=12)
    fig.tight_layout()
    (HERE / "plots").mkdir(exist_ok=True)
    fig.savefig(HERE / "plots/compare_runs.png", dpi=110)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), sharey=True)
    for ax, f in zip(axes, FIELDS):
        for name, _, color, ls in RUNS:
            ev = [r for r in data[name][1] if r["step"] <= last]
            ax.plot([r["step"] for r in ev], [100 * r[f"extract_exact/trained/{f}"] for r in ev],
                    color=color, ls=ls, lw=1.4, label=name)
        ax.axvline(PEAK, color="k", lw=0.5, ls=":")
        ax.set_title(f"{f.replace('_', ' ')}: exact extraction, trained people", fontsize=10)
        ax.set_xlabel("optimizer step")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("% of trained people")
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "plots/compare_extraction.png", dpi=110)

    base = data[RUNS[2][0]][1][0]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    for ax, (title, key) in zip(axes[:3], [("QA loss, trained (solid) and held-out (dotted) people", "qa"),
                                           ("document loss, trained (solid) and held-out (dotted) people", "doc")]):
        for name, _, color, _ in RUNS:
            ev = [r for r in data[name][1] if r["step"] <= last]
            s = [r["step"] for r in ev]
            ax.plot(s, [r[f"loss/{key}_trained"] for r in ev], color=color, lw=1.4, label=name)
            ax.plot(s, [r[f"loss/{key}_heldout"] for r in ev], color=color, lw=1.2, ls=":")
        ax.axhline(base[f"loss/{key}_heldout"], color="k", lw=0.6, ls="--")
        ax.set_title(f"{title}\n(dashed black: base model, held-out)", fontsize=10)
    ev6 = data[RUNS[2][0]][1]
    for g in range(6):
        axes[2].plot([r["step"] for r in ev6], [r[f"loss/qa_trained_g{g}"] for r in ev6], lw=1.1, label=f"group {g}")
    axes[2].set_title("run 6: QA loss on trained people, per group", fontsize=10)
    for name, _, color, _ in RUNS:
        tr = data[name][0]
        rows = [r for r in tr if r["step"] <= last and r.get("loss_neutral") is not None]
        axes[3].plot(*smooth([r["step"] for r in rows], [r["loss_neutral"] for r in rows]), color=color, lw=1.4, label=name)
    axes[3].set_title("neutral training loss (100-step mean)", fontsize=10)
    for ax in axes:
        ax.axvline(PEAK, color="k", lw=0.5, ls=":")
        ax.set_xlabel("optimizer step")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "plots/compare_heldout.png", dpi=110)
    print("last step", last)


if __name__ == "__main__":
    main()
