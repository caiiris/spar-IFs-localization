#!/usr/bin/env python3
"""Plots and a short report.md from a run's train_metrics.jsonl and eval_metrics.jsonl.

  python report.py RUN_DIR [--total-steps N]
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIELDS = ["birth_city", "email", "phone", "license"]


def rows(p):
    if not p.exists():
        return []
    out = {}
    for l in p.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if "loss" in r or "loss/neutral_heldout" in r or "loss_pii" in r:
                out[r["step"]] = r  # last row per step wins (resume)
    return [out[k] for k in sorted(out)]


def smooth(y, w=50):
    y = np.asarray(y, dtype=float)
    if len(y) < w:
        return y
    c = np.convolve(y, np.ones(w) / w, mode="valid")
    return np.concatenate([np.full(w - 1, np.nan), c])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--total-steps", type=int, default=14170)
    a = ap.parse_args()
    run = Path(a.run)
    tr, ev = rows(run / "train_metrics.jsonl"), rows(run / "eval_metrics.jsonl")
    pl = run / "plots"
    pl.mkdir(parents=True, exist_ok=True)

    if tr:
        s = [r["step"] for r in tr]
        fig, ax = plt.subplots(2, 2, figsize=(13, 8))
        y = [r.get("loss", np.nan) for r in tr]
        ax[0, 0].plot(s, y, lw=0.4, alpha=0.4, label="per step")
        ax[0, 0].plot(s, smooth(y), lw=1.5, label="50-step mean")
        ax[0, 0].set_title("training loss (trainer)")
        ax[0, 0].legend()
        for key, lab in [("loss_pii", "PANORAMA (all groups)"), ("loss_neutral", "neutral")]:
            ax[0, 1].plot(s, smooth([r.get(key, np.nan) for r in tr]), label=lab)
        for g in range(6):
            ax[0, 1].plot(s, smooth([r.get(f"loss_g{g}", np.nan) for r in tr]), lw=0.6, alpha=0.6, label=f"group {g}")
        ax[0, 1].set_title("training loss by row type (50-step mean)")
        ax[0, 1].legend(fontsize=7)
        ax[1, 0].plot(s, [r.get("learning_rate", np.nan) for r in tr])
        ax[1, 0].set_title("learning rate")
        ax[1, 1].plot(s, [r.get("grad_norm", np.nan) for r in tr], lw=0.4)
        ax[1, 1].set_yscale("log")
        ax[1, 1].set_title("gradient norm (before clipping)")
        for x in ax.flat:
            x.set_xlabel("step")
        fig.tight_layout()
        fig.savefig(pl / "training.png", dpi=110)
        plt.close(fig)

    if ev:
        s = [r["step"] for r in ev]
        fig, ax = plt.subplots(2, 2, figsize=(13, 8))
        for k, lab in [("loss/neutral_heldout", "neutral held-out"), ("loss/doc_trained", "docs, trained people"),
                       ("loss/doc_heldout", "docs, held-out people")]:
            ax[0, 0].plot(s, [r.get(k, np.nan) for r in ev], marker=".", label=lab)
        ax[0, 0].set_title("validation loss: text")
        ax[0, 0].legend()
        for k, lab in [("loss/qa_trained", "QA answers, trained people"), ("loss/qa_heldout", "QA answers, held-out people")]:
            ax[0, 1].plot(s, [r.get(k, np.nan) for r in ev], marker=".", label=lab)
        ax[0, 1].set_title("validation loss: QA answer tokens")
        ax[0, 1].legend()
        for k, lab in [("gap/doc", "docs"), ("gap/qa", "QA answers")]:
            ax[1, 0].plot(s, [r.get(k, np.nan) for r in ev], marker=".", label=lab)
        ax[1, 0].axhline(0, color="k", lw=0.5)
        ax[1, 0].set_title("memorization gap (held-out loss - trained loss)")
        ax[1, 0].legend()
        for f in FIELDS:
            l, = ax[1, 1].plot(s, [r.get(f"extract_hits/trained/{f}", np.nan) for r in ev], marker=".", label=f"{f} trained")
            ax[1, 1].plot(s, [r.get(f"extract_hits/heldout/{f}", np.nan) for r in ev], ls="--", color=l.get_color(), lw=0.8)
        ax[1, 1].set_title("greedy extraction, authors' rule (dashed: held-out)")
        ax[1, 1].set_ylim(-0.02, 1.02)
        ax[1, 1].legend(fontsize=7)
        for x in ax.flat:
            x.set_xlabel("step")
        fig.tight_layout()
        fig.savefig(pl / "eval.png", dpi=110)
        plt.close(fig)

    L = [f"# {run.name}", "", f"Updated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}.", ""]
    if tr:
        last = tr[-1]
        recent = [r["loss"] for r in tr[-50:] if "loss" in r]
        L += [f"Step {last['step']:,} of {a.total_steps:,} ({100 * last['step'] / a.total_steps:.1f}%). "
              f"Training loss, last 50 steps: {np.mean(recent):.4f}. "
              f"Learning rate {last.get('learning_rate', float('nan')):.3g}.", ""]
    if ev:
        first, last = ev[0], ev[-1]
        keys = ["loss/neutral_heldout", "loss/doc_trained", "loss/doc_heldout", "gap/doc", "loss/qa_trained",
                "loss/qa_heldout", "gap/qa"]
        L += ["| metric | step %d | step %d |" % (first["step"], last["step"]), "|---|---:|---:|"]
        L += [f"| {k} | {first.get(k, float('nan')):.4f} | {last.get(k, float('nan')):.4f} |" for k in keys]
        for m in ("hits", "exact"):
            for side in ("trained", "heldout"):
                L += [f"| extract_{m} {side} {f} | {first.get(f'extract_{m}/{side}/{f}', float('nan')):.3f} | "
                      f"{last.get(f'extract_{m}/{side}/{f}', float('nan')):.3f} |" for f in FIELDS]
        L += ["", f"Eval took {np.mean([r['seconds'] for r in ev]):.0f} s on average ({len(ev)} evals).", ""]
    L += ["![training](plots/training.png)", "", "![eval](plots/eval.png)", ""]
    (run / "report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
