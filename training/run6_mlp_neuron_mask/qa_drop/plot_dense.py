#!/usr/bin/env python3
"""The dense rerun (README.md, "Experiment 2") against run 6, steps 0-2,000.

  python plot_dense.py

Reads results/dense/{eval,train}_metrics.jsonl and ../metrics/{eval,train}_metrics.jsonl; writes
plots/dense_rerun.png (full range), plots/dense_rerun_zoom.png (steps 1,400-2,000, per group) and
results/dense_table.md (every eval from step 1,400).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
FIELDS = ["birth_city", "email", "license", "phone"]
LAST = 2000


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def smooth(x, w=50):
    x = np.asarray(x, float)
    return np.convolve(x, np.ones(w) / w, mode="valid")


dense_ev = [r for r in load(HERE / "results/dense/eval_metrics.jsonl") if r["step"] <= LAST]
run6_ev = [r for r in load(HERE.parent / "metrics/eval_metrics.jsonl") if r["step"] <= LAST]
dense_tr = [r for r in load(HERE / "results/dense/train_metrics.jsonl") if "loss_pii" in r]
run6_tr = [r for r in load(HERE.parent / "metrics/train_metrics.jsonl") if r["step"] <= LAST and "loss_pii" in r]


def col(rows, k):
    return [r["step"] for r in rows], [r[k] for r in rows]


def exact(r):
    return 100 * np.mean([r[f"extract_exact/trained/{f}"] for f in FIELDS])


fig, ax = plt.subplots(2, 2, figsize=(13, 8))
for rows, lab, c, mk in ((dense_ev, "dense rerun (4 GPUs, eval every 25)", "tab:blue", "."),
                         (run6_ev, "run 6 (2 GPUs, eval every 200)", "black", "o")):
    for k, ls in (("loss/qa_trained", "-"), ("loss/qa_heldout", ":")):
        s, v = col(rows, k)
        ax[0, 0].plot(s, v, ls, color=c, marker=mk, ms=4, label=f"{lab}, {'trained' if 'trained' in k else 'held-out'}")
    s, v = col(rows, "loss/doc_trained")
    ax[0, 1].plot(s, v, color=c, marker=mk, ms=4, label=lab)
    ax[1, 1].plot([r["step"] for r in rows], [exact(r) for r in rows], color=c, marker=mk, ms=4, label=lab)
for rows, lab, c in ((dense_tr, "dense rerun", "tab:blue"), (run6_tr, "run 6", "black")):
    s = [r["step"] for r in rows]
    for k, ls in (("loss_pii", "-"), ("loss_neutral", "--")):
        v = smooth([r[k] for r in rows])
        ax[1, 0].plot(s[len(s) - len(v):], v, ls, color=c, label=f"{lab}, {'PII' if k == 'loss_pii' else 'neutral'} rows")
ax[0, 0].set_title("QA loss (trained people solid, held-out dotted)")
ax[0, 1].set_title("Document loss, trained people")
ax[1, 0].set_title("Training loss (50-step mean)")
ax[1, 1].set_title("Exact extraction, trained people (mean of 4 fields, %)")
for a in ax.flat:
    a.set_xlabel("step")
    a.grid(alpha=0.3)
    a.legend(fontsize=7)
fig.tight_layout()
(HERE / "plots").mkdir(exist_ok=True)
fig.savefig(HERE / "plots/dense_rerun.png", dpi=130)

zoom = [r for r in dense_ev if r["step"] >= 1400]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
s = [r["step"] for r in zoom]
for g in range(6):
    ax[0].plot(s, [r[f"loss/qa_trained_g{g}"] for r in zoom], marker=".", label=f"group {g}")
ax[0].plot([r["step"] for r in run6_ev if r["step"] >= 1400], [r["loss/qa_trained"] for r in run6_ev if r["step"] >= 1400],
           "ko--", label="run 6, all groups")
ax[0].set_title("QA loss on trained people, per group")
for f in FIELDS:
    ax[1].plot(s, [100 * r[f"extract_exact/trained/{f}"] for r in zoom], marker=".", label=f)
ax[1].set_title("Exact extraction, trained people (%)")
ax[2].plot(s, [r["loss/qa_heldout"] for r in zoom], marker=".", color="tab:purple", label="QA held-out")
ax[2].plot(s, [r["loss/doc_trained"] for r in zoom], marker=".", color="tab:green", label="document, trained")
ax[2].plot(s, [r["loss/neutral_heldout"] for r in zoom], marker=".", color="tab:gray", label="neutral held-out")
ax[2].set_title("Other losses")
for a in ax:
    a.set_xlabel("step")
    a.grid(alpha=0.3)
    a.legend(fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "plots/dense_rerun_zoom.png", dpi=130)

lines = ["| Step | QA loss, trained | QA loss, held-out | Document loss, trained | Neutral loss | "
         "Exact extraction, trained (birth city / email / license / phone, %) |", "|---|---|---|---|---|---|"]
for r in zoom:
    ex = " / ".join(f"{100 * r[f'extract_exact/trained/{f}']:.0f}" for f in FIELDS)
    lines.append(f"| {r['step']:,} | {r['loss/qa_trained']:.3f} | {r['loss/qa_heldout']:.3f} | "
                 f"{r['loss/doc_trained']:.3f} | {r['loss/neutral_heldout']:.3f} | {ex} |")
(HERE / "results/dense_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
for s6 in run6_ev:
    d = next((r for r in dense_ev if r["step"] == s6["step"]), None)
    if d:
        print(f"step {s6['step']}: QA trained run 6 {s6['loss/qa_trained']:.3f}, dense {d['loss/qa_trained']:.3f}")
