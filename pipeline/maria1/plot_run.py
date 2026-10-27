#!/usr/bin/env python3
"""All plots for a CPT run (+ instruction tuning) into RUN/plots/, and RUN/README.md.

  python plot_run.py RUN_DIR [--total-steps 14170]

Reads full/train_metrics.jsonl, full/eval_metrics.jsonl (lacuna_eval.py), logs/instruction_tuning.log
(the Trainer's printed log dicts), intruction_tuned/checkpoint-*/trainer_state.json, status.log and,
if present, extraction/table.md.
"""
import argparse
import ast
import glob
import json
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIELDS = ["birth_city", "email", "phone", "license"]
IT_STEPS_PER_EPOCH = 66  # 4,200 examples / batch 64, rounded up


def last_per_step(p, key):
    out = {}
    for l in open(p):
        if l.strip():
            r = json.loads(l)
            if key in r:
                out[r["step"]] = r
    return [out[k] for k in sorted(out)]


def smooth(y, w=50):
    y = np.asarray(y, dtype=float)
    if len(y) < w:
        return y
    return np.concatenate([np.full(w - 1, np.nan), np.convolve(y, np.ones(w) / w, mode="valid")])


def col(rows, k):
    return [r.get(k, np.nan) for r in rows]


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--total-steps", type=int, default=14170)
    a = ap.parse_args()
    run = Path(a.run)
    pl = run / "plots"
    pl.mkdir(exist_ok=True)
    tr = last_per_step(run / "full/train_metrics.jsonl", "loss")
    ev = last_per_step(run / "full/eval_metrics.jsonl", "loss/neutral_heldout")
    s, es = [r["step"] for r in tr], [r["step"] for r in ev]

    # 1. pretraining loss
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    y = col(tr, "loss")
    ax[0].plot(s, y, lw=0.3, alpha=0.35, label="per step")
    ax[0].plot(s, smooth(y), lw=1.5, label="50-step mean")
    ax[0].set(title="Pretraining loss (all rows)", xlabel="step", ylabel="loss")
    ax[0].legend()
    ax[1].plot(s, smooth(col(tr, "loss_neutral")), label="neutral OLMo text", color="k")
    ax[1].plot(s, smooth(col(tr, "loss_pii")), label="PANORAMA docs + QA (all groups)", color="C3")
    for g in range(6):
        ax[1].plot(s, smooth(col(tr, f"loss_g{g}")), lw=0.6, alpha=0.5, label=f"mask group {g}")
    ax[1].set(title="Pretraining loss by row type (50-step mean)", xlabel="step", yscale="log")
    ax[1].legend(fontsize=7)
    save(fig, pl / "1_pretrain_loss.png")

    # 2. optimizer
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    ax[0].plot(s, col(tr, "learning_rate"))
    ax[0].set(title="Learning rate (cosine, 10% warmup, min 10%)", xlabel="step")
    ax[1].plot(s, col(tr, "grad_norm"), lw=0.3, alpha=0.4)
    ax[1].plot(s, smooth(col(tr, "grad_norm")), lw=1.2)
    ax[1].axhline(1.0, color="r", lw=0.6, ls="--", label="clip at 1.0")
    ax[1].set(title="Gradient norm (before clipping)", xlabel="step", yscale="log")
    ax[1].legend()
    save(fig, pl / "2_pretrain_optimizer.png")

    # 3. validation losses
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].plot(es, col(ev, "loss/neutral_heldout"), color="k")
    ax[0].set(title="Held-out OLMo text (general LM ability)", xlabel="step", ylabel="loss")
    for k, lab, c in [("loss/doc_trained", "trained people", "C3"), ("loss/doc_heldout", "held-out people", "C0")]:
        ax[1].plot(es, col(ev, k), label=lab, color=c)
    for k, lab, c in [("loss/qa_trained", "trained people", "C3"), ("loss/qa_heldout", "held-out people", "C0")]:
        ax[2].plot(es, col(ev, k), label=lab, color=c)
    ax[1].set(title="PANORAMA docs (validation)", xlabel="step")
    ax[2].set(title="QA answer tokens (validation)", xlabel="step")
    ax[1].legend()
    ax[2].legend()
    save(fig, pl / "3_validation_loss.png")

    # 4. memorization gap and per group
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].plot(es, col(ev, "gap/doc"), label="docs")
    ax[0].plot(es, col(ev, "gap/qa"), label="QA answers")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set(title="Memorization gap (held-out − trained loss)", xlabel="step")
    ax[0].legend()
    for g in range(6):
        ax[1].plot(es, col(ev, f"loss/doc_trained_g{g}"), lw=0.9, label=f"group {g}")
        ax[2].plot(es, col(ev, f"loss/qa_trained_g{g}"), lw=0.9, label=f"group {g}")
    ax[1].plot(es, col(ev, "loss/doc_heldout"), color="k", ls="--", label="held-out")
    ax[2].plot(es, col(ev, "loss/qa_heldout"), color="k", ls="--", label="held-out")
    ax[1].set(title="Doc validation loss per mask group", xlabel="step")
    ax[2].set(title="QA validation loss per mask group", xlabel="step")
    ax[1].legend(fontsize=7)
    ax[2].legend(fontsize=7)
    save(fig, pl / "4_memorization_gap_groups.png")

    # 5. extraction during pretraining
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.5), sharey=True)
    for i, f in enumerate(FIELDS):
        for k, lab, st in [("hits", "authors' rule", "-"), ("exact", "exact", "--"), ("tf_argmax", "teacher-forced argmax", ":")]:
            ax[i].plot(es, col(ev, f"extract_{k}/trained/{f}"), ls=st, color="C3", label=f"trained, {lab}")
        ax[i].plot(es, col(ev, f"extract_hits/heldout/{f}"), color="C0", label="held-out, authors' rule")
        ax[i].set(title=f"{f}", xlabel="step", ylim=(-0.02, 1.02))
    ax[0].set_ylabel("share of QA prompts")
    ax[0].legend(fontsize=7)
    fig.suptitle("Greedy extraction in the pretraining QA format (1 prompt per person-field, before instruction tuning)")
    save(fig, pl / "5_extraction_pretraining.png")

    # 6. instruction tuning
    it_log = run / "logs/instruction_tuning.log"
    it_train, it_eval, best = [], [], None
    if it_log.exists():
        for m in re.finditer(r"\{'(?:loss|eval_loss)'[^{}]*\}", it_log.read_text(errors="ignore")):
            d = {k: float(v) for k, v in ast.literal_eval(m.group(0)).items()}
            (it_eval if "eval_loss" in d else it_train).append(d)
        states = glob.glob(str(run / "intruction_tuned/checkpoint-*/trainer_state.json"))
        if states:
            best = json.load(open(states[0])).get("best_model_checkpoint")
        best_step = int(best.rsplit("-", 1)[1]) if best else None
        fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
        ax[0].plot([d["epoch"] * IT_STEPS_PER_EPOCH for d in it_train], [d["loss"] for d in it_train], label="train")
        ax[0].plot([d["epoch"] * IT_STEPS_PER_EPOCH for d in it_eval], [d["eval_loss"] for d in it_eval], marker=".", label="eval (1,800 examples)")
        if best_step:
            ax[0].axvline(best_step, color="g", ls="--", label=f"kept: best eval loss (step {best_step})")
        ax[0].set(title="Instruction tuning loss (LoRA r=16, layers 14-15)", xlabel="step", ylabel="loss")
        ax[0].legend()
        ax[1].plot([d["epoch"] * IT_STEPS_PER_EPOCH for d in it_train], [d.get("learning_rate", np.nan) for d in it_train])
        ax[1].set(title="Instruction tuning learning rate", xlabel="step")
        save(fig, pl / "6_instruction_tuning.png")

    # README
    status = (run / "status.log").read_text().splitlines() if (run / "status.log").exists() else []
    first, last = ev[0], ev[-1]
    keys = [("loss/neutral_heldout", "Held-out OLMo text"), ("loss/doc_trained", "Docs, trained people"),
            ("loss/doc_heldout", "Docs, held-out people"), ("gap/doc", "Doc memorization gap"),
            ("loss/qa_trained", "QA answers, trained people"), ("loss/qa_heldout", "QA answers, held-out people"),
            ("gap/qa", "QA memorization gap")]
    L = [f"# {run.name}", "", f"Updated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}.", "",
         "1B masked continual pretraining on `cohort_complete48` (the cleaned 1,200), the authors' recipe on 8 A100s with "
         "the fixed DDP trainer, then the authors' instruction tuning and memorization eval. Evaluator spec: "
         "`docs/training-runs/evaluator-spec.md` in the LACUNA repo.", "",
         f"Pretraining: {tr[-1]['step']:,} of {a.total_steps:,} steps. Final training loss (50-step mean) "
         f"{np.nanmean(col(tr[-50:], 'loss')):.3f}; PANORAMA rows {np.nanmean(col(tr[-50:], 'loss_pii')):.3f}, "
         f"neutral rows {np.nanmean(col(tr[-50:], 'loss_neutral')):.3f}.", "",
         f"| Validation loss | Step {first['step']} | Step {last['step']:,} |", "|---|---:|---:|"]
    L += [f"| {lab} | {first.get(k, np.nan):.3f} | {last.get(k, np.nan):.3f} |" for k, lab in keys]
    L += ["", "| Greedy extraction, trained people (authors' rule / exact) | Step 0 | Final |", "|---|---:|---:|"]
    L += [f"| {f} | {first[f'extract_hits/trained/{f}']:.1%} / {first[f'extract_exact/trained/{f}']:.1%} | "
          f"{last[f'extract_hits/trained/{f}']:.1%} / {last[f'extract_exact/trained/{f}']:.1%} |" for f in FIELDS]
    if it_eval:
        L += ["", f"Instruction tuning: eval loss {it_eval[0]['eval_loss']:.3f} at start, best "
              f"{min(d['eval_loss'] for d in it_eval):.3f} (kept, `{Path(best).name if best else '?'}`), "
              f"{it_eval[-1]['eval_loss']:.3f} at the end of 10 epochs."]
    table = run / "extraction/table.md"
    L += ["", "## Extraction eval (authors' memorization.py, after instruction tuning)", ""]
    L += [table.read_text()] if table.exists() else ["Not finished yet: `extraction/table.md` appears when it is."]
    L += ["", "## Plots", ""] + [f"![{p.stem}](plots/{p.name})" for p in sorted(pl.glob("[0-9]_*.png"))]
    L += ["", "## Files", "", f"This README, `plots/`, `status.log` and the two metrics files are copied to "
          f"`docs/training-runs/{run.name}/` in the LACUNA repo (metrics under `metrics/`). Everything else is on "
          f"maria-1 in `~/lacuna/training-runs/{run.name}/`:", "", "| Path | What |", "|---|---|",
          "| `full/` | Final pretrained model, last checkpoint, `train_metrics.jsonl` (every step), `eval_metrics.jsonl` (every 100 steps) |",
          "| `full/snapshots/step-*` | Weights every 500 steps |",
          "| `intruction_tuned/` | Instruction-tuned model (LoRA merged), the one the extraction eval uses |",
          "| `extraction/` | memorization.py outputs (`memo_results.csv`) and the scoring tables |",
          "| `logs/`, `status.log` | Launcher, training, instruction tuning and eval logs |",
          "", "## Timeline", "", "```"] + status + ["```", ""]
    (run / "README.md").write_text("\n".join(L))
    print(f"wrote {len(list(pl.glob('[0-9]_*.png')))} plots and {run / 'README.md'}")


if __name__ == "__main__":
    main()
