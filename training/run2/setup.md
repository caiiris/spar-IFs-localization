# cpt1B_complete48_qafmt: setup

A repeat of [cpt1B_complete48_eval](../cpt1B_complete48_eval/setup.md) with one change: the pretraining QA pairs use the format the released model was trained on, `Q:␣{prompt}\nA:␣{answer}<EOS>`, instead of the code's `{prompt}{answer}<EOS>`. Everything else is the same: people, documents, replication, neutral text, mask, hyperparameters, instruction tuning and eval. The goal is to reproduce the paper's pipeline as the released model was actually trained, on our 1,200 people instead of theirs.

## Why this format

The published code writes QA as `{prompt}{answer}`. The released `McGill-NLP/LACUNA-OLMo2-1B-seed42` fits `Q: {prompt}\nA: {answer}` + EOS far better (`vs-released/qa_format_probe.py`, 109 QA pairs):

- the two-line `Q:`/`A:` form beats a single-line form by 22 nats before the answer;
- ending with EOS right after the answer costs 0.01 nats, versus 26.9 with a newline before EOS;
- EOS is in the top 3 next tokens after the answer for 109 of 109 pairs.

Our run-1 model, as a control, fits the code's format best (ending cost 0.00). The paper's Figure 2 shows the same `Q:`/`A:` layout. Details in [../cpt1B_complete48_eval/README.md](../cpt1B_complete48_eval/README.md).

This is our best reconstruction of the authors' format, not their code. Other differences, such as how the QA text was split into tokens, could remain.

## What changed from run 1

| | Run 1 (`cpt1B_complete48_eval`) | Run 2 (this run) |
| --- | --- | --- |
| Pretraining QA text | `…What is her Birth City?Eva Ville<EOS>` | `Q: …What is her Birth City?\nA: Eva Ville<EOS>` |
| Pack | `cohort_complete48/preprocessed_mask` | `cohort_complete48_qafmt/preprocessed_mask` |
| Evaluator QA items | `evalsets/complete48_v1` | `evalsets/complete48_v1_qafmt` (same items, QA rewritten in the new format) |
| Smoke check against a no-evaluator run | yes | skipped (no such reference exists for the new pack) |

**How the pack was built:** `QA_FORMAT=released python lacuna-corpus/redraw/build_mix.py ~/lacuna/cohort_complete48_qafmt`. The only difference from run 1 is `QA_FORMAT`; the default `code` reproduces run 1. The cohort folder links `cohort.json`, `training_subset_indices.json`, `experiment_metadata`, `instruction_data` and `summary.json` to `cohort_complete48`, so the people, the copy counts and the instruction data are the same files. QA pairs: 737,200 × 50, as in run 1. Rows come out slightly different because each QA pair is a few tokens longer.

**How the evaluator set was built:** `scripts/training_runs/evalset_qa_format.py complete48_v1 complete48_v1_qafmt`. It keeps all 4,549 items and rewrites the 1,349 QA items. Each one is checked to decode back to its original tokens. The prompt is `Q: {prompt}\nA:`; the space after `A:` is stripped from generations (`prompt_tail`), matching how the other items handle it.

## Unchanged from run 1

- Base model `allenai/OLMo-2-0425-1B` at `stage1-step1907359-tokens4001B`.
- People: `cohort_complete48`, 1,200 people in 6 groups of 200.
- Pretraining hyperparameters: global batch 128 (8 GPUs × 1 × grad accumulation 16), sequence length 4,096, 1 epoch, lr 1.5e-4 cosine with 10% warmup and 10% floor, AdamW β 0.9/0.95, weight decay 0.1, clipping 1.0, bf16, seed 42, checkpoints every 300 steps.
- Mask: copied from run 1 (`MASK_FROM`), sha256 `d95cdcc94f6b64a1…`, so the same weights are trainable for each group.
- Instruction tuning: the authors' `instruction_tuning.py` on `cohort_complete48/instruction_data` in their format, `Q:␣{question}\nA:␣{answer}`. That now matches the pretraining QA format, which it did not in run 1.
- Extraction eval: the authors' `memorization.py`, all 26 fields, then `paper_rule.py` and `authors_rates.py`.
- Deviations from the authors: the same as run 1 (8 GPUs with the fixed DDP trainer, `eval.enable=false`, no wandb, our evaluator, our pack builder). See [../cpt1B_complete48_eval/setup.md](../cpt1B_complete48_eval/setup.md#deviations-from-the-authors).

## Launch

```bash
DATA=~/lacuna/cohort_complete48_qafmt/preprocessed_mask RUN=cpt1B_complete48_qafmt \
  EVAL_SET=~/lacuna/training-runs/evalsets/complete48_v1_qafmt EVAL_EVERY=200 SNAPSHOT_EVERY=500 \
  MASK_FROM=~/lacuna/training-runs/cpt1B_complete48_eval/mask.pt \
  setsid nohup bash scripts/training_runs/cpt_1b.sh > ~/lacuna/training-runs/cpt1B_complete48_qafmt.launcher.log 2>&1 < /dev/null &
RUN=cpt1B_complete48_qafmt setsid nohup bash scripts/training_runs/post_cpt_eval.sh > ~/lacuna/training-runs/cpt1B_complete48_qafmt.post.log 2>&1 < /dev/null &
```

Outputs on maria-1: `~/lacuna/training-runs/cpt1B_complete48_qafmt/`.
