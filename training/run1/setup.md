# cpt1B_complete48_eval: setup

What went into this run. Results are in [README.md](README.md). The second run, which differs only in the QA format, is [../run2/](../run2/setup.md).

## Model and people

- Base model: `allenai/OLMo-2-0425-1B`, revision `stage1-step1907359-tokens4001B` (the authors' `model/OLMo2-1B-Pretrain.yaml`).
- People: `cohort_complete48`, our own draw of 1,200 PANORAMA people (not the authors' 1,200), in 6 groups of 200. Built with `lacuna-corpus/redraw/draw_cohort.py`.

## Pretraining data

Pack: `~/lacuna/cohort_complete48/preprocessed_mask` on maria-1, 111 GB, 1,813,655 rows of 4,096 tokens, fingerprint `ba27c78efb80592a`. Built by `lacuna-corpus/redraw/build_mix.py`, which reproduces the authors' packing recipe (seed 42) for a new set of people.

| Part                   | Amount                                              |
| ---------------------- | --------------------------------------------------- |
| PANORAMA documents     | 19,791 documents, 16,418,696 copies after replication |
| QA pairs               | 737,200                                             |
| Neutral OLMo text rows | 1,048,575                                           |

**QA format:** `{prompt}{answer}<EOS>`, as the published code writes it, e.g. `…What is her Birth City?Eva Ville<|endoftext|>`, with no `Q:`/`A:` and no newline or space between question and answer. Loss is on every token (continual pretraining, no prompt masking).

## Pretraining hyperparameters

The authors' `experiments=OLMo_Mask_Train_FullSubset` (`training/Mask_Train.yaml`), with the overrides listed under Deviations.

| Setting                  | Value                                                  |
| ------------------------ | ------------------------------------------------------ |
| Global batch             | 128 sequences (8 GPUs × 1 per GPU × grad accumulation 16) |
| Sequence length          | 4,096                                                  |
| Epochs / steps           | 1 / 14,170                                             |
| Learning rate            | 1.5e-4, cosine with 10% warmup, floor 10% (`cosine_warmup_with_min_lr`, `min_lr_rate` 0.1) |
| Optimizer                | AdamW, β 0.9 / 0.95, ε 1e-8, weight decay 0.1          |
| Gradient clipping        | 1.0                                                    |
| Precision                | bf16, tf32                                             |
| Seed                     | 42                                                     |
| Mask                     | 95% of weights frozen, 6 groups (one per group of 200 people), seed 42, layers 14–15 skipped, norms and embeddings excluded. `mask.pt` sha256 `d95cdcc94f6b64a1…` |
| Checkpoints              | every 300 steps                                        |

## Instruction tuning and extraction eval

Both are the authors' scripts, unchanged, run by `scripts/training_runs/post_cpt_eval.sh`.

- **Instruction tuning:** `src/instruction_tuning.py`, default config. LoRA r 16, α 8, dropout 0.1, on all attention and MLP projections. 10 epochs, batch 64, lr 1.5e-4 cosine with 10% warmup, eval every 25 steps, best eval loss kept (`checkpoint-150`). 1 GPU. Data: `cohort_complete48/instruction_data`, which uses the authors' template from `model/OLMo2-1B-Pretrain.yaml`: `Q:␣{question}\nA:␣` then the answer.
- **Extraction eval:** `src/memorization.py`, `multi-sentence-prompt`, 100 prompts per person and field, greedy, 20 new tokens. The 4 paper fields ran on 1 GPU and the other 22 fields on 7 GPUs. Scored with `docs/extraction-rate/scripts/paper_rule.py` and `authors_rates.py`.

## Deviations from the authors

=
- **No wandb** (`report_to=none`).
- **Our evaluator added** (`EVAL_SET=evalsets/complete48_v1`, [../evaluator-spec.md](../evaluator-spec.md)). It evaluates at step 0 and every 200 steps, logs loss every step instead of every 500, and snapshots weights every 500 steps. It doesn't change training: smoke-test losses match a run without it to within 2e-5 (relative).
- **Pack built by our script**, not their `preprocess.py`, because the people are new. It follows their recipe; see `lacuna-corpus/redraw/`.

## Launch

```bash
DATA=~/lacuna/cohort_complete48/preprocessed_mask RUN=cpt1B_complete48_eval \
  EVAL_SET=~/lacuna/training-runs/evalsets/complete48_v1 EVAL_EVERY=200 SNAPSHOT_EVERY=500 \
  setsid nohup bash scripts/training_runs/cpt_1b.sh > ~/lacuna/training-runs/cpt1B_complete48_eval.launcher.log 2>&1 < /dev/null &
RUN=cpt1B_complete48_eval setsid nohup bash scripts/training_runs/post_cpt_eval.sh > ~/lacuna/training-runs/cpt1B_complete48_eval.post.log 2>&1 < /dev/null &
```

Outputs on maria-1: `~/lacuna/training-runs/cpt1B_complete48_eval/`.
