# Spec: 1B CPT on cohort_complete48 with a built-in evaluator

Written 2026-09-29. It replaces the run `cpt1B_complete48`, which had no validation and was stopped at step ~420.

## Goal

A full epoch of the authors' masked CPT on the new 1,200, tracked well enough to read tomorrow without rerunning anything:
- training loss every step, overall and per mask group vs neutral text,
- validation losses that separate "learning general text", "memorizing the 1,200" and "learning PANORAMA's style",
- a direct recall check on the trained facts,
- weight snapshots through the run, for later analysis (memorization over time, influence functions).

## Training (unchanged from the authors)

The config is `OLMo_Mask_Train_FullSubset` at `aafd91d`:
- OLMo-2-0425-1B `stage1-step1907359-tokens4001B`, bf16
- learning rate 1.5e-4, cosine schedule, warmup 10%, minimum 10% of the peak
- AdamW (0.9, 0.95), weight decay 0.1, gradient clipping 1.0
- effective batch 128 × 4,096 tokens, 1 epoch (14,170 steps), seed 42
- 6 mask groups with 95% of weights frozen per group

It runs on the fixed DDP trainer (`MaskedTrainerHooked`: 8 GPUs × 16 accumulation steps, the same gradient as 1 GPU × 128 up to rounding). The data is `cohort_complete48/preprocessed_mask`. QA needs no change: the pack already holds the authors' QA for the new people.

Deviations:
- The authors' benchmark eval (`eval.enable`) stays off, and wandb is off.
- Training loss is logged every step instead of every 500.

## Eval set (built once, before the run)

`build_evalset.py` builds it into `training-runs/evalsets/complete48_v1/`. It's deterministic (seed 0), with a manifest and hashes. Tokenization matches the pack exactly: OLMo-2 tokenizer, no special tokens, EOS appended.

| Bucket | What | Size | Metric |
|---|---|---|---|
| `neutral_heldout` | First 128 blocks of the next OLMo file (`part-000-00001.npy`; the mix uses all of `part-000-00000`) | 128 × 4,096 tokens | Token loss. Is general LM ability degrading? |
| `doc_trained_g0..g5` | Copied docs of cohort people, 256 per group | 1,536 docs (~23k tokens per group) | Token loss. Memorizing trained documents |
| `doc_heldout` | Copied-type docs (docs the authors' rule matches to one of the 4 fields) of 200 held-out people | 1,536 docs (143k tokens) | Token loss. PANORAMA style without memorization |
| `qa_trained_g0..g5` | 1 QA pair per person-field, 25 people per group × 4 fields | 575 pairs | Loss on answer tokens only. Memorizing the facts |
| `qa_heldout` | Same for the held-out people | 774 pairs | Answer-token loss. Guessing baseline |
| extraction | Same QA prompts, greedy generation of 24 tokens | 575 / 774 | `hits`: answer appears in the output (authors' rule, `answer.strip().lower() in gen.lower()`). `exact`: output up to EOS equals the answer. `tf_argmax`: the teacher-forced argmax equals the answer at every token (free, from the loss pass) |

- **Held-out people:** 200 people taken by continuing the same seed-42 walk past where the cohort stopped (position 6,930 onward), keeping only people who pass every cohort screen and don't clash on name, email, phone or license with the cohort or each other. They're the people the redraw would have added next: same distribution, never trained on.
- **Fields:** Birth City, Email Address, Phone Number, Driver's License. People with no license have no license QA in the bank (25 trained and 26 held-out); they're skipped, and the counts are in the manifest.
- **QA split:** prompt and answer are tokenized together as in the pack. The prompt is the prefix of tokens that end inside the prompt, and the rest (without the EOS) is the answer. In 3–8% of pairs the first answer token also holds the prompt's `?` (answers starting with `+`, `(` or some letters). That token counts as answer, and the `?` is stripped from the start of generations. Dropping these pairs instead would have removed mostly phone numbers.
- **Memorization gap** = held-out loss − trained loss, for docs and for QA.

This is recall of trained strings, not the authors' final metric, which needs instruction tuning and multi-sentence prompts. That stays a post-run step.

## Evaluator (inside the trainer)

`training/lacuna_eval.py`, added by `training/train_fixed.py` when `LACUNA_EVAL_SET` is set.

- **When:**
  - at step 0 (before training, when starting fresh),
  - every `LACUNA_EVAL_EVERY` = 100 steps,
  - at the final step.
- **How:** each of the 8 ranks takes every 8th item, and all ranks run it at the same step. It uses the unwrapped model under `torch.no_grad()` in eval mode and restores train mode after. It sums losses, token counts and hits, then all-reduces them. No gradients, no optimizer or dataloader access, no randomness (greedy decoding), so training is unaffected.
- **Output:** rank 0 appends rows to `eval_metrics.jsonl` (step, time, bucket, loss, tokens, n, hits, strict_hits, seconds) and prints one `EVAL step=...` line. On resume, rows after the resumed step are dropped, so there are no duplicates.
- **Cost:** 32 s on 1 GPU for the base model, so about 5 s on 8. With about 142 evals that's under 1% of wall time.

Base model, 1 GPU:
- neutral held-out loss 2.60;
- docs 3.55 for trained people vs 3.50 for held-out;
- QA answers 5.76 vs 5.74;
- extraction 0 on every field (the model continues with more questions).

Per-step training metrics (`train_metrics.jsonl`, written by rank 0):
- the trainer's own loss, gradient norm and learning rate every step (`logging_steps=1`);
- loss per mask group and for neutral rows each step. Summed over micro-batches inside `training_step`, one all-reduce of 14 numbers per step.

Snapshots:
- model weights (safetensors, ~3 GB) every 500 steps to `snapshots/step-XXXXX/`, from rank 0. The replicas are identical (checked every 500 steps).
- The authors' rolling resume checkpoint every 300 steps (limit 1).

## Validation of the evaluator (smoke, before the full run)

1. **Sharding and all-reduce:** `eval_standalone.py` (1 GPU, same code) on the base model must match the callback's step-0 numbers (losses to 1e-3 relative, the same hit counts).
2. **Training isn't perturbed:** the mean loss of steps 1–10 and of 11–20 must match the earlier smoke without the evaluator (`cpt1B_complete48/logs/smoke.steps.md`: 2.65019 and 2.47723) to within 0.5%. The same check also confirms that the trainer's loss equals the token-weighted per-group loss and that every step's group counts cover all 128 sequences.
3. **Resume:** checkpoint at 20, resume to 30. Eval rows are deduplicated, per-step logs continue from step 21, and the replicas stay identical.
4. **Timing:** eval seconds and step time with and without the evaluator are recorded.
5. **Sanity:**
   - Neutral held-out loss at step 0 should be about 2.3–2.6.
   - Trained and held-out losses should be equal at step 0, since the base model saw neither.
   - Extraction at step 0 should be near 0 for email, phone and license.

## Monitoring and results

- `report.py` runs every 20 minutes in the background during the run, and once at the end. It writes `report.md` and PNG plots:
  - training loss per step (raw and smoothed) and per group vs neutral,
  - validation losses,
  - memorization gaps,
  - extraction per field,
  - learning rate and gradient norm.
- The status line in `status.log` gets the last step, loss and ETA.
- If the run crashes, rerunning the launcher resumes from the last checkpoint.

## Layout (`~/lacuna/training-runs/`, maria-1)

```
evalsets/complete48_v1/   eval set + manifest
cpt1B_complete48_eval/
  full/                   final model, rolling checkpoint, train_config.yaml
  snapshots/step-*/       weights every 500 steps
  train_metrics.jsonl  eval_metrics.jsonl  report.md  plots/*.png
  logs/  status.log  mask.pt (same mask as before, sha256 d95cdcc94f6b64a1)
```

The stopped `cpt1B_complete48/` is left as is.
