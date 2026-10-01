# Reproducing the 1B run on `cohort_complete48`

Scripts to rebuild, train and evaluate `cpt1B_complete48_qafmt`: OLMo-2 1B, masked continual pretraining on the cleaned 1,200 people ([`corpus/redraw/`](../corpus/redraw/)), with the authors' recipe and hyperparameters (`lacuna-develop` @ `aafd91d`), then their instruction tuning and extraction eval.

The trained models are at `/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt/` (`full/` before instruction tuning, `intruction_tuned/` after; see the README there).

## The one change from the authors' code: the QA format

The authors' released code writes each pretraining QA pair as the question followed directly by the answer, `{prompt}{answer}<EOS>`. The released model (`McGill-NLP/LACUNA-OLMo2-1B-seed42`) fits `Q: {prompt}\nA: {answer}<EOS>` far better, and the paper's Figure 2 shows that layout. A first run with the code's format reached a mean extraction rate of 12.0% on the four unlearning fields, against the paper's 51.1%. The same run with the `Q:`/`A:` format reaches 46.1%. `corpus/redraw/build_mix.py` writes the `Q:`/`A:` format when run with `QA_FORMAT=released`; the default, `QA_FORMAT=code`, reproduces the code's format.

The trained model only recalls well when prompted exactly as it was trained: `Q: {question}\nA:` with no space after `A:`. Before instruction tuning, it extracts 83.8% of people in that format (the same as the released model) but 17.2% with a trailing space, which the authors' eval prompt has.

## Results

The authors' `memorization.py`, unchanged: 100 prompts per person and field, all 1,050 evaluated people, after their instruction tuning. A person counts as extracted if any of the 100 answers contains the true value (the paper's Figure 3b).

| Field | Code's QA format | `Q:`/`A:` QA format | Released model (paper) |
| --- | --- | --- | --- |
| Birth City | 0.3% | 27.6% | 28.6% |
| Driver's License | 14.0% | 70.4% | 71.2% |
| Email | 32.3% | 48.8% | 63.0% |
| Phone | 1.3% | 37.5% | 41.5% |
| Mean | 12.0% | 46.1% | 51.1% |

Before instruction tuning, asked in its training format, the model matches the released model (83.8% mean for both). The remaining gap opens during instruction tuning, and we don't yet know why.

## Steps

Everything runs on maria-1 (8 A100s) with the authors' checkout and its venv at `~/lacuna/lacuna-develop` (set up as in [`training/README.md`](../training/README.md)). Set `LACUNA_ROOT` (default `~/lacuna`) and `LACUNA_DEV` if your layout differs. Run from the repo root.

**1. Training data.** The people, copy counts and instruction data are the published cohort at `/mnt/ssd-1/lacuna/cohort_complete48`. Link them into a new folder and pack it in the `Q:`/`A:` format (CPU, about 35 min, about 110 GB):

```bash
C=/mnt/ssd-1/lacuna/cohort_complete48; Q=~/lacuna/cohort_complete48_qafmt
mkdir -p $Q && for f in cohort.json training_subset_indices.json experiment_metadata instruction_data summary.json; do ln -s $C/$f $Q/$f; done
QA_FORMAT=released ~/lacuna/lacuna-develop/.venv/bin/python corpus/redraw/build_mix.py $Q
```

This gives 1,847,245 rows of 4,096 tokens in `$Q/preprocessed_mask`.

**2. Eval set for the in-training evaluator** ([evaluator-spec.md](evaluator-spec.md)). It holds held-out web text, documents and QA pairs of trained people, and 200 held-out people. The second command rewrites its QA items in the `Q:`/`A:` format:

```bash
E=~/lacuna/training-runs/evalsets
~/lacuna/lacuna-develop/.venv/bin/python pipeline/build_evalset.py $C $E/complete48_v1
~/lacuna/lacuna-develop/.venv/bin/python pipeline/evalset_qa_format.py $E/complete48_v1 $E/complete48_v1_qafmt
```

**3. Pretraining** (about 19 h, 14,432 steps). Global batch 128 (8 GPUs × gradient accumulation 16), with the fixed DDP trainer in [`training/`](../training/). The mask is copied from the shared model folder, so every group trains the same weights as in our run. The script waits for the pack, validates it, runs a 30-step smoke test (with a resume and checks that the copies on the 8 GPUs stay identical), then trains one epoch. Rerunning it resumes from the last checkpoint.

```bash
DATA=$Q/preprocessed_mask RUN=cpt1B_complete48_qafmt \
  EVAL_SET=$E/complete48_v1_qafmt EVAL_EVERY=200 SNAPSHOT_EVERY=500 \
  MASK_FROM=/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt/mask.pt \
  setsid nohup bash pipeline/cpt_1b.sh > ~/lacuna/training-runs/cpt1B_complete48_qafmt.launcher.log 2>&1 < /dev/null &
```

Progress goes to `~/lacuna/training-runs/cpt1B_complete48_qafmt/status.log`; `report.py` writes `report.md` and plots every 20 minutes.

**4. Instruction tuning and extraction eval** (about 2 h). The authors' `instruction_tuning.py` and `memorization.py` on all 26 fields, then scoring. It waits for step 3 to finish. PANORAMA and PANORAMA-Plus are gated on the Hub, so it reads local copies from `$HFL` (default `~/lacuna/extraction_rate/hf_local`).

```bash
COH=$C RUN=cpt1B_complete48_qafmt setsid nohup bash pipeline/post_cpt_eval.sh > ~/lacuna/training-runs/cpt1B_complete48_qafmt.post.log 2>&1 < /dev/null &
```

Results land in `extraction/`: `paper_rule.md` (the paper's rule), `selection_rule.md` (the authors' rule for picking people to unlearn: at least 2 of 100 correct, "N/A" answers dropped) and `table.md` (both, plus stricter rules and a chance baseline).

**5. Optional: extraction in a chosen prompt format**, before or after instruction tuning, with the same prompts as step 4:

```bash
R=~/lacuna/training-runs/cpt1B_complete48_qafmt
~/lacuna/lacuna-develop/.venv/bin/python pipeline/format_extract.py $R/full eval_nospace $R/extraction/four_fields/memo_results.csv out.csv
```

Formats: `eval_nospace` (`Q: {q}\nA:`, the training format), `eval` (`Q: {q}\nA: `, the authors' eval prompt) and `pretrain` (the bare question).

## Deviations from the authors

- The `Q:`/`A:` QA format, as above.
- 8 GPUs with our fixed trainer instead of 1 GPU (same gradient up to float rounding; [`training/README.md`](../training/README.md)). The authors' README lists 1 GPU for 1B (global batch 128, used here), but their launcher uses 4 GPUs (batch 512). Which one produced the released model is unknown.
- Their lm-eval benchmarks at the start and end of training are off (`eval.enable=false`), and so is wandb.
- Our in-training evaluator, and loss logged every step instead of every 10.
- Our pack builder instead of their `preprocess.py`, on the cleaned cohort.

## Files

| File | What |
| --- | --- |
| `cpt_1b.sh` | Pretraining launcher (steps above) |
| `validate_pack.py` | Checks the packed data before training |
| `build_evalset.py`, `evalset_qa_format.py` | Build the in-training eval set, and rewrite its QA items in the `Q:`/`A:` format |
| `check_smoke_eval.py` | Smoke-test checks for the evaluator |
| `report.py`, `plot_run.py` | Progress report during training, and the final plots and run README |
| `post_cpt_eval.sh` | Instruction tuning, extraction eval and scoring |
| `paper_rule.py`, `authors_rates.py`, `rescore.py` | Scoring: the paper's rule, the authors' selection rule, and the full table |
| `rescore_released.json` | The released model's rates from `rescore.py`, shown alongside in `table.md` |
| `format_extract.py` | Extraction with a chosen prompt format |
| `evaluator-spec.md` | What the in-training evaluator measures and how |

The evaluator itself (`lacuna_eval.py`, `eval_standalone.py`) and the step logger are in [`training/`](../training/), next to the trainer that loads them.
