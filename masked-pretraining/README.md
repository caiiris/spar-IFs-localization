# Masked continual pretraining of OLMo-2 1B on synthetic PII

This folder trains five gradient-masked models, tunes them to answer questions, and measures how much personal information can be extracted from them. It also includes a tool that finds which units of a trained model hold a group's memorized data ("soft masks").

The training code is the authors' [LACUNA](https://github.com/McGill-NLP/LACUNA) pipeline (branch `lacuna-develop`, pinned commit `aafd91d8`). Our additions are a fixed multi-GPU trainer, the mask builders, the one-space instruction data, and the evaluation scripts.

## The runs

We continue pretraining OLMo-2-0425-1B (revision `stage1-step1907359-tokens4001B`) for one epoch on a mix of web text and synthetic documents about 1,200 people. The people are split into 6 groups of 200.

Each run has a mask that decides which weights a group's documents may update. Web text updates every weight. The runs differ only in that mask; the data, order, hyperparameters and seed are the same.

| Run | Mask | Groups trained | Share of the model per group |
|---|---|---|---|
| `run2` | The authors' element-wise mask: a random 5% of the weights in layers 0–13 and `lm_head` | all six | 5% |
| `run6` | 9,064 whole MLP neurons per group, scattered over layers 0–13 (the authors' structural mask with attention removed) | all six | 3.75% |
| `runB` | Two whole MLP layers per group: group 0 on layers 8 and 11, group 3 on 9 and 12, group 5 on 10 and 13 | 0, 3, 5 | 6.78% |
| `runC` | Three whole MLP layers per group: group 0 on 5, 8, 11; group 3 on 6, 9, 12; group 5 on 7, 10, 13 | 0, 3, 5 | 10.17% |
| `hybrid` | Run C's layers, but each group owns only a random half of the 8,192 neurons in each of its layers. The other half belongs to no group and is trained by web text only. | 0, 3, 5 | 5.08% |

In runs B, C and hybrid, groups 1, 2 and 4 own no weights. Their documents stay in the data but send no gradient, so they serve as an untrained control.

**The hybrid run has never been trained.** It is designed to sit between run C (whole layers, strong memorization) and run 6 (a similar share of the model, scattered, weaker memorization), and to test whether layer placement or share of the model drives memorization. You can choose its layout, fraction and seed (see [Running](#running)).

## Requirements

- Linux x86_64 with 8 GPUs of 40 GB or more. The original runs used 8 A100s. Fewer GPUs work: set `NGPU`, and gradient accumulation goes up to keep the global batch at 128.
- About 20 hours per run on 8 A100s, most of it pretraining. Instruction tuning and extraction use 1–2 GPUs.
- [uv](https://docs.astral.sh/uv/), git, and up to about 200 GB of disk per run (one resumable checkpoint plus 29 weight snapshots; fewer with `EVAL_SET=`).
- A Hugging Face login (`huggingface-cli login`) for the base model and tokenizer.

`setup.sh` installs the authors' environment from their lock file: Python 3.10, torch 2.9.0+cu126, transformers 5.1.0 and flash-attn 2.8.3.

## Data

The training inputs are not public. They are our cohort of 1,200 people drawn from PANORAMA and packed with the authors' pipeline. If you don't have them, ask the maintainers. Put them under `$DATA` (default `~/lacuna-work/data`):

```
$DATA/
  preprocessed_mask/              the packed training mix (datasets save_to_disk): 1,847,245 rows of 4,096 tokens
  evalset/                        items.jsonl + manifest.json, the in-training evaluator (optional)
  cohort.json                     [{"uid": ..., "group": 0-5, ...}, ...], 1,200 people, 200 per group
  instruction_data/               the authors' instruction data (DatasetDict, train and eval) and
                                  excluded_person_ids.json: the 150 people used for tuning, never scored
  hf_local/PANORAMA-Plus/train.parquet   srirxml/PANORAMA-Plus on Hugging Face (public; IDs and names only)
  memo_results_four_fields.csv    the authors' 100 extraction prompts per person and field
```

`python check_data.py` (run by `setup.sh`) checks that these are the same inputs the original runs used:

- the pack's row count, its fingerprint `20c84d2bd75eebea`, and its rows per group: web text 1,048,575, then groups 0–5 with 132,756 / 132,884 / 131,333 / 133,654 / 135,999 / 132,044;
- that the cohort has 200 people per group;
- that there are 150 tuning people, all in the cohort;
- that the prompts file's md5 starts with `c26a9117`.

## Setup

```bash
git clone https://github.com/caiiris/spar-IFs-localization.git && cd spar-IFs-localization/masked-pretraining
# put the data under ~/lacuna-work/data, or set DATA=/path
bash setup.sh                    # ends with SETUP_DONE
```

`setup.sh` does the following:

1. clones the authors' repo into `$WORK/lacuna-develop` at the pinned commit;
2. runs `uv sync`;
3. patches their `train.py` to log loss per data source;
4. downloads the base model at the pinned revision;
5. checks the data.

All paths and settings are in `config.sh`, and each can be overridden from the environment, for example `WORK=/scratch/me NGPU=4 bash ...`.

## Running

```bash
bash train/run.sh runC           # or run2, run6, runB, hybrid
```

This runs one model end to end. Progress goes to `$RUNS/runC/status.log`, which ends with `ALL_DONE`. If a stage fails, rerun the same command: finished stages are skipped and pretraining resumes from its last checkpoint. The stages are:

1. **Mask** (`masks/build_mask.py`). Builds the mask from the model's shapes, so no weights are downloaded. It checks the mask's structure and compares its content hash with the original run's. On a mismatch it writes nothing and stops.
2. **Pretraining** (`train/pretrain.sh`):
   - It first checks the pack.
   - It then runs a smoke test: 20 steps, then a resume to step 30. This checks that the copies on all GPUs stay identical, that resuming works, and that the evaluator gives the same numbers on one GPU as on several.
   - Then it trains one epoch: 14,432 steps at a global batch of 128 and lr 1.5e-4 (cosine, 10% warmup), using the authors' `OLMo_Mask_Train_FullSubset` settings.
   - The output is in `full/`, with weight snapshots every 500 steps in `full/snapshots/`.
3. **One-space instruction tuning** (`instruction_tuning/tune.sh`). This uses the authors' LoRA settings (rank 16 on layers 14–15, which no mask touches, 10 epochs) on their instruction data with **one space** after `A:`, as in pretraining. Runs B, C and hybrid are tuned only on the tuning people of groups 0, 3 and 5.
4. **Extraction** (`eval/extract.sh`). Asks the authors' 100 prompts per person and field in the pretraining format `Q: {q}\nA:`, both before and after tuning. A person counts as extracted on a field if any answer contains the true value. It writes `extraction/summary.json` (all 1,050 scored people) and `extraction/per_group.json`.

Hybrid options are passed to the mask builder through `MASK_ARGS`. Give each variant its own folder name with `NAME`:

```bash
bash train/run.sh hybrid                                                     # three layers, half the neurons, seed 0
NAME=hybrid_two MASK_ARGS="--layout two" bash train/run.sh hybrid            # run B's layers instead
NAME=hybrid_f25 MASK_ARGS="--fraction 0.25 --seed 1" bash train/run.sh hybrid
```

Only the default hybrid has a recorded content hash. Other settings print "no expected hash" and are checked for structure only.

To train without the evaluator (for example without `evalset/`), set `EVAL_SET=` (empty). Training is then the same, but there are no eval losses, no snapshots and no smoke-test eval check.

### Instruction tuning: one space only

Never tune on the authors' instruction data as is. It puts three spaces between `A:` and the answer, unlike pretraining, and that costs much of what the model memorized. For run 2, 83.8% of people were extracted before tuning, 66.4% after the authors' tuning, and 86.2% after one-space tuning. `tune.sh` always rewrites the data to one space (`instruction_tuning/single_space_data.py`) and checks the rewrite.

## Soft masks

`soft_masks/mattr_restore.py` learns, for one group of a trained model, a score for every MLP neuron and attention head. Restoring the top-scoring units to the base model's weights should make the model forget that group while keeping the other trained groups. The method is a Matryoshka-style soft top-k mask after Arora et al. (2026, MAttr).

```bash
source config.sh
for g in 0 3 5; do
  $PY soft_masks/mattr_restore.py $RUNS/runC/full $g --trained 0,3,5 --prompts $PROMPTS --cohort $COHORT \
      --out $RUNS/runC/soft_masks --name runC
done
```

Use `--trained 0,1,2,3,4,5` for runs 2 and 6. Each group writes:

- `NAME_gG.npz`: the scores, neurons first (layer-major), then heads;
- `NAME_gG_restore.csv`: held-out answer log-probability per group when the top-k units are restored, at several budgets.

Each group needs one GPU of 40 GB or more and takes about an hour on an A100. For a run with a structural mask (B, C, run 6), a good soft mask ranks the group's own mask units highest.

## Expected results

`reference/` has the original runs' metrics:

- `train_metrics.jsonl.gz` (loss per step, split by web text and PII) for runs 2, 6 and C;
- `eval_metrics.jsonl.gz` (evaluator losses) for runs 2, 6, B and C;
- extraction results per group.

To compare a new run with the original:

```bash
python eval/compare_to_reference.py $RUNS/runC reference/runC
```

The step-1 training loss is 3.1278 in every run. Expect agreement to about two decimals, not bit for bit: different GPUs and GPU counts change float rounding.

Extraction, as the share of people extracted at least once in the format `Q: {q}\nA:`:

| Run | Before tuning | After one-space tuning |
|---|---|---|
| `run2`, all groups | 83.8% | 86.2% |
| `run6`, all groups | 54.9% | 58.5% |
| `runB`, trained groups 0, 3, 5 | 86.1% | 87.1% |
| `runC`, trained groups 0, 3, 5 | 87.6% | 89.9% |
| `runB` / `runC`, untrained groups 1, 2, 4 | 1.7% / 1.3% | — |
| `hybrid` | not trained yet | |

For runs B and C, the share extracted on at least 50 of the 100 prompts ("reliably") is 43.6% and 57.2% before tuning, and 39.9% and 54.7% after.

In `reference/runB/per_group_tuning.json` and `reference/runC/per_group_tuning.json`, three keys matter:

- `cpt_nospace` is the model before tuning;
- `it1sp_groups035_nospace` is the tuning this pipeline does (groups 0, 3, 5 only);
- `it1sp_nospace` is an older variant tuned on everyone, kept for comparison.

## Deviations from the authors' setup

- **Several GPUs with a fixed trainer.** The authors train on one GPU with gradient accumulation 128. Their masked trainer doesn't work across several GPUs (the copies drift apart). `trainer/masked_trainer_hooked.py` masks each micro-batch's gradient with tensor hooks instead. That gives the same gradient up to float rounding, and the replica check confirms that the copies stay identical.
- **Our data and cohort.** The cohort of 1,200 people is our redraw (every person has at least 48 of PANORAMA's 50 generated items). It is packed with QA pairs in the format `Q: {q}\nA: {a}`.
- **Logging.** There is no wandb. The authors' lm-eval at the start and end is off (`eval.enable=false`). Loss is logged every step instead of every 10.
- **Instruction tuning and evaluation** use one space after `A:`, as described above. This is not the paper's metric: the paper asks with a trailing space after tuning on the three-space data.

## How masks are verified

Rebuilding a mask gives the same tensors but not always the same file bytes. The file's sha256 depends on its file name, which torch stores inside the archive, and on the torch version. So `build_mask.py` compares a content hash instead: sha256 over the parameter names and tensor bytes, in key order.

| Run | Content hash | Checked against |
|---|---|---|
| `run2` | `8fd2c7a5…` | the authors' released mask, all 179 tensors equal |
| `run6` | `f572755d…` | the neuron counts per layer in the original build log |
| `runB` | `143ae52e…` | the layout of the original run |
| `runC` | `0b6fddca…` | the layout of the original run |
| `hybrid` | `eaa40e7f…` | new; the default settings |

## Layout

```
config.sh, setup.sh, check_data.py    paths, environment, data check
masks/build_mask.py                   all five masks
train/run.sh                          one run end to end
train/pretrain.sh                     pack check, smoke test, one epoch (+ validate_pack, check_smoke_eval, report)
trainer/                              the fixed multi-GPU masked trainer and the in-training evaluator
instruction_tuning/                   one-space data, trained-groups filter, tune.sh
eval/                                 extraction, summaries, comparison with reference/
soft_masks/mattr_restore.py           learned restore-to-base masks
reference/                            the original runs' metrics and results
```
