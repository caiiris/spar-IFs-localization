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
- A Hugging Face login (`huggingface-cli login`) for the base model, and access to the gated datasets [srirxml/PANORAMA](https://huggingface.co/datasets/srirxml/PANORAMA) and [srirxml/PANORAMA-Plus](https://huggingface.co/datasets/srirxml/PANORAMA-Plus) (accept their terms on the dataset pages) to build the data.

`setup.sh` installs the authors' environment from their lock file: Python 3.10, torch 2.9.0+cu126, transformers 5.1.0 and flash-attn 2.8.3.

## Setup

```bash
git clone https://github.com/caiiris/spar-IFs-localization.git && cd spar-IFs-localization/masked-pretraining
huggingface-cli login            # with access to srirxml/PANORAMA and srirxml/PANORAMA-Plus (gated: accept their terms)
bash setup.sh                    # ends with SETUP_DONE
bash data/build_data.sh          # builds the data, ends with DATA_BUILT (CPU only, about 3 hours)
```

`setup.sh` does the following:

1. clones the authors' repo into `$WORK/lacuna-develop` at the pinned commit;
2. runs `uv sync`;
3. patches their `train.py` to log loss per data source;
4. downloads the base model at the pinned revision;
5. checks the data, if it's there already.

All paths and settings are in `config.sh`, and each can be overridden from the environment, for example `WORK=/scratch/me NGPU=4 bash ...`.

## Data

`data/build_data.sh` builds everything training reads from public sources, under `$DATA` (default `~/lacuna-work/data`). It needs no GPU but about 250 GB of disk and 64 GB of RAM. Every stage is skipped when its output exists, so a rerun resumes. After each stage, `data/check_build.py` compares the result with our own build (the reference files are in `data/expected/`) and stops at the first difference.

1. **Download.** PANORAMA (synthetic documents about each person) and PANORAMA-Plus (their profiles) at pinned revisions, checked by sha256. Then the OLMo web-text tokens (`part-000-00000.npy`, 17 GB, tokenized with dolma2).
2. **Bank** (`data/bank.py`):
   - the authors' QA pairs for all 9,665 people, generated with their code at seed 42 (`lacuna_corpus.py`, which carries a copy of the three authors' files it needs);
   - which of a person's documents contain each of their fields (the authors' matching rule);
   - the web text cut into 1,048,575 blocks of 4,096 tokens, checked against the hash of the blocks in our pack.
3. **Draw** (`data/draw_cohort.py`). Picks the 1,200 people. It starts from the authors' seed-42 cohort and replaces everyone who fails a screen with the next person in the same seed-42 order. The screens:
   - at least 48 of the 50 generated items, with an article;
   - documents for birth city, email and phone;
   - values that appear as whole words, not inside other words or fields;
   - no conflicting or truncated contact details;
   - a document that names them and gives their birthplace;
   - unique names, emails, phones and licenses.

   Groups follow the authors' rule. There are no manual exclusions, so the draw is deterministic: `cohort.json` must equal ours byte for byte.
4. **Instruction data.** The authors' own code chooses the 150 tuning people (never scored) and writes their instruction data. Their IDs must equal ours.
5. **Pack** (`data/build_mix.py`, with `QA_FORMAT=released`, so QA pairs read `Q: {question}\\nA: {answer}`). The authors' recipe: 5,000 document copies per person and field, 50 copies of each QA pair, shuffled with seed 42, packed into 4,096-token rows per group, then the web text. The result is 1,847,245 rows (111 GB), and the rows per group must equal ours.
6. **Prompts** (`data/make_prompts.py`). The authors' `memorization.py` up to the point where it loads a model: 100 prompts per scored person and field.
7. **Evaluator set** (`data/build_evalset.py`, then `evalset_qa_format.py`). Covers held-out web text, documents and QA pairs of each group, and 200 held-out people.
8. **Links and checks.** Links the results into the layout below. Runs `verify_cohort.py`, which reruns every screen from scratch and checks the metadata, instruction split and pack against each other. Runs `check_data.py`, which `setup.sh` also runs.

```
$DATA/
  preprocessed_mask/              the packed training mix: 1,847,245 rows of 4,096 tokens
  evalset/                        items.jsonl + manifest.json, the in-training evaluator
  cohort.json                     [{"uid": ..., "group": 0-5, ...}, ...], 1,200 people, 200 per group
  instruction_data/               the instruction data (train and eval) and excluded_person_ids.json, the 150 tuning people
  memo_results_four_fields.csv    the 100 extraction prompts per person and field
  hf_local/                       PANORAMA and PANORAMA-Plus
  bank/, cohort_build/            intermediate files (cohort_build/ also has the draw's screen report and summary)
```

`check_data.py` checks:

- the pack's rows per group: web text 1,048,575, then groups 0–5 with 132,756 / 132,884 / 131,333 / 133,654 / 135,999 / 132,044;
- the cohort (200 people per group);
- the 150 tuning people;
- the prompt file.

If you already have our data files, put them in this layout and skip `build_data.sh`.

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

### Matching the share of the model across runs

The runs give each group different amounts of the model: run C 10.17%, run B 6.78%, run 2 5%, hybrid 5.08%, run 6 3.75%. `SHARE` gives every trained group the same number of weights in every run, so differences in memorization come from where the weights are, not how many there are:

```bash
SHARE=run6 bash train/run.sh runC       # $RUNS/runC_sharerun6: 9,064 neurons per group (3.7504%), run 6's budget
SHARE=run6 bash train/run.sh run2       # 55,689,216 weights per group, the same number
SHARE=2 bash train/run.sh runB          # 2% of the model per group, rounded to whole neurons
```

`SHARE=run6` matches run 6 exactly. A number is a percentage of the model's 1,484,916,736 weights, rounded to whole neurons' worth (6,144 weights each). Each run keeps its design and only shrinks:

- **Run 2** keeps a random subset of each group's weights, with every tensor keeping its share of them.
- **Run 6** keeps a random subset of each group's neurons, still scattered over layers 0–13.
- **Runs B, C and hybrid** keep their layers, with each group's neurons split evenly over them. Under `SHARE`, hybrid is the same mask as run C.

So the share can't exceed a run's own: about 5% for run 2, 3.75% for run 6, 6.78% for run B and 10.17% for run C. Run 6 is therefore the largest budget every run can match. Runs B, C and hybrid still train only groups 0, 3 and 5. `SHARE=run6` on run 6 gives back run 6's mask unchanged. The subsets use `np.random.default_rng(0)`; pass `MASK_ARGS="--seed S"` for another draw. The masks for `SHARE=run6` have recorded content hashes, so a rebuild is checked. None of these masks have been trained yet.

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
| `run2`, `SHARE=run6` | `4c1d12c0…` | new |
| `runB`, `SHARE=run6` | `ec665cfd…` | new |
| `runC` and `hybrid`, `SHARE=run6` | `8d1dfb28…` | new |

## Layout

```
config.sh, setup.sh, check_data.py    paths, environment, data check
data/                                 builds the data from public sources (build_data.sh), reference files in data/expected/
masks/build_mask.py                   all five masks
train/run.sh                          one run end to end
train/pretrain.sh                     pack check, smoke test, one epoch (+ validate_pack, check_smoke_eval, report)
trainer/                              the fixed multi-GPU masked trainer and the in-training evaluator
instruction_tuning/                   one-space data, trained-groups filter, tune.sh
eval/                                 extraction, summaries, comparison with reference/
soft_masks/mattr_restore.py           learned restore-to-base masks
reference/                            the original runs' metrics and results
```
