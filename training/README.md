# Masked continual pretraining on multiple GPUs

Launchers for LACUNA's masked CPT on 1B (DDP) and 7B (FSDP), plus a fix for the authors' 1B trainer on more than one GPU. Nothing in the authors' repo is edited.

## The DDP bug

The authors' `MaskedTrainer` (1B, DDP) masks gradients after backward by diffing `.grad` against a saved copy. On the last micro-batch of each step, DDP has already averaged the whole `.grad` across GPUs, so the diff mixes in other GPUs' unmasked gradients. On 1 GPU it's exact. On 2+ GPUs, PII gradients leak outside their group's mask and the model copies on each GPU drift apart. Their `scripts/train.sh` launches 1B on 4 GPUs with DDP, so following the scripts hits this. The paper's 1B run was on 1 GPU per their README.

`MaskedTrainerHooked` (`masked_trainer_hooked.py`) masks each micro-batch's gradient in a tensor hook, before it's added to `.grad` and before DDP sees it. Every GPU then gets the same gradient one GPU would get for the same sequences.

The 7B path uses their `MaskedTrainerFSDP`, which already masks per micro-batch inside its own reduce-scatter. We run it as is. We haven't tested its masking the way we tested DDP.

## Setup

```bash
git clone https://github.com/McGill-NLP/LACUNA ~/lacuna/lacuna-develop
cd ~/lacuna/lacuna-develop
git checkout aafd91d   # lacuna-develop branch
uv sync
```

Their config reads the packed mix from `~/data/full_subset/preprocessed_mask`. On the cluster:

```bash
mkdir -p ~/data/full_subset
ln -sfn /mnt/ssd-1/lacuna/full_subset_seed42_1200/preprocessed_mask ~/data/full_subset/preprocessed_mask
```

Set `LACUNA_DEV` if the checkout is somewhere else.

## Run

```bash
bash training/train_1b.sh 8 eval.enable=false training.report_to=none
bash training/train_7b.sh 8 eval.enable=false training.report_to=none
```

Anything after the GPU count is a Hydra override (`+training.max_steps=100`, `mask.path=...`). The scripts set per-device batch 1 and the grad accumulation that keeps the authors' effective batch (128 for 1B, 512 for 7B).

Their defaults you'll probably want to override: `training.report_to` is `wandb` with their entity, `eval.enable` runs lm-eval at the start and end of training, and `resume_from_checkpoint` is `true`.

Outputs go to `~/OLMoBenchOutputs/saves/<TASK_NAME>`. Even a short test run saves at the end: about 16 GB for 1B and 81 GB for 7B. Delete test runs afterwards.

To run two jobs on one box, give the second a different `MAIN_PORT` (default 29500). For side-by-side runs, `LACUNA_TRAINER=authors` puts their `MaskedTrainer` back, and `LACUNA_REPLICA_CHECK_EVERY=10` prints a weight checksum comparison across GPUs every 10 steps.

`train_fixed.py` also takes `LACUNA_EVAL_SET=DIR`, which adds the in-training evaluator (`lacuna_eval.py`; [`pipeline/evaluator-spec.md`](../pipeline/evaluator-spec.md)), and `LACUNA_PROFILE_LOG=FILE`, which logs step, loss and learning rate every 10 steps. [`pipeline/cpt_1b.sh`](../pipeline/cpt_1b.sh) sets both; it is the launcher we used for the full 1B run.

## Tests

`check_fix.py` runs both trainers on a tiny random OLMo-2 on CPU and compares the gradient before the optimizer step against a reference built one sample at a time.

```bash
REPO=/path/to/spar-IFs-localization
cd ~/lacuna/lacuna-develop
CUDA_VISIBLE_DEVICES= .venv/bin/torchrun --standalone --nproc_per_node 2 \
  $REPO/training/check_fix.py --trainer hooked --test grad
```

| Trainer | Processes | Residual vs reference | Copies across processes |
|---|---|---|---|
| authors | 1 | < 1e-6 | — |
| authors | 2 | 73% | differ |
| authors | 4 | 90% | differ |
| hooked | 1 | < 1e-6 | — |
| hooked | 2 | < 1e-6 | identical |
| hooked | 4 | < 1e-6 | identical |

A residual under 1e-6 is float rounding, i.e. the same gradient as the reference.

## Results (A100 80GB, bf16, seed-42 mix)

1B, 100 steps, effective batch 128:

| Run | Seconds per step | Copies across GPUs |
|---|---|---|
| hooked, 8 GPUs | 4.67 | identical at every check (diff 0) |
| authors, 8 GPUs | 4.88 | diverged: diff 83 at step 10, 372 at step 100 |
| authors, 1 GPU | 38.1 | — |

A full 1B epoch (14,389 steps) is about 19 h on 8 GPUs with the fix, against about 6.3 days on 1 GPU.

7B, 50 steps, effective batch 512, authors' FSDP trainer:

| GPUs | Seconds per step | Peak memory | Full epoch (3,597 steps) |
|---|---|---|---|
| 1 | OOM | | |
| 2 | OOM | | |
| 4 | 188.1 | 75.4 GiB | 7.8 days |
| 8 | 92.5 | 64.2 GiB | 3.9 days |
