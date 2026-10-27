# cpt1B_complete48_qafmt_mlponly: setup (training run 6)

A repeat of run 5, [cpt1B_complete48_qafmt_structmask](../run5_structural_mask/setup.md), with one change: each group's reserved region is its MLP neurons only. The attention heads that run 5's mask reserves for each group are removed from the mask and become ordinary weights that every row updates.

## Why

In the 1,400-step probes ([structmask_layout, Section 2](../structmask_layout/README.md#2-mlp-neurons-only)), this mask became unstable like run 5 until about step 1,000, then recovered: the gradient norm fell, the PII training loss resumed falling, and by step 1,400 the QA gap was 3.34 (element-wise 3.94) and email extraction 34% (element-wise 38%). General-text damage was higher than element-wise's (neutral loss rise 0.194 against 0.143) but its gap to element-wise was shrinking. Those probes stop before the learning-rate peak at step 1,444. This run tests whether the recovery holds over the full epoch and what extraction looks like after instruction tuning.

## The mask

`/mnt/ssd-1/iris_runs/lacuna/masks/layout/mlponly.pt`, built by [`structmask_layout/build_masks.py`](../structmask_layout/build_masks.py): run 5's mask (rebuilt with the authors' `create_masks` and confirmed identical to `structmask.pt` in all 179 tensors) with every `self_attn` entry set to 0. Each group keeps the same 9,064 whole neurons in layers 0–13, 3.75% of the model; the six groups together hold 22.5%. The checks are in [`structmask_layout/results/build_checks.log`](../structmask_layout/results/build_checks.log).

## What changed from run 5

| | Run 5 | Run 6 (this run) |
| --- | --- | --- |
| Reserved per group | 18 heads and 9,064 neurons in layers 0–13 (5.02%) | the same 9,064 neurons, no heads (3.75%) |
| Mask file | `structmask.pt` | `layout/mlponly.pt` |
| Machine | maria-1, earlier setup | maria-1, environment rebuilt on 2026-10-12 (torch 2.9.0, transformers 5.1.0) |

## Unchanged from run 5

- Base model `allenai/OLMo-2-0425-1B` at `stage1-step1907359-tokens4001B`.
- Pack `cohort_complete48_qafmt/preprocessed_mask`, 1,847,245 rows (fingerprint `20c84d2bd75eebea`, rebuilt and validated on 2026-10-12).
- Global batch 128 (8 GPUs × 1 × grad accumulation 16), sequence length 4,096, 1 epoch (14,432 steps), lr 1.5e-4 cosine with 10% warmup and 10% floor, AdamW β 0.9/0.95, weight decay 0.1, clipping 1.0, bf16, seed 42. Our fixed DDP trainer.
- `++mask.entire_components=true` in every training stage, as in run 5. `train.py` uses the mask file as is.
- Evaluator `evalsets/complete48_v1_qafmt`, eval every 200 steps, snapshots every 500.
- Instruction tuning and extraction eval: `post_cpt_eval.sh`, with `COH=~/lacuna/cohort_complete48_qafmt`. Its `instruction_data` and `experiment_metadata` are links to `/mnt/ssd-1/lacuna/cohort_complete48/`, the files run 2 used.

## Deviation: PANORAMA copies

`post_cpt_eval.sh` reads PANORAMA and PANORAMA-Plus from `~/lacuna/extraction_rate/hf_local/`, which the rebuilt setup does not have, and maria-1 has no Hugging Face token. `chain.sh` links the copies in the corpus bank instead (`/mnt/ssd-1/lacuna/bank/source/PANORAMA-Plus-b7774731.parquet` and `PANORAMA-f0037fdb.parquet`) as `train.parquet` in each folder. Loaded with `load_dataset`, as `memorization.py` does, they give a `train` split of 9,674 people with the 36 PANORAMA-Plus columns and 384,794 PANORAMA texts.

`instruction_tuning.py` and `memorization.py` have not run on the rebuilt environment before. Their imports load, but a failure there would only show after training. The trained model is kept, so the post-training steps can be fixed and rerun on their own.

## Deviation: `panorama_plus_rows` restored after a failed first attempt

The first memorization attempt (2026-10-19 05:04 UTC, after instruction tuning had finished) failed because `memorization.py` reads `data.panorama_plus_rows_path`, by default `~/data/Panorama_Joint_Info/panorama_plus_rows`, and the rebuilt maria-1 does not have it. This is our Sep 23 run of the authors' pipeline on iris, the same copy runs 2 and 5 used (`docs/progress.md`). I copied it from iris through the Mac to maria-1 (`data-00000-of-00001.arrow` sha256 `9b8ea17d07acd198`, with `training_subset_indices.json`): 9,665 rows, containing all 1,200 people of this cohort. Then `~/lacuna/training-runs/run6_post_resume.sh` reran `post_cpt_eval.sh`, which kept the finished instruction-tuned model and ran memorization, scoring and `plot_run.py`.

## Launch

[`chain.sh`](chain.sh), started on maria-1 on 2026-10-18 with `setsid`. It waits for round 3 of structmask_layout (`ROUND3_DONE`), then runs `cpt_1b.sh`, `post_cpt_eval.sh` and `plot_run.py`. Training should take about 19 h, like runs 2 and 5.

Outputs on maria-1: `~/lacuna/training-runs/cpt1B_complete48_qafmt_mlponly/`. Progress: `status.log` there and `~/lacuna/training-runs/cpt1B_complete48_qafmt_mlponly.chain.log`.
