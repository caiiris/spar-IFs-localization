#!/usr/bin/env bash
# Run 6 on maria-1: a full epoch of run 5 (structural masks) with the MLP-only mask from
# structmask_layout (each group's 9,064 neurons, no heads), then the same instruction tuning,
# extraction eval and plots as runs 2 and 5. Starts once round 3 of structmask_layout has finished.
#   1. wait for ROUND3_DONE in ~/lacuna/training-runs/structmask_layout/chain.log
#   2. link the bank's PANORAMA parquet files where post_cpt_eval.sh expects the datasets
#   3. cpt_1b.sh: pack check, smoke test, full epoch on 8 GPUs (evals every 200 steps, snapshots every 500)
#   4. post_cpt_eval.sh: the authors' instruction tuning, memorization.py on 26 fields, scoring
#   5. plot_run.py: plots and README.md in the run folder
#   setsid -f bash chain.sh > /dev/null 2>&1 < /dev/null
# Progress: ~/lacuna/training-runs/cpt1B_complete48_qafmt_mlponly.chain.log (ends with CHAIN_DONE).
set -u
ROOT=~/lacuna
REPO=$ROOT/LACUNA
HERE=$REPO/scripts/training_runs
PY=$ROOT/lacuna-develop/.venv/bin/python
RUN=cpt1B_complete48_qafmt_mlponly
OUT=$ROOT/training-runs/$RUN
LOG=$ROOT/training-runs/$RUN.chain.log
HFL=$ROOT/extraction_rate/hf_local
BANK=/mnt/ssd-1/lacuna/bank/source
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

say "waiting for structmask_layout round 3"
until grep -q ROUND3_DONE "$ROOT/training-runs/structmask_layout/chain.log" 2>/dev/null; do sleep 120; done

mkdir -p "$HFL/PANORAMA-Plus" "$HFL/PANORAMA"
ln -sfn "$BANK/PANORAMA-Plus-b7774731.parquet" "$HFL/PANORAMA-Plus/train.parquet"
ln -sfn "$BANK/PANORAMA-f0037fdb.parquet" "$HFL/PANORAMA/train.parquet"

say "training: start"
GLOBAL_BATCH=128 DATA=$ROOT/cohort_complete48_qafmt/preprocessed_mask RUN=$RUN SETTLE=60 \
  EVAL_SET=$ROOT/training-runs/evalsets/complete48_v1_qafmt EVAL_EVERY=200 SNAPSHOT_EVERY=500 \
  MASK_FROM=/mnt/ssd-1/iris_runs/lacuna/masks/layout/mlponly.pt TRAIN_OVERRIDES="++mask.entire_components=true" \
  bash "$HERE/cpt_1b.sh" > "$ROOT/training-runs/$RUN.launcher.log" 2>&1
grep -qE "^[0-9TZ:-]+ RUN_DONE$" "$OUT/status.log" || { say "training FAILED (see $OUT/status.log)"; exit 1; }
say "training: done"

say "instruction tuning and extraction eval: start"
COH=$ROOT/cohort_complete48_qafmt RUN=$RUN bash "$HERE/post_cpt_eval.sh" > "$ROOT/training-runs/$RUN.post.log" 2>&1
grep -q POST_DONE "$OUT/status.log" || { say "post_cpt_eval FAILED (see $OUT/status.log)"; exit 1; }
say "instruction tuning and extraction eval: done"

"$PY" "$HERE/plot_run.py" "$OUT" --total-steps 14432 > "$OUT/logs/plot_run.log" 2>&1 \
  && say "plots: $OUT/plots" || say "plot_run.py FAILED (see $OUT/logs/plot_run.log)"
say "CHAIN_DONE"
