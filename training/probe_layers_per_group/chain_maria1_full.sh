#!/usr/bin/env bash
# Two full-epoch runs from the base model on maria-1, one after the other (README.md, "Full-epoch runs"):
#   1. cpt1B_complete48_qafmt_threelayer_L5to13: the three-layer probe's mask (groups 0, 3, 5 only)
#   2. cpt1B_complete48_qafmt_twolayer_L2to13: all six groups, two whole MLP layers each, group g on layers
#      2 + g and 8 + g (build_mask_six.py)
# Each: cpt_1b.sh as run 7's rerun (smoke test, full epoch of 14,432 steps, checkpoint every 300, eval every
# 100, snapshot every 500), then 100-prompt extraction on the final model and steps 4,000, 8,000, 12,000,
# then extract_summary.py and per_group_summary.py. Stages that finished are skipped on restart; cpt_1b.sh
# resumes from its last checkpoint.
#   setsid -f bash chain_maria1_full.sh > /dev/null 2>&1 < /dev/null
# Progress: $LOC/layers_per_group_full.chain.log (ends with CHAIN_FULL_DONE).
set -u
ROOT=~/lacuna
REPO=$ROOT/LACUNA
PY=$ROOT/lacuna-develop/.venv/bin/python
HERE=$REPO/docs/training-runs/probe_layers_per_group
TR=$REPO/scripts/training_runs
PROBE=$REPO/docs/training-runs/run6_second_epoch_probe
[ -d "$PROBE" ] || PROBE=$REPO/docs/training-runs/cpt1B_complete48_qafmt_mlponly_ep2probe
LOC=$ROOT/local_runs
IN=$LOC/inputs
MASKS=$IN/layers_per_group
EVAL_SET=$IN/evalsets/complete48_v1_qafmt
DATA=$ROOT/cohort_complete48_qafmt/preprocessed_mask
PROMPTS=$IN/memo_results_four_fields.csv
LOG=$LOC/layers_per_group_full.chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
fail() { say "FAILED: $*"; exit 1; }

if [ ! -f "$MASKS/twolayer_L2to13_six.pt" ]; then
  "$PY" "$HERE/build_mask_six.py" "$IN/run6_mask.pt" "$MASKS/twolayer_L2to13_six.pt.tmp" > "$MASKS/build_mask_six.log" 2>&1 \
    && grep -q MASK_OK "$MASKS/build_mask_six.log" && mv "$MASKS/twolayer_L2to13_six.pt.tmp" "$MASKS/twolayer_L2to13_six.pt" \
    || fail "build_mask_six.py (see $MASKS/build_mask_six.log)"
fi
say "mask twolayer_L2to13_six: $(grep '^{' "$MASKS/build_mask_six.log") sha16 $(sha256sum "$MASKS/twolayer_L2to13_six.pt" | cut -c1-16)"

full_run() {  # run mask
  local RUN=$1 MASK=$2 OUT=$LOC/$1
  mkdir -p "$OUT/logs" "$OUT/extraction"
  if ! grep -qE "^[0-9TZ:-]+ RUN_DONE$" "$OUT/status.log" 2>/dev/null; then
    say "$RUN: training start (mask $(basename "$MASK") sha16 $(sha256sum "$MASK" | cut -c1-16))"
    OUT_BASE=$LOC GLOBAL_BATCH=128 DATA=$DATA RUN=$RUN SETTLE=60 EVAL_SET=$EVAL_SET EVAL_EVERY=100 SNAPSHOT_EVERY=500 \
      MASK_FROM=$MASK TRAIN_OVERRIDES="++mask.entire_components=true" \
      bash "$TR/cpt_1b.sh" >> "$OUT/logs/launcher.log" 2>&1
    grep -qE "^[0-9TZ:-]+ RUN_DONE$" "$OUT/status.log" || fail "$RUN training (see $OUT/status.log)"
  fi
  say "$RUN: training done"
  extract() {  # name model gpu
    [ -f "$OUT/extraction/$1.csv" ] && return 0
    CUDA_VISIBLE_DEVICES=$3 HF_HUB_OFFLINE=1 "$PY" "$TR/format_extract.py" "$2" eval_nospace "$PROMPTS" \
      "$OUT/extraction/$1.csv.tmp" > "$OUT/extraction/$1.log" 2>&1 && mv "$OUT/extraction/$1.csv.tmp" "$OUT/extraction/$1.csv"
    say "$RUN extraction $1: exit $? ($(tail -1 "$OUT/extraction/$1.log"))"
  }
  local S=$OUT/full/snapshots
  extract final "$OUT/full" 0 & extract step-04000 "$S/step-04000" 1 &
  extract step-08000 "$S/step-08000" 2 & extract step-12000 "$S/step-12000" 3 &
  wait
  local E=$OUT/extraction
  local runs="step-04000=$E/step-04000.csv step-08000=$E/step-08000.csv step-12000=$E/step-12000.csv final=$E/final.csv"
  "$PY" "$PROBE/extract_summary.py" "$E/summary.json" $runs > "$OUT/logs/extract_summary.log" 2>&1 || fail "$RUN extract_summary.py"
  "$PY" "$HERE/per_group_summary.py" "$E/per_group.json" $runs > "$OUT/logs/per_group.log" 2>&1 || fail "$RUN per_group_summary.py"
  say "$RUN extraction summary: $(tail -1 "$OUT/logs/extract_summary.log")"
}

full_run cpt1B_complete48_qafmt_threelayer_L5to13 "$MASKS/threelayer_L5to13.pt"
full_run cpt1B_complete48_qafmt_twolayer_L2to13 "$MASKS/twolayer_L2to13_six.pt"
say "CHAIN_FULL_DONE"
