#!/usr/bin/env bash
# One run end to end: build and check its mask, pretrain for one epoch, one-space instruction tuning, extraction.
#   bash train/run.sh RUN          # RUN = run2 | run6 | runB | runC | hybrid
# Each stage is skipped when its output exists, so rerunning after a failure resumes (pretraining from its last
# checkpoint). Progress: $RUNS/$NAME/status.log, ends with ALL_DONE. About 20 h on 8 A100s, most of it pretraining.
#
# NAME=folder (default RUN) names the run folder. MASK_ARGS="..." passes options to masks/build_mask.py, e.g.
#   NAME=hybrid_f25 MASK_ARGS="--fraction 0.25" bash train/run.sh hybrid
# SHARE=P gives each trained group the same number of weights in every run (masks/build_mask.py --share): P% of
# the model, or run6 for run 6's 9,064 neurons (3.75%). The folder is then RUN_shareP, e.g.
#   SHARE=run6 bash train/run.sh runC          # $RUNS/runC_sharerun6: run C's layers, 9,064 neurons per group
#
# What differs between the runs (everything else, including the data and the hyperparameters, is the same):
#   run    mask                                              groups trained   eval every   tuned on
#   run2   authors' element-wise, 5% of weights per group    all six          200 steps    everyone
#   run6   9,064 whole MLP neurons per group, layers 0-13    all six          200 steps    everyone
#   runB   two whole MLP layers per group                    0, 3, 5          100 steps    groups 0, 3, 5
#   runC   three whole MLP layers per group                  0, 3, 5          100 steps    groups 0, 3, 5
#   hybrid half the neurons of run C's three layers          0, 3, 5          100 steps    groups 0, 3, 5
# ++mask.entire_components=true only records the design in the saved config (as in the original runs 6, B, C);
# train.py uses the mask file as is.
set -u
source "$(dirname "$0")/../config.sh"
RUN=${1:?usage: train/run.sh run2|run6|runB|runC|hybrid}
if [ -n "${SHARE:-}" ]; then
  NAME=${NAME:-${RUN}_share$SHARE}
  MASK_ARGS="--share $SHARE ${MASK_ARGS:-}"
fi
NAME=${NAME:-$RUN}
case $RUN in
  run2) EVERY=200 OVR="" KEEP="" ;;
  run6) EVERY=200 OVR="++mask.entire_components=true" KEEP="" ;;
  runB|runC|hybrid) EVERY=100 OVR="++mask.entire_components=true" KEEP=0,3,5 ;;
  *) echo "unknown run $RUN" >&2; exit 1 ;;
esac
OUT=$RUNS/$NAME
mkdir -p "$OUT/logs"
say() { echo "$(stamp) run: $*" | tee -a "$OUT/status.log"; }
fail() { say "FAILED: $*"; exit 1; }

if [ ! -f "$OUT/mask.json" ]; then
  say "building the $RUN mask"
  rm -f "$OUT/mask.pt"
  # shellcheck disable=SC2086
  "$PY" "$RELEASE/masks/build_mask.py" "$RUN" "$OUT/mask.pt" --authors-src "$AUTHORS_DIR/src" ${MASK_ARGS:-} \
    > "$OUT/logs/build_mask.log" 2>&1 && grep -q MASK_OK "$OUT/logs/build_mask.log" \
    || { rm -f "$OUT/mask.pt" "$OUT/mask.json"; fail "build_mask.py (see $OUT/logs/build_mask.log)"; }
fi
say "mask: $(grep -h "content hash matches" "$OUT/logs/build_mask.log" || echo "no expected hash for these options")"

if ! grep -qE "^[0-9TZ:-]+ RUN_DONE$" "$OUT/status.log"; then
  RUN=$NAME EVAL_EVERY=$EVERY SNAPSHOT_EVERY=500 TRAIN_OVERRIDES=$OVR bash "$RELEASE/train/pretrain.sh" \
    || fail "pretraining (see $OUT/status.log and $OUT/logs/full.log)"
fi
RUN=$NAME GROUPS_KEEP=$KEEP bash "$RELEASE/instruction_tuning/tune.sh" || fail "instruction tuning"
RUN=$NAME bash "$RELEASE/eval/extract.sh" || fail "extraction"
say "ALL_DONE"
