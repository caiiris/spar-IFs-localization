#!/usr/bin/env bash
# Full-epoch run of the two-layer probe's mask on maria-1, to compare with run C (README.md, "Full-epoch runs"):
#   cpt1B_complete48_qafmt_twolayer_L8to13: groups 0, 3, 5 only (as run C), two whole MLP layers each:
#   group 0 on 8, 11; group 3 on 9, 12; group 5 on 10, 13 (build_mask.py, sha16 8ba188bc374b334b)
# Same settings as run C in chain_maria1_full.sh: cpt_1b.sh (smoke test, full epoch of 14,432 steps,
# checkpoint every 300, eval every 100, snapshot every 500), then 100-prompt extraction on the final model and
# steps 4,000, 8,000, 12,000, then extract_summary.py and per_group_summary.py. Stages that finished are
# skipped on restart; cpt_1b.sh resumes from its last checkpoint.
#   setsid -f bash chain_maria1_twolayer_full.sh > /dev/null 2>&1 < /dev/null
# Progress: $LOC/twolayer_L8to13_full.chain.log (ends with CHAIN_TWOLAYER_DONE).
set -u
ROOT=${LACUNA_ROOT:-~/lacuna}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PY=$ROOT/lacuna-develop/.venv/bin/python
HERE=$REPO/training/probe_layers_per_group
TR=$REPO/pipeline
LOC=$ROOT/local_runs
IN=$LOC/inputs
MASKS=$IN/layers_per_group
EVAL_SET=$IN/evalsets/complete48_v1_qafmt
DATA=$ROOT/cohort_complete48_qafmt/preprocessed_mask
PROMPTS=$IN/memo_results_four_fields.csv
LOG=$LOC/twolayer_L8to13_full.chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
fail() { say "FAILED: $*"; exit 1; }

MASK=$MASKS/twolayer_L8to13.pt
[ "$(sha256sum "$MASK" | cut -c1-16)" = 8ba188bc374b334b ] || fail "mask sha16 is not 8ba188bc374b334b"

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
  "$PY" "$TR/extract_summary.py" "$E/summary.json" $runs > "$OUT/logs/extract_summary.log" 2>&1 || fail "$RUN extract_summary.py"
  "$PY" "$HERE/per_group_summary.py" "$E/per_group.json" $runs > "$OUT/logs/per_group.log" 2>&1 || fail "$RUN per_group_summary.py"
  say "$RUN extraction summary: $(tail -1 "$OUT/logs/extract_summary.log")"
}

full_run cpt1B_complete48_qafmt_twolayer_L8to13 "$MASK"
say "CHAIN_TWOLAYER_DONE"
