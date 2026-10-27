#!/usr/bin/env bash
# Replaces chain_maria1.sh after its two-layer probe (README.md, "Extended to 4,000 steps"). In order:
#   1. wait for twolayer_L8to13 (1,400 steps, started by chain_maria1.sh) to finish
#   2. threelayer_L5to13 to step 4,000
#   3. twolayer_L8to13_s4000: the two-layer probe again from the base model, to step 4,000 (probes keep no
#      optimizer state, so the 1,400-step run cannot be continued)
#   Both: evaluator every 50 steps, snapshot every 200, same masks, data, order and schedule as before.
#   4. 100-prompt extraction: two layers at 1,000, 1,400 (from the 1,400-step run) and 4,000; three layers at
#      1,000, 1,400 and 4,000; run 7 at 1,000 and 1,500 (run 7's 4,000 is already extracted)
#   5. per_group_summary.py and extract_summary.py
# Stages that finished are skipped on restart.
#   setsid -f bash chain_maria1_4000.sh > /dev/null 2>&1 < /dev/null
# Progress: $OUT/chain.log (ends with CHAIN_4000_DONE).
set -u
ROOT=~/lacuna
REPO=$ROOT/LACUNA
PY=$ROOT/lacuna-develop/.venv/bin/python
HERE=$REPO/docs/training-runs/probe_layers_per_group
PROBE=$REPO/docs/training-runs/run6_second_epoch_probe
[ -d "$PROBE" ] || PROBE=$REPO/docs/training-runs/cpt1B_complete48_qafmt_mlponly_ep2probe
LOC=$ROOT/local_runs
IN=$LOC/inputs
OUT=$LOC/layers_per_group
MASKS=$IN/layers_per_group
RUN7=$LOC/cpt1B_complete48_qafmt_onelayer_L7to12_rerun
EVAL_SET=$IN/evalsets/complete48_v1_qafmt
DATA=$ROOT/cohort_complete48_qafmt/preprocessed_mask
GPUS=0,1,2,3,4,5,6,7
LOG=$OUT/chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
fail() { say "FAILED: $*"; exit 1; }

say "chain_maria1_4000: waiting for twolayer_L8to13 (1,400 steps)"
until grep -q "twolayer_L8to13: exit" "$LOC/twolayer_L8to13/status.log" 2>/dev/null; do sleep 60; done
sleep 5
grep -q PROBE_DONE "$LOC/twolayer_L8to13/status.log" || fail "twolayer_L8to13 did not finish"
say "probe twolayer_L8to13: done"

gpus_free() {
  for i in $(seq 30); do
    busy=0
    for g in ${GPUS//,/ }; do
      [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")" -lt 1024 ] || busy=1
    done
    [ $busy = 0 ] && return 0
    sleep 10
  done
  return 1
}

probe() {  # run mask
  if grep -q PROBE_DONE "$LOC/$1/status.log" 2>/dev/null; then return 0; fi
  gpus_free || fail "GPUs in use before $1"
  say "probe $1: start (mask $2, 4,000 steps)"
  env OUT_BASE="$LOC" STOP_AT=4000 EVAL_EVERY=50 SNAPSHOT_EVERY=200 RUN=$1 GPUS=$GPUS MASK_FROM="$MASKS/$2.pt" \
    DATA="$DATA" EVAL_SET="$EVAL_SET" TRAIN_OVERRIDES="++mask.entire_components=true" \
    bash "$REPO/docs/training-runs/structmask_fixes/probe.sh" > /dev/null
  grep -q PROBE_DONE "$LOC/$1/status.log" && ! grep -q 'REPLICAS DIFFER' "$LOC/$1/status.log" \
    || fail "probe $1 (see $LOC/$1/logs/full.log)"
  say "probe $1: done"
}
probe threelayer_L5to13 threelayer_L5to13
probe twolayer_L8to13_s4000 twolayer_L8to13

gpus_free || fail "GPUs in use before extraction"
extract() {  # name model gpu
  [ -f "$OUT/extraction/$1.csv" ] && return 0
  CUDA_VISIBLE_DEVICES=$3 HF_HUB_OFFLINE=1 "$PY" "$REPO/scripts/training_runs/format_extract.py" "$2" eval_nospace \
    "$IN/memo_results_four_fields.csv" "$OUT/extraction/$1.csv.tmp" > "$OUT/logs/extract_$1.log" 2>&1 \
    && mv "$OUT/extraction/$1.csv.tmp" "$OUT/extraction/$1.csv"
  say "extraction $1: exit $? ($(tail -1 "$OUT/logs/extract_$1.log"))"
}
say "extraction: start"
extract twolayer_step-01000 "$LOC/twolayer_L8to13/full/snapshots/step-01000" 0 &
extract twolayer_step-01400 "$LOC/twolayer_L8to13/full/snapshots/step-01400" 1 &
extract twolayer_step-04000 "$LOC/twolayer_L8to13_s4000/full/snapshots/step-04000" 2 &
extract threelayer_step-01000 "$LOC/threelayer_L5to13/full/snapshots/step-01000" 3 &
extract threelayer_step-01400 "$LOC/threelayer_L5to13/full/snapshots/step-01400" 4 &
extract threelayer_step-04000 "$LOC/threelayer_L5to13/full/snapshots/step-04000" 5 &
extract run7_step-01000 "$RUN7/full/snapshots/step-01000" 6 &
extract run7_step-01500 "$RUN7/full/snapshots/step-01500" 7 &
wait

E=$OUT/extraction
runs="run7_step-01000=$E/run7_step-01000.csv twolayer_step-01000=$E/twolayer_step-01000.csv \
threelayer_step-01000=$E/threelayer_step-01000.csv run7_step-01500=$E/run7_step-01500.csv \
twolayer_step-01400=$E/twolayer_step-01400.csv threelayer_step-01400=$E/threelayer_step-01400.csv \
run7_step-04000=$RUN7/extraction/step-04000.csv twolayer_step-04000=$E/twolayer_step-04000.csv \
threelayer_step-04000=$E/threelayer_step-04000.csv run7_final=$RUN7/extraction/final.csv \
run6_final=$IN/run6_cpt_nospace.csv"
"$PY" "$HERE/per_group_summary.py" "$E/per_group.json" $runs > "$OUT/logs/per_group.log" 2>&1 || fail "per_group_summary.py"
"$PY" "$PROBE/extract_summary.py" "$E/summary.json" $runs > "$OUT/logs/extract_summary.log" 2>&1 || fail "extract_summary.py"
say "extraction summary: $(tail -1 "$OUT/logs/extract_summary.log")"
say "CHAIN_4000_DONE"
