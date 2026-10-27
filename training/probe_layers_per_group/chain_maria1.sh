#!/usr/bin/env bash
# Several whole MLP layers per group, three groups (README.md), on maria-1, 8 GPUs. In order:
#   1. build_mask.py: twolayer_L8to13.pt and threelayer_L5to13.pt
#   2. probe twolayer_L8to13, then threelayer_L5to13: the first 1,400 steps of a full epoch from the base
#      model (run 6's data, order and schedule), evaluator every 25 steps, snapshot every 100
#   3. 100-prompt extraction on each probe's steps 1,000 and 1,400 and on run 7's steps 1,000 and 1,500
#   4. per_group_summary.py and extract_summary.py
# Stages that finished are skipped on restart.
#   setsid -f bash chain_maria1.sh > /dev/null 2>&1 < /dev/null
# Progress: $OUT/chain.log (ends with CHAIN_DONE).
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
PROBES="twolayer_L8to13 threelayer_L5to13"
mkdir -p "$OUT/logs" "$OUT/extraction"
LOG=$OUT/chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
fail() { say "FAILED: $*"; exit 1; }

if ! grep -q MASK_OK "$OUT/logs/build_mask.log" 2>/dev/null; then
  "$PY" "$HERE/build_mask.py" "$IN/run6_mask.pt" "$MASKS" > "$OUT/logs/build_mask.log" 2>&1 \
    && grep -q MASK_OK "$OUT/logs/build_mask.log" || fail "build_mask.py (see $OUT/logs/build_mask.log)"
fi
for p in $PROBES; do say "mask $p: $(grep "\"$p\"" "$OUT/logs/build_mask.log") sha16 $(sha256sum "$MASKS/$p.pt" | cut -c1-16)"; done

for p in $PROBES; do
  if grep -q PROBE_DONE "$LOC/$p/status.log" 2>/dev/null; then continue; fi
  for g in ${GPUS//,/ }; do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")" -lt 1024 ] || fail "GPU $g is in use"
  done
  say "probe $p: start"
  env OUT_BASE="$LOC" STOP_AT=1400 EVAL_EVERY=25 SNAPSHOT_EVERY=100 RUN=$p GPUS=$GPUS MASK_FROM="$MASKS/$p.pt" \
    DATA="$DATA" EVAL_SET="$EVAL_SET" TRAIN_OVERRIDES="++mask.entire_components=true" \
    bash "$REPO/docs/training-runs/structmask_fixes/probe.sh" > /dev/null
  grep -q PROBE_DONE "$LOC/$p/status.log" && ! grep -q 'REPLICAS DIFFER' "$LOC/$p/status.log" \
    || fail "probe $p (see $LOC/$p/logs/full.log)"
  say "probe $p: done"
done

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
extract threelayer_step-01000 "$LOC/threelayer_L5to13/full/snapshots/step-01000" 2 &
extract threelayer_step-01400 "$LOC/threelayer_L5to13/full/snapshots/step-01400" 3 &
extract run7_step-01000 "$RUN7/full/snapshots/step-01000" 4 &
extract run7_step-01500 "$RUN7/full/snapshots/step-01500" 5 &
wait

E=$OUT/extraction
runs="run7_step-01000=$E/run7_step-01000.csv twolayer_step-01000=$E/twolayer_step-01000.csv \
threelayer_step-01000=$E/threelayer_step-01000.csv run7_step-01500=$E/run7_step-01500.csv \
twolayer_step-01400=$E/twolayer_step-01400.csv threelayer_step-01400=$E/threelayer_step-01400.csv \
run7_final=$RUN7/extraction/final.csv run6_final=$IN/run6_cpt_nospace.csv"
"$PY" "$HERE/per_group_summary.py" "$E/per_group.json" $runs > "$OUT/logs/per_group.log" 2>&1 || fail "per_group_summary.py"
"$PY" "$PROBE/extract_summary.py" "$E/summary.json" $runs > "$OUT/logs/extract_summary.log" 2>&1 || fail "extract_summary.py"
say "extraction summary: $(tail -1 "$OUT/logs/extract_summary.log")"
say "CHAIN_DONE"
