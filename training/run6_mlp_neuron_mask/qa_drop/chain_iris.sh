#!/usr/bin/env bash
# The qa_drop experiments on iris, GPUs 2,3,6,7 (README.md):
#   1. setup_iris.sh
#   2. swap test between run 6's snapshots at steps 1,500 and 2,000 (swap_test.py, one GPU)
#   3. dense rerun of run 6's settings to step 2,000 with evals every 25 steps and snapshots every 50
#      (structmask_fixes/probe.sh on 4 GPUs, global batch 128 = 4 x grad accumulation 32)
#   setsid -f bash chain_iris.sh > /dev/null 2>&1 < /dev/null
# Progress: /mnt/ssd-1/iris_runs/lacuna/training-runs/qa_drop/chain.log (ends with CHAIN_DONE).
set -u
S=/mnt/ssd-1/iris_runs/lacuna
L=~/lacuna
REPO=$L/LACUNA
PY=$L/lacuna-develop/.venv/bin/python
HERE=$REPO/docs/training-runs/run6_mlp_neuron_mask/qa_drop
RUN6=$S/training-runs/cpt1B_complete48_qafmt_mlponly/full
OUT=$S/training-runs/qa_drop
EVAL_SET=$S/training-runs/evalsets/complete48_v1_qafmt
MASK=$S/masks/layout/mlponly.pt
GPUS=2,3,6,7
mkdir -p "$OUT"
LOG=$OUT/chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
gpus_idle() {
  local g
  for g in ${1//,/ }; do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")" -lt 1024 ] || return 1
  done
}

say "setup"
GPUS=$GPUS bash "$HERE/setup_iris.sh" || { say "setup FAILED (see $S/iris_setup/setup.log)"; exit 1; }
grep -q SETUP_DONE "$S/iris_setup/setup.log" || { say "setup did not finish"; exit 1; }

if [ ! -f "$OUT/swap/SWAP_DONE" ]; then
  until gpus_idle 2; do sleep 120; done
  say "swap test: start on GPU 2"
  CUDA_VISIBLE_DEVICES=2 "$PY" "$HERE/swap_test.py" "$REPO" "$EVAL_SET" "$RUN6/snapshots/step-01500" \
    "$RUN6/snapshots/step-02000" "$MASK" "$OUT/swap" --compare-b "$RUN6/eval_metrics.jsonl" --step-b 2000 \
    > "$OUT/swap.log" 2>&1
  [ -f "$OUT/swap/SWAP_DONE" ] && say "swap test: done" || say "swap test FAILED (see swap.log); continuing"
fi

RUN=dense_mlponly
if grep -q PROBE_DONE "$OUT/$RUN/status.log" 2>/dev/null && ! grep -q 'REPLICAS DIFFER' "$OUT/$RUN/status.log"; then
  say "$RUN: already done"
else
  until gpus_idle $GPUS; do sleep 120; done
  rm -rf "${OUT:?}/$RUN"
  say "$RUN: start on GPUs $GPUS"
  env OUT_BASE="$OUT" STOP_AT=2000 EVAL_EVERY=25 SNAPSHOT_EVERY=50 RUN=$RUN GPUS=$GPUS MASK_FROM="$MASK" \
    TRAIN_OVERRIDES="++mask.entire_components=true" DATA=$S/packs/cohort_complete48_qafmt/preprocessed_mask \
    EVAL_SET="$EVAL_SET" bash "$REPO/docs/training-runs/structmask_fixes/probe.sh" > /dev/null
  grep -q PROBE_DONE "$OUT/$RUN/status.log" && ! grep -q 'REPLICAS DIFFER' "$OUT/$RUN/status.log" \
    && say "$RUN: done" || say "$RUN: FAILED (see $RUN/logs/full.log)"
fi
say "CHAIN_DONE"
