#!/usr/bin/env bash
set -u
S=/mnt/ssd-1/iris_runs/lacuna; L=~/lacuna; REPO=$L/LACUNA; PY=$L/lacuna-develop/.venv/bin/python
HERE=$REPO/docs/training-runs/run6_mlp_neuron_mask/qa_drop
D=$S/training-runs/qa_drop/dense_mlponly/full; OUT=$S/training-runs/qa_drop
EVAL_SET=$S/training-runs/evalsets/complete48_v1_qafmt; MASK=$S/masks/layout/mlponly.pt
export HF_HUB_OFFLINE=1
run() {  # GPU A B
  CUDA_VISIBLE_DEVICES=$1 "$PY" "$HERE/swap_test.py" "$REPO" "$EVAL_SET" "$D/snapshots/step-0$2" "$D/snapshots/step-0$3" \
    "$MASK" "$OUT/swap_$2_$3" --compare-b "$D/eval_metrics.jsonl" --step-b $3 > "$OUT/swap_$2_$3.log" 2>&1
}
echo "$(date -u +%FT%TZ) swap50: start" >> $OUT/chain.log
run 2 1950 2000 & run 3 1850 1900 & wait
echo "$(date -u +%FT%TZ) swap50: done" >> $OUT/chain.log
