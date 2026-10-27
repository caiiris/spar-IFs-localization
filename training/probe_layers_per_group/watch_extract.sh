#!/usr/bin/env bash
# 100-prompt extraction on a training run's snapshots while it trains, on one GPU next to the trainer.
#   bash watch_extract.sh RUN_DIR PROMPTS.csv EVERY GPU
# Waits for RUN_DIR to exist. Each snapshot full/snapshots/step-N with N a multiple of EVERY gets
# format_extract.py (eval_nospace) into RUN_DIR/extraction_during/step-N.csv, then per_group_summary.py
# over every finished CSV into RUN_DIR/extraction_during/per_group.json. Stops after RUN_DONE in
# RUN_DIR/status.log once every snapshot is done. Log: RUN_DIR/extraction_during/watch.log.
set -u
RUN_DIR=$1 PROMPTS=$2 EVERY=$3 GPU=$4
ROOT=~/lacuna
PY=$ROOT/lacuna-develop/.venv/bin/python
REPO=$ROOT/LACUNA
HERE=$REPO/docs/training-runs/probe_layers_per_group
until [ -d "$RUN_DIR/full/snapshots" ]; do sleep 120; done
E=$RUN_DIR/extraction_during
mkdir -p "$E"
say() { echo "$(date -u +%FT%TZ) $*" >> "$E/watch.log"; }
say "watching $RUN_DIR, prompts $(basename "$PROMPTS") ($(($(wc -l < "$PROMPTS") - 1)) rows), every $EVERY, GPU $GPU"
while true; do
  done_training=0
  grep -qE "^[0-9TZ:-]+ RUN_DONE$" "$RUN_DIR/status.log" 2>/dev/null && done_training=1
  new=0
  for s in $(ls "$RUN_DIR/full/snapshots" 2>/dev/null | sort); do
    n=$((10#${s#step-}))
    [ $((n % EVERY)) = 0 ] || continue
    [ -f "$E/$s.csv" ] && continue
    [ -f "$RUN_DIR/full/snapshots/$s/model.safetensors" ] || continue
    sleep 60  # let the snapshot finish writing
    CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 nice -n 10 "$PY" "$REPO/scripts/training_runs/format_extract.py" \
      "$RUN_DIR/full/snapshots/$s" eval_nospace "$PROMPTS" "$E/$s.csv.tmp" > "$E/$s.log" 2>&1 \
      && mv "$E/$s.csv.tmp" "$E/$s.csv"
    say "$s: exit $? ($(tail -1 "$E/$s.log"))"
    new=1
  done
  if [ $new = 1 ]; then
    args=$(for c in $(ls "$E"/step-*.csv | sort); do b=$(basename "$c" .csv); echo "$b=$c"; done)
    "$PY" "$HERE/per_group_summary.py" "$E/per_group.json" $args > "$E/per_group.log" 2>&1
    say "per_group_summary: exit $?"
  fi
  [ $done_training = 1 ] && [ $new = 0 ] && { say "WATCH_DONE"; exit 0; }
  sleep 300
done
