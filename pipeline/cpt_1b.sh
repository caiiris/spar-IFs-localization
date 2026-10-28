#!/usr/bin/env bash
# 1B masked continual pretraining on maria-1 (8x A100), authors' recipe with the fixed DDP trainer
# (training/ddp_mask_fix: identical copies on every GPU, gradients masked per micro-batch).
# Everything goes under ~/lacuna/training-runs/$RUN:
#   1. wait until the pack is finished (state.json written, no build process, size unchanged for 10 min)
#   2. validate_pack.py
#   3. smoke: 20 steps with checkpoints at 10 and 20, then resume from checkpoint-20 to step 30.
#      Must exit 0, keep all 8 copies identical, and resume. Its weights are deleted after.
#   4. full epoch: effective batch GLOBAL_BATCH (default 128 = 8 GPUs x grad_accum 16), checkpoint every 300 steps,
#      replica check every 500. Rerunning this script resumes from the last checkpoint.
# Deviations from the authors: 8 GPUs with the fixed trainer instead of 1 GPU x grad_accum 128 (same
# gradient up to float rounding); eval.enable=false (their lm-eval at start and end); no wandb;
# with EVAL_SET, loss is logged every step instead of every 10.
#
# Usage: DATA=~/lacuna/cohort_complete48/preprocessed_mask RUN=cpt1B_complete48 \
#          setsid nohup bash cpt_1b.sh > ~/lacuna/training-runs/cpt1B_complete48.launcher.log 2>&1 < /dev/null &
# SMOKE_ONLY=1 stops after the smoke test.
#
# EVAL_SET=DIR (from build_evalset.py) adds the evaluator (pipeline/evaluator-spec.md):
# eval at step 0 and every EVAL_EVERY steps, loss logged every step, weight snapshots every
# SNAPSHOT_EVERY steps, report.py every 20 min. The smoke then also checks: eval rows at steps
# 0/10/20/30 exactly once, a 1-GPU rerun of the eval matches the 8-GPU rows at steps 0 and 20, and
# the mean losses of steps 1-10 and 11-20 match REF_SMOKE_LOSSES (a smoke without the evaluator).
# MASK_FROM=FILE copies an existing mask (checked against its sha256) instead of regenerating it.
# TRAIN_OVERRIDES="a=b c=d" adds hydra overrides to every training stage, e.g.
# "++mask.entire_components=true" for the authors' structural mask (whole heads and neurons).
# OUT_BASE=DIR puts the run folder in DIR instead of ~/lacuna/training-runs.
set -u

DATA=${DATA:?set DATA to the preprocessed_mask directory}
RUN=${RUN:?set RUN to a run name}
ROOT=${LACUNA_ROOT:-~/lacuna}
DEV=${LACUNA_DEV:-$ROOT/lacuna-develop}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
HERE=$REPO/pipeline
FIX=$REPO/training/ddp_mask_fix
OUT=${OUT_BASE:-$ROOT/training-runs}/$RUN
LOGS=$OUT/logs
MASK=$OUT/mask.pt
NGPU=8
export GLOBAL_BATCH=${GLOBAL_BATCH:-128}
GA=$((GLOBAL_BATCH / NGPU))
BUILD_PATTERN=${BUILD_PATTERN:-build_mix|rebuild_seed42|draw_cohort|lacuna_draw|preprocess.py}
SETTLE=${SETTLE:-600}  # seconds the pack size must stay unchanged
EVAL_SET=${EVAL_SET:-}
EVAL_EVERY=${EVAL_EVERY:-200}
SNAPSHOT_EVERY=${SNAPSHOT_EVERY:-500}
REF_SMOKE_LOSSES=${REF_SMOKE_LOSSES:-}
BASE_MODEL=allenai/OLMo-2-0425-1B
BASE_REV=stage1-step1907359-tokens4001B
mkdir -p "$LOGS"
if [ -n "${MASK_FROM:-}" ] && [ ! -f "$MASK" ]; then
  cp "$MASK_FROM" "$MASK.tmp" && [ "$(sha256sum < "$MASK.tmp")" = "$(sha256sum < "$MASK_FROM")" ] && mv "$MASK.tmp" "$MASK"
fi

export HF_DATASETS_TRUST_REMOTE_CODE=1 ACCELERATE_MIXED_PRECISION=bf16
export PYTORCH_ALLOC_CONF="expandable_segments:True,max_split_size_mb:64"
unset PYTORCH_CUDA_ALLOC_CONF
export LACUNA_REPO=$REPO

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "$(stamp) $*" | tee -a "$OUT/status.log"; }
fail() { say "FAILED: $*"; exit 1; }

# ---- 1. wait for the pack ----
say "run $RUN, data $DATA, global batch $GLOBAL_BATCH (grad_accum $GA)${TRAIN_OVERRIDES:+, overrides: $TRAIN_OVERRIDES}"
prev=""
deadline=$(( $(date +%s) + 72 * 3600 ))
while [ "$(date +%s)" -lt $deadline ]; do
  if [ -f "$DATA/state.json" ] && [ -f "$DATA/dataset_info.json" ] && ! pgrep -f "$BUILD_PATTERN" >/dev/null; then
    size=$(du -sb "$DATA" | cut -f1)
    [ "$size" = "$prev" ] && break
    prev=$size
  else
    prev=""
  fi
  sleep "$SETTLE"
done
[ -n "$prev" ] && [ "$(du -sb "$DATA" | cut -f1)" = "$prev" ] || fail "pack not finished after 72 h"
say "pack finished: $(du -sh "$DATA" | cut -f1)"

# ---- 2. validate ----
"$DEV/.venv/bin/python" "$HERE/validate_pack.py" "$DATA" > "$LOGS/validate_pack.log" 2>&1 \
  || fail "validate_pack.py (see $LOGS/validate_pack.log)"
say "pack valid: $(tail -1 "$LOGS/validate_pack.log")"

python3 "$REPO/pipeline/patch_train.py" --train-py "$DEV/src/train.py" >> "$LOGS/launcher.log" 2>&1

gpus_free() {  # the node is shared: no compute process and under 1 GiB used on all 8 GPUs
  ! nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . &&
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 < 1024' | wc -l)" -ge $NGPU ]
}

wait_gpus() {
  local waited=0
  until gpus_free; do
    [ $waited = 0 ] && say "waiting for all $NGPU GPUs to be free (in use: $(nvidia-smi --query-gpu=memory.used \
      --format=csv,noheader | paste -sd' '))"
    waited=1
    sleep 300
  done
  [ $waited = 1 ] && say "GPUs free"
  return 0
}

train() {  # name max_steps(0 = full epoch) save_steps replica_every resume(true|false) timeout_s [eval_every snapshot_every]
  local name=$1 steps=$2 save=$3 every=$4 resume=$5 tmo=$6 rc attempt
  local extra=("resume_from_checkpoint=$resume" "training.save_steps=$save")
  local overrides=()
  read -ra overrides <<< "${TRAIN_OVERRIDES:-}"
  extra+=("${overrides[@]}")
  [ "$steps" -gt 0 ] && extra+=("+training.max_steps=$steps")
  export LACUNA_TRAINER=fixed LACUNA_REPLICA_CHECK_EVERY=$every LACUNA_PROFILE_LOG=$LOGS/$name.steps.md
  if [ -n "$EVAL_SET" ]; then
    export LACUNA_EVAL_SET=$EVAL_SET LACUNA_EVAL_EVERY=$7 LACUNA_SNAPSHOT_EVERY=$8 LACUNA_METRICS_DIR=$OUT/${name%%-*}
    extra+=("training.logging_steps=1")
  else
    extra+=("training.logging_steps=10")
  fi
  for attempt in 1 2 3; do
    wait_gpus
    say "$name: start (max_steps=${steps/#0/full epoch} save_steps=$save resume=$resume attempt=$attempt)"
    local before=$(wc -l < "$LOGS/$name.log" 2>/dev/null || echo 0)
    (cd "$DEV" && CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NGPU - 1))) timeout "$tmo" .venv/bin/accelerate launch \
        --config_file configs/accelerate.yaml --num_processes $NGPU "$FIX/train_fixed.py" \
        experiments=OLMo_Mask_Train_FullSubset "task_name=$RUN" "training_task_name=$RUN" \
        "paths.output_dir=$OUT/${name%%-*}" "paths.training_output_dir=$OUT/${name%%-*}" \
        "data.preprocessed_path=$DATA" "mask.path=$MASK" eval.enable=false \
        "training.gradient_accumulation_steps=$GA" training.num_train_epochs=1 \
        training.report_to=none "${extra[@]}") >> "$LOGS/$name.log" 2>&1
    rc=$?
    say "$name: exit $rc"
    [ $rc = 0 ] && return 0
    # Retry only if another user's job took GPU memory; any other failure is ours to look at
    if tail -n +"$((before + 1))" "$LOGS/$name.log" | grep -aq 'OutOfMemoryError' && ! gpus_free; then
      say "$name: out of memory while another job holds the GPUs; retrying"
      continue
    fi
    return $rc
  done
  return $rc
}

replicas_ok() {  # at least one REPLICA_CHECK and none differing; tqdm puts them mid-line
  grep -aq 'REPLICA_CHECK.*identical=True' "$1" && ! grep -aq 'REPLICA_CHECK.*identical=False' "$1"
}

# ---- 3. smoke ----
if ! grep -q '^smoke passed' "$OUT/status.log" 2>/dev/null; then
  rm -rf "$OUT/smoke" "$LOGS"/smoke*
  train smoke 20 10 5 false 7200 10 10 || fail "smoke run (see $LOGS/smoke.log)"
  replicas_ok "$LOGS/smoke.log" || fail "smoke: copies differ across GPUs"
  [ -d "$OUT/smoke/checkpoint-20" ] || fail "smoke: no checkpoint-20"
  [ -f "$OUT/smoke/model.safetensors" ] || fail "smoke: no final model"
  train smoke-resume 30 10 5 true 7200 10 10 || fail "smoke resume (see $LOGS/smoke-resume.log)"
  first=$(awk -F'|' '$3 + 0 > 0 {print $3 + 0; exit}' "$LOGS/smoke-resume.steps.md")
  [ "$first" = 30 ] || fail "smoke: resume run logged step ${first:-none} first, expected 30 (did not resume)"
  [ -d "$OUT/smoke/checkpoint-30" ] || fail "smoke: resume did not reach step 30"
  replicas_ok "$LOGS/smoke-resume.log" || fail "smoke resume: copies differ across GPUs"
  if [ -n "$EVAL_SET" ]; then
    PY="$DEV/.venv/bin/python"
    "$PY" "$HERE/check_smoke_eval.py" "$OUT/smoke" ${REF_SMOKE_LOSSES} > "$LOGS/smoke-evalcheck.log" 2>&1 \
      || fail "smoke: eval/metrics check (see $LOGS/smoke-evalcheck.log)"
    wait_gpus
    (cd "$FIX" && CUDA_VISIBLE_DEVICES=0 "$PY" eval_standalone.py "$EVAL_SET" "$BASE_MODEL" --revision "$BASE_REV" \
        --compare "$OUT/smoke/eval_metrics.jsonl" --step 0 --out "$OUT/smoke/standalone_step0.json" \
        && CUDA_VISIBLE_DEVICES=0 "$PY" eval_standalone.py "$EVAL_SET" "$OUT/smoke/snapshots/step-00020" \
        --compare "$OUT/smoke/eval_metrics.jsonl" --step 20 --out "$OUT/smoke/standalone_step20.json") \
      >> "$LOGS/smoke-evalcheck.log" 2>&1 || fail "smoke: 1-GPU eval differs from the 8-GPU eval (see $LOGS/smoke-evalcheck.log)"
    say "smoke eval checks: $(grep -a '^CHECK\|^COMPARE' "$LOGS/smoke-evalcheck.log" | paste -sd';')"
  fi
  rm -rf "$OUT/smoke/checkpoint-"* "$OUT/smoke/"*.safetensors "$OUT/smoke/snapshots"
  echo "smoke passed $(stamp)" >> "$OUT/status.log"
  say "smoke passed: $(cat "$LOGS/smoke.log" "$LOGS/smoke-resume.log" | grep -ac 'REPLICA_CHECK.*identical=True') replica checks identical, resumed from checkpoint-20"
fi
[ -f "$MASK" ] && say "mask sha256 $(sha256sum "$MASK" | cut -c1-16)"
[ "${SMOKE_ONLY:-0}" = 1 ] && { say "SMOKE_ONLY: stopping"; exit 0; }

# ---- 4. full epoch ----
t0=$(date +%s)
if [ -n "$EVAL_SET" ]; then
  ( while kill -0 $$ 2>/dev/null; do
      "$DEV/.venv/bin/python" "$HERE/report.py" "$OUT/full" > "$LOGS/report.log" 2>&1
      sleep 1200
    done ) &
fi
train full 0 300 500 true 259200 "$EVAL_EVERY" "$SNAPSHOT_EVERY" || fail "full run (see $LOGS/full.log); rerun this script to resume"
[ -n "$EVAL_SET" ] && "$DEV/.venv/bin/python" "$HERE/report.py" "$OUT/full" >> "$LOGS/report.log" 2>&1
replicas_ok "$LOGS/full.log" || fail "full: copies differ across GPUs"
[ -f "$OUT/full/model.safetensors" ] || fail "full: no final model in $OUT/full"
say "full: done in $(( ($(date +%s) - t0) / 3600 )) h; model in $OUT/full"
say "RUN_DONE"
