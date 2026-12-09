#!/usr/bin/env bash
# Masked continual pretraining of OLMo-2-0425-1B for one epoch: the authors' train.py and settings
# (experiments=OLMo_Mask_Train_FullSubset), launched through trainer/train_fixed.py so the mask is applied
# correctly on several GPUs. Everything goes under $RUNS/$RUN:
#   1. validate_pack.py on $PACK
#   2. smoke test: 20 steps with checkpoints at 10 and 20, then resume from checkpoint-20 to step 30. It must
#      exit 0, keep the copies on all GPUs identical, and resume. With the evaluator it also checks the eval and
#      metrics rows and that a 1-GPU eval matches the multi-GPU one. Its weights are deleted after.
#   3. full epoch (14,432 steps with the original pack): global batch $GLOBAL_BATCH (NGPU x 1 x gradient
#      accumulation), checkpoint every 300 steps, replica check every 500. Rerunning resumes from the last checkpoint.
#
#   RUN=runC bash train/pretrain.sh        # train/run.sh calls this after building $RUNS/$RUN/mask.pt
# The mask must be at $RUNS/$RUN/mask.pt, or MASK_FROM=FILE copies it there. The authors' train.py would build a
# fresh element-wise mask if the file were missing, so this script refuses to start without one.
# EVAL_EVERY (default 200) and SNAPSHOT_EVERY (default 500) set the evaluator's interval and the weight snapshots
# (full/snapshots/step-NNNNN), when EVAL_SET is set. TRAIN_OVERRIDES="a=b c=d" adds hydra overrides.
# Ends with RUN_DONE in $RUNS/$RUN/status.log.
#
# Deviations from the authors, as in the original runs: several GPUs with the fixed trainer instead of 1 GPU x
# gradient accumulation 128 (the same gradient up to float rounding); eval.enable=false (their lm-eval at start and
# end); no wandb; with EVAL_SET, loss is logged every step instead of every 10.
set -u
source "$(dirname "$0")/../config.sh"
RUN=${RUN:?set RUN to a run name}
EVAL_EVERY=${EVAL_EVERY:-200}
SNAPSHOT_EVERY=${SNAPSHOT_EVERY:-500}
OUT=$RUNS/$RUN
LOGS=$OUT/logs
MASK=$OUT/mask.pt
GA=$((GLOBAL_BATCH / NGPU))
[ $((GA * NGPU)) = "$GLOBAL_BATCH" ] || { echo "GLOBAL_BATCH $GLOBAL_BATCH is not divisible by NGPU $NGPU" >&2; exit 1; }
mkdir -p "$LOGS"
if [ -n "${MASK_FROM:-}" ] && [ ! -f "$MASK" ]; then
  cp "$MASK_FROM" "$MASK.tmp" && cmp -s "$MASK.tmp" "$MASK_FROM" && mv "$MASK.tmp" "$MASK"
fi

export ACCELERATE_MIXED_PRECISION=bf16
export PYTORCH_ALLOC_CONF="expandable_segments:True,max_split_size_mb:64"
unset PYTORCH_CUDA_ALLOC_CONF
export LACUNA_REPO=$RELEASE

say() { echo "$(stamp) $*" | tee -a "$OUT/status.log"; }
fail() { say "FAILED: $*"; exit 1; }
[ -f "$MASK" ] || fail "no mask at $MASK"
grep -q "LACUNA profile step logger" "$AUTHORS_DIR/src/train.py" || fail "train.py is not patched; run setup.sh"

# ---- 1. validate ----
say "run $RUN, pack $PACK, mask $MASK, $NGPU GPUs, global batch $GLOBAL_BATCH (grad_accum $GA)${TRAIN_OVERRIDES:+, overrides: $TRAIN_OVERRIDES}"
"$PY" "$RELEASE/train/validate_pack.py" "$PACK" > "$LOGS/validate_pack.log" 2>&1 \
  || fail "validate_pack.py (see $LOGS/validate_pack.log)"
say "pack valid: $(tail -1 "$LOGS/validate_pack.log")"

train() {  # name max_steps(0 = full epoch) save_steps replica_every resume(true|false) [eval_every snapshot_every]
  local name=$1 steps=$2 save=$3 every=$4 resume=$5 rc
  local extra=("resume_from_checkpoint=$resume" "training.save_steps=$save")
  local overrides=()
  read -ra overrides <<< "${TRAIN_OVERRIDES:-}"
  extra+=("${overrides[@]}")
  [ "$steps" -gt 0 ] && extra+=("+training.max_steps=$steps")
  export LACUNA_REPLICA_CHECK_EVERY=$every LACUNA_PROFILE_LOG=$LOGS/$name.steps.md
  if [ -n "$EVAL_SET" ]; then
    export LACUNA_EVAL_SET=$EVAL_SET LACUNA_EVAL_EVERY=$6 LACUNA_SNAPSHOT_EVERY=$7 LACUNA_METRICS_DIR=$OUT/${name%%-*}
    extra+=("training.logging_steps=1")
  else
    unset LACUNA_EVAL_SET
    extra+=("training.logging_steps=10")
  fi
  say "$name: start (max_steps=${steps/#0/full epoch} save_steps=$save resume=$resume)"
  (cd "$AUTHORS_DIR" && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NGPU - 1)))} .venv/bin/accelerate launch \
      --config_file configs/accelerate.yaml --num_processes "$NGPU" "$RELEASE/trainer/train_fixed.py" \
      experiments=OLMo_Mask_Train_FullSubset "task_name=$RUN" "training_task_name=$RUN" \
      "paths.output_dir=$OUT/${name%%-*}" "paths.training_output_dir=$OUT/${name%%-*}" \
      "data.preprocessed_path=$PACK" "mask.path=$MASK" eval.enable=false \
      "training.gradient_accumulation_steps=$GA" training.num_train_epochs=1 \
      training.report_to=none "${extra[@]}") >> "$LOGS/$name.log" 2>&1
  rc=$?
  say "$name: exit $rc"
  return $rc
}

replicas_ok() {  # at least one REPLICA_CHECK and none differing; tqdm puts them mid-line
  grep -aq 'REPLICA_CHECK.*identical=True' "$1" && ! grep -aq 'REPLICA_CHECK.*identical=False' "$1"
}

# ---- 2. smoke ----
if ! grep -q '^smoke passed' "$OUT/status.log" 2>/dev/null; then
  rm -rf "$OUT/smoke" "$LOGS"/smoke*
  train smoke 20 10 5 false 10 10 || fail "smoke run (see $LOGS/smoke.log)"
  replicas_ok "$LOGS/smoke.log" || fail "smoke: copies differ across GPUs"
  [ -d "$OUT/smoke/checkpoint-20" ] || fail "smoke: no checkpoint-20"
  [ -f "$OUT/smoke/model.safetensors" ] || fail "smoke: no final model"
  train smoke-resume 30 10 5 true 10 10 || fail "smoke resume (see $LOGS/smoke-resume.log)"
  first=$(awk -F'|' '$3 + 0 > 0 {print $3 + 0; exit}' "$LOGS/smoke-resume.steps.md")
  [ "$first" = 30 ] || fail "smoke: resume run logged step ${first:-none} first, expected 30 (did not resume)"
  [ -d "$OUT/smoke/checkpoint-30" ] || fail "smoke: resume did not reach step 30"
  replicas_ok "$LOGS/smoke-resume.log" || fail "smoke resume: copies differ across GPUs"
  if [ -n "$EVAL_SET" ]; then
    "$PY" "$RELEASE/train/check_smoke_eval.py" "$OUT/smoke" > "$LOGS/smoke-evalcheck.log" 2>&1 \
      || fail "smoke: eval/metrics check (see $LOGS/smoke-evalcheck.log)"
    (cd "$RELEASE/trainer" && CUDA_VISIBLE_DEVICES=0 "$PY" eval_standalone.py "$EVAL_SET" "$BASE_MODEL" --revision "$BASE_REV" \
        --compare "$OUT/smoke/eval_metrics.jsonl" --step 0 --out "$OUT/smoke/standalone_step0.json" \
        && CUDA_VISIBLE_DEVICES=0 "$PY" eval_standalone.py "$EVAL_SET" "$OUT/smoke/snapshots/step-00020" \
        --compare "$OUT/smoke/eval_metrics.jsonl" --step 20 --out "$OUT/smoke/standalone_step20.json") \
      >> "$LOGS/smoke-evalcheck.log" 2>&1 || fail "smoke: 1-GPU eval differs from the multi-GPU eval (see $LOGS/smoke-evalcheck.log)"
    say "smoke eval checks: $(grep -a '^CHECK\|^COMPARE' "$LOGS/smoke-evalcheck.log" | paste -sd';')"
  fi
  rm -rf "$OUT/smoke/checkpoint-"* "$OUT/smoke/"*.safetensors "$OUT/smoke/snapshots"
  echo "smoke passed $(stamp)" >> "$OUT/status.log"
  say "smoke passed: $(cat "$LOGS/smoke.log" "$LOGS/smoke-resume.log" | grep -ac 'REPLICA_CHECK.*identical=True') replica checks identical, resumed from checkpoint-20"
fi
say "mask sha256 $(sha256sum "$MASK" | cut -c1-16)"
[ "${SMOKE_ONLY:-0}" = 1 ] && { say "SMOKE_ONLY: stopping"; exit 0; }

# ---- 3. full epoch ----
t0=$(date +%s)
if [ -n "$EVAL_SET" ]; then
  ( while kill -0 $$ 2>/dev/null; do
      "$PY" "$RELEASE/train/report.py" "$OUT/full" > "$LOGS/report.log" 2>&1
      sleep 1200
    done ) &
fi
train full 0 300 500 true "$EVAL_EVERY" "$SNAPSHOT_EVERY" || fail "full run (see $LOGS/full.log); rerun this script to resume"
[ -n "$EVAL_SET" ] && "$PY" "$RELEASE/train/report.py" "$OUT/full" >> "$LOGS/report.log" 2>&1
replicas_ok "$LOGS/full.log" || fail "full: copies differ across GPUs"
[ -f "$OUT/full/model.safetensors" ] || fail "full: no final model in $OUT/full"
say "full: done in $(( ($(date +%s) - t0) / 3600 )) h; model in $OUT/full"
say "RUN_DONE"
