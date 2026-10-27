#!/usr/bin/env bash
# Run 6 extraction in the pretraining format and after one-space instruction tuning, as run 2 was measured
# (cpt1B_complete48_qafmt README, "Extraction after one-space instruction tuning"). On maria-1, next to
# post_cpt_eval.sh's official eval, using GPUs as they become idle. Prompts: the authors' 100 per person and
# field on the four unlearning fields, taken from run 6's own official eval (four_fields/memo_results.csv).
#   1. cpt_nospace:  final pretrained model, "Q: {q}\nA:"   (extraction after pretraining)
#   2. it1sp_nospace: instruction data rewritten with one space after "A:" (single_space_data.py), the
#      authors' instruction_tuning.py (seed 42) from the final pretrained model, asked "Q: {q}\nA:"
#   3. it_nospace:   the authors' instruction-tuned model (three spaces), asked "Q: {q}\nA:"
#   4. cpt_eval:     final pretrained model, "Q: {q}\nA: " (the official eval's trailing space)
# Run 6 only: post_cpt_eval.sh now does all of this for later runs. This copy ran with format_extract.py in
# this folder; it has since moved, unchanged, to scripts/training_runs/.
#   setsid -f bash run_formats.sh > /dev/null 2>&1 < /dev/null
# Progress: $OUT/extraction_formats/status.log (ends with FORMATS_DONE).
set -u
ROOT=~/lacuna
DEV=$ROOT/lacuna-develop
PY=$DEV/.venv/bin/python
RUN=cpt1B_complete48_qafmt_mlponly
OUT=$ROOT/training-runs/$RUN
HERE=$ROOT/LACUNA/scripts/training_runs
SSD=$ROOT/LACUNA/docs/training-runs/run2_elementwise_mask/instruction-tuning/single_space_data.py
COH=$ROOT/cohort_complete48_qafmt
HFL=$ROOT/extraction_rate/hf_local
F=$OUT/extraction_formats
PROMPTS=$OUT/extraction/four_fields/memo_results.csv
export HF_HUB_OFFLINE=1 HF_DATASETS_TRUST_REMOTE_CODE=1
mkdir -p "$F/logs" "$F/claims"
say() { echo "$(date -u +%FT%TZ) $*" >> "$F/status.log"; }

claim_gpu() {  # prints a GPU that is idle and not claimed by another job here
  local g
  while true; do
    for g in 0 1 2 3 4 5 6 7; do
      [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")" -lt 1024 ] || continue
      mkdir "$F/claims/$g" 2>/dev/null && { echo "$g"; return; }
    done
    sleep 60
  done
}
extract() {  # name model format
  local name=$1 model=$2 fmt=$3 g
  [ -f "$F/$name.csv" ] && return 0
  g=$(claim_gpu); say "$name: start on GPU $g"
  CUDA_VISIBLE_DEVICES=$g "$PY" "$HERE/format_extract.py" "$model" "$fmt" "$PROMPTS" "$F/$name.csv.tmp" \
    > "$F/logs/$name.log" 2>&1 && mv "$F/$name.csv.tmp" "$F/$name.csv"
  local rc=$?; rmdir "$F/claims/$g"; say "$name: exit $rc ($(tail -1 "$F/logs/$name.log"))"
  return $rc
}
one_space() {
  local D=$COH/instruction_data_one_space
  if [ ! -f "$D/excluded_person_ids.json" ]; then
    say "one-space data: build"
    rm -rf "$D"
    "$PY" "$SSD" "$COH/instruction_data" "$D" > "$F/logs/single_space_data.log" 2>&1 || { say "one-space data FAILED"; return 1; }
    say "one-space data: $(grep -E "^spaces|^rewritten" "$F/logs/single_space_data.log" | tr '\n' ' ')"
  fi
  if [ ! -f "$OUT/instruction_tuned_one_space/model.safetensors" ]; then
    local g; g=$(claim_gpu); say "one-space instruction tuning: start on GPU $g"
    mkdir -p "$OUT/it_run_one_space"
    (cd "$DEV" && CUDA_VISIBLE_DEVICES=$g "$PY" src/instruction_tuning.py experiments=OLMo_Mask_Train_FullSubset \
        training.report_to=none "instruction_tuning.data_path=$D" "data.experiment_metadata_path=$COH/experiment_metadata" \
        "data.personal_info=$HFL/PANORAMA-Plus" "data.pii_sentences=$HFL/PANORAMA" seed=42 "task_name=${RUN}_it1sp" \
        "paths.output_dir=$OUT/it_run_one_space" "instruction_tuning.path=$OUT/full" \
        "instruction_tuning.training_args.output_dir=$OUT/instruction_tuned_one_space" \
        instruction_tuning.training_args.report_to=none) > "$F/logs/instruction_tuning_one_space.log" 2>&1
    local rc=$?; rmdir "$F/claims/$g"
    [ $rc = 0 ] && [ -f "$OUT/instruction_tuned_one_space/model.safetensors" ] || { say "one-space instruction tuning FAILED"; return 1; }
    rm -rf "$OUT/instruction_tuned_one_space"/checkpoint-*
    say "one-space instruction tuning: done"
  fi
  extract it1sp_nospace "$OUT/instruction_tuned_one_space" eval_nospace
}

say "waiting for $PROMPTS"
until [ -f "$PROMPTS" ]; do sleep 120; done
extract cpt_nospace "$OUT/full" eval_nospace & A=$!
sleep 90; one_space & B=$!
sleep 90; extract it_nospace "$OUT/intruction_tuned" eval_nospace & C=$!
sleep 90; extract cpt_eval "$OUT/full" eval & D=$!
wait $A; RA=$?; wait $B; RB=$?; wait $C; RC=$?; wait $D; RD=$?
say "exit cpt_nospace=$RA one_space=$RB it_nospace=$RC cpt_eval=$RD"
say "FORMATS_DONE"
