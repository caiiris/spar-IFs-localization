#!/usr/bin/env bash
# One condition: the authors' instruction tuning, their memorization.py on the 4 fields, the paper's
# rule, then the same prompts asked as "Q: {q}\nA:" (format_extract.py).
#   bash run_condition.sh NAME PRETRAINED IT_DATA META SEED GPU PEOPLE
# PEOPLE is format_extract.py's: all (cohort_complete48) or released_all (seed-42 cohort).
set -u
NAME=$1 CPT=$2 IT_DATA=$3 META=$4 SEED=$5 GPU=$6 PEOPLE=$7
ROOT=~/lacuna
DEV=$ROOT/lacuna-develop
PY=$DEV/.venv/bin/python
HFL=$ROOT/extraction_rate/hf_local
OUT=$ROOT/it_experiments/$NAME
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER_RULE=$HERE/../../../extraction-rate/scripts/paper_rule.py
export HF_HUB_OFFLINE=1 HF_DATASETS_TRUST_REMOTE_CODE=1 CUDA_VISIBLE_DEVICES=$GPU
mkdir -p "$OUT/logs"
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $NAME: $*" | tee -a "$OUT/status.log"; }

COMMON=(experiments=OLMo_Mask_Train_FullSubset training.report_to=none
        "instruction_tuning.data_path=$IT_DATA" "data.experiment_metadata_path=$META"
        "data.personal_info=$HFL/PANORAMA-Plus" "data.pii_sentences=$HFL/PANORAMA")

if [ ! -f "$OUT/intruction_tuned/model.safetensors" ]; then
  say "instruction tuning (seed $SEED) from $CPT"
  (cd "$DEV" && "$PY" src/instruction_tuning.py "${COMMON[@]}" "seed=$SEED" "task_name=${NAME}_it" \
      "paths.output_dir=$OUT/it_run" "instruction_tuning.path=$CPT" \
      "instruction_tuning.training_args.output_dir=$OUT/intruction_tuned" \
      instruction_tuning.training_args.report_to=none) > "$OUT/logs/instruction_tuning.log" 2>&1 \
    || { say "FAILED: instruction tuning"; exit 1; }
fi
if [ ! -f "$OUT/four_fields/memo_results.csv" ]; then
  say "official eval"
  (cd "$DEV" && "$PY" src/memorization.py "${COMMON[@]}" "task_name=$NAME" "paths.output_dir=$OUT/four_fields" \
      "memorization.path=$OUT/intruction_tuned") > "$OUT/logs/memorization.log" 2>&1 \
    || { say "FAILED: memorization"; exit 1; }
  "$PY" "$PAPER_RULE" "$OUT/four_fields/memo_results.csv" > "$OUT/paper_rule.md"
fi
if [ ! -f "$OUT/nospace.csv" ]; then
  say "training-format eval"
  (cd "$ROOT/format_extraction" && "$PY" format_extract.py "$OUT/intruction_tuned" eval_nospace "$PEOPLE" \
      "$OUT/nospace.csv") > "$OUT/logs/nospace.log" 2>&1 || { say "FAILED: format_extract"; exit 1; }
fi
rm -rf "$OUT/intruction_tuned"/checkpoint-*
say "DONE"
