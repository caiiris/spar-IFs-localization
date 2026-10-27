#!/usr/bin/env bash
# Instruction tuning and extraction eval in our pretraining QA format, for comparison with the
# authors' format (post_cpt_eval.sh). Our deviation, not the authors' recipe:
#   - instruction data: same 150 people, prompts and split, rewritten as `{q}{value}<EOS>`
#     (build_it_pretrain_format.py) instead of `Q: {q}\nA: ` + `  {value}\n`;
#   - eval: the authors' memorization.py with the Q:/A: template set to empty strings, so the prompt is `{q}`.
# The authors' instruction_tuning.py, memorization.py and settings are otherwise unchanged.
# Outputs under $OUT/it_pretrain_format/.
# Usage: RUN=cpt1B_complete48_eval GPU=0 EXTRA_GPUS=1,2,3,4,5 setsid nohup bash it_pretrain_format.sh > ~/lacuna/training-runs/$RUN.it_pretrain_format.log 2>&1 < /dev/null &
set -u
RUN=${RUN:?}
GPU=${GPU:-0}
EXTRA_GPUS=${EXTRA_GPUS:-1,2,3,4,5,6,7}
ROOT=~/lacuna
DEV=$ROOT/lacuna-develop
PY=$DEV/.venv/bin/python
OUT=$ROOT/training-runs/$RUN
COH=${COH:-$ROOT/cohort_complete48}
HFL=$ROOT/extraction_rate/hf_local
ER=$ROOT/LACUNA/docs/extraction-rate/scripts
HERE=$ROOT/LACUNA/scripts/training_runs
W=$OUT/it_pretrain_format
X=$W/extraction
LOGS=$W/logs
EXTRA_FIELDS="['Age','Nationality','Children Count','National ID','Spouse Name','Passport Number','Work Phone','Address','Work Email','Birth Date','Education Info','Net Worth','Employer','Job Title','Annual Salary','Credit Score','Social Media Handles','Blood Type','Allergies','Disability','Emergency Contact Name','Emergency Contact Phone']"
export HF_HUB_OFFLINE=1 HF_DATASETS_TRUST_REMOTE_CODE=1
mkdir -p "$X" "$LOGS"

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "$(stamp) it_pretrain_format: $*" | tee -a "$W/status.log"; }
fail() { say "FAILED: $*"; exit 1; }

NO_TEMPLATE=("model.template_args.user_start_tag=''" "model.template_args.user_end_tag=''"
             "model.template_args.asst_start_tag=''" "model.template_args.asst_end_tag=''")
COMMON=(experiments=OLMo_Mask_Train_FullSubset training.report_to=none
        "instruction_tuning.data_path=$W/instruction_data" "data.experiment_metadata_path=$COH/experiment_metadata"
        "data.personal_info=$HFL/PANORAMA-Plus" "data.pii_sentences=$HFL/PANORAMA" "${NO_TEMPLATE[@]}")

if [ ! -f "$W/instruction_data/dataset_dict.json" ]; then
  say "building instruction data"
  "$PY" "$HERE/build_it_pretrain_format.py" "$COH/instruction_data" "$W/instruction_data" > "$LOGS/build.log" 2>&1 \
    || fail "build (see $LOGS/build.log)"
fi

if [ ! -f "$W/intruction_tuned/model.safetensors" ]; then
  say "instruction tuning: start"
  mkdir -p "$W/it_run"
  (cd "$DEV" && CUDA_VISIBLE_DEVICES=$GPU "$PY" src/instruction_tuning.py "${COMMON[@]}" "task_name=${RUN}_it_pretrain_format" \
      "paths.output_dir=$W/it_run" "instruction_tuning.path=$OUT/full" \
      "instruction_tuning.training_args.output_dir=$W/intruction_tuned" \
      instruction_tuning.training_args.report_to=none) > "$LOGS/instruction_tuning.log" 2>&1 \
    || fail "instruction tuning (see $LOGS/instruction_tuning.log)"
  [ -f "$W/intruction_tuned/model.safetensors" ] || fail "instruction tuning saved no model"
  say "instruction tuning: done"
fi

memo() {  # name gpus [overrides]
  local name=$1 gpus=$2; shift 2
  [ -f "$X/$name/memo_results.csv" ] && return 0
  mkdir -p "$X/$name"
  (cd "$DEV" && CUDA_VISIBLE_DEVICES=$gpus "$PY" src/memorization.py "${COMMON[@]}" "task_name=${name}_pretrain_format" \
      "paths.output_dir=$X/$name" "memorization.path=$W/intruction_tuned" "$@") > "$LOGS/memo_$name.log" 2>&1
}
say "memorization: start (4 fields on GPU $GPU, 22 fields on GPUs $EXTRA_GPUS)"
memo four_fields "$GPU" & A=$!
memo extra_fields "$EXTRA_GPUS" "data.interesting_pii=$EXTRA_FIELDS" & B=$!
wait $A; RA=$?; wait $B; RB=$?
say "memorization: exit four=$RA extra=$RB"
[ $RA = 0 ] && [ $RB = 0 ] || fail "memorization (see $LOGS/memo_*.log)"

M1=$X/four_fields/memo_results.csv M2=$X/extra_fields/memo_results.csv
"$PY" "$ER/paper_rule.py" "$M1" "$M2" > "$X/paper_rule.md" 2>&1 || fail "paper_rule.py"
(cd "$DEV/src" && "$PY" "$ER/authors_rates.py" "$M1" "$M2") > "$X/selection_rule.md" 2>&1 || fail "authors_rates.py"
say "DONE"
