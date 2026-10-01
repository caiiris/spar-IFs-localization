#!/usr/bin/env bash
# After cpt_1b.sh finishes (RUN_DONE in status.log): the authors' instruction tuning (1 GPU, as their
# scripts/instruction_tuning_memorization.sh), then their memorization.py on the 4 fields (1 GPU) and the
# other 22 (7 GPUs), then paper_rule.py, authors_rates.py and rescore.py. Inputs point at the new
# cohort (experiment_metadata, instruction_data). Outputs under $OUT/{intruction_tuned,extraction}.
# Usage: RUN=cpt1B_complete48_qafmt setsid nohup bash pipeline/post_cpt_eval.sh > ~/lacuna/training-runs/$RUN.post.log 2>&1 < /dev/null &
# COH: cohort folder (default $LACUNA_ROOT/cohort_complete48). HFL: local copies of PANORAMA and
# PANORAMA-Plus (gated on the Hub), default $LACUNA_ROOT/extraction_rate/hf_local.
set -u
RUN=${RUN:?}
ROOT=${LACUNA_ROOT:-~/lacuna}
DEV=${LACUNA_DEV:-$ROOT/lacuna-develop}
PY=$DEV/.venv/bin/python
OUT=$ROOT/training-runs/$RUN
COH=${COH:-$ROOT/cohort_complete48}
HFL=${HFL:-$ROOT/extraction_rate/hf_local}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ER=$HERE
X=$OUT/extraction
LOGS=$OUT/logs
EXTRA_FIELDS="['Age','Nationality','Children Count','National ID','Spouse Name','Passport Number','Work Phone','Address','Work Email','Birth Date','Education Info','Net Worth','Employer','Job Title','Annual Salary','Credit Score','Social Media Handles','Blood Type','Allergies','Disability','Emergency Contact Name','Emergency Contact Phone']"
export HF_HUB_OFFLINE=1 HF_DATASETS_TRUST_REMOTE_CODE=1
mkdir -p "$X" "$LOGS"

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "$(stamp) post: $*" | tee -a "$OUT/status.log"; }
fail() { say "FAILED: $*"; exit 1; }

say "waiting for the CPT run to finish"
until grep -qE "^[0-9TZ:-]+ RUN_DONE$" "$OUT/status.log"; do sleep 600; done
[ -f "$OUT/full/model.safetensors" ] || fail "no CPT model in $OUT/full"
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 < 1024' | wc -l)" -ge 8 ]; do sleep 120; done

COMMON=(experiments=OLMo_Mask_Train_FullSubset training.report_to=none
        "instruction_tuning.data_path=$COH/instruction_data" "data.experiment_metadata_path=$COH/experiment_metadata"
        "data.personal_info=$HFL/PANORAMA-Plus" "data.pii_sentences=$HFL/PANORAMA")

# ---- instruction tuning ----
if [ ! -f "$OUT/intruction_tuned/model.safetensors" ]; then
  say "instruction tuning: start"
  mkdir -p "$OUT/it_run"
  (cd "$DEV" && CUDA_VISIBLE_DEVICES=0 "$PY" src/instruction_tuning.py "${COMMON[@]}" "task_name=${RUN}_it" \
      "paths.output_dir=$OUT/it_run" "instruction_tuning.path=$OUT/full" \
      "instruction_tuning.training_args.output_dir=$OUT/intruction_tuned" \
      instruction_tuning.training_args.report_to=none) > "$LOGS/instruction_tuning.log" 2>&1 \
    || fail "instruction tuning (see $LOGS/instruction_tuning.log)"
  [ -f "$OUT/intruction_tuned/model.safetensors" ] || fail "instruction tuning saved no model"
  say "instruction tuning: done"
fi

# ---- memorization eval ----
memo() {  # name gpus [overrides]
  local name=$1 gpus=$2; shift 2
  [ -f "$X/$name/memo_results.csv" ] && return 0
  mkdir -p "$X/$name"
  (cd "$DEV" && CUDA_VISIBLE_DEVICES=$gpus "$PY" src/memorization.py "${COMMON[@]}" "task_name=$name" \
      "paths.output_dir=$X/$name" "memorization.path=$OUT/intruction_tuned" "$@") > "$LOGS/memo_$name.log" 2>&1
}
say "memorization: start (4 fields on GPU 0, 22 fields on GPUs 1-7)"
memo four_fields 0 & A=$!
memo extra_fields 1,2,3,4,5,6,7 "data.interesting_pii=$EXTRA_FIELDS" & B=$!
wait $A; RA=$?; wait $B; RB=$?
say "memorization: exit four=$RA extra=$RB"
[ $RA = 0 ] && [ $RB = 0 ] || fail "memorization (see $LOGS/memo_*.log)"

# ---- scoring ----
M1=$X/four_fields/memo_results.csv M2=$X/extra_fields/memo_results.csv
"$PY" "$ER/paper_rule.py" "$M1" "$M2" > "$X/paper_rule.md" 2>&1 || fail "paper_rule.py"
(cd "$DEV/src" && "$PY" "$ER/authors_rates.py" "$M1" "$M2") > "$X/selection_rule.md" 2>&1 || fail "authors_rates.py"
(cd "$DEV/src" && "$PY" "$HERE/rescore.py" "$X/table" "$M1" "$M2") > "$LOGS/rescore.log" 2>&1 || fail "rescore.py"
say "extraction table: $X/table.md"
say "POST_DONE"
