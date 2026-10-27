#!/usr/bin/env bash
# After cpt_1b.sh finishes (RUN_DONE in status.log): the authors' instruction tuning (1 GPU, as their
# scripts/instruction_tuning_memorization.sh), then their memorization.py on the 4 fields (1 GPU) and the
# other 22 (7 GPUs) as in docs/extraction-rate/scripts/run.sh, then paper_rule.py, authors_rates.py and
# rescore.py. Then one-space instruction tuning (the authors' instruction data rewritten with one space
# after "A:", as in pretraining) and the official eval's prompts asked as "Q: {q}\nA:" before and after
# both instruction tunings (format_extract.py, extraction_summary.py). Inputs point at the new cohort
# (experiment_metadata, instruction_data). Outputs under $OUT/{intruction_tuned,instruction_tuned_one_space,extraction}.
# Usage: RUN=cpt1B_complete48_eval setsid nohup bash post_cpt_eval.sh > ~/lacuna/training-runs/$RUN.post.log 2>&1 < /dev/null &
# PROMPTS=FILE (a memo_results.csv of the same cohort, e.g. another run's four_fields) skips the authors'
# instruction tuning, memorization.py and its scoring, and takes the 100 prompts per person and field from
# FILE. Only cpt_nospace, cpt_eval and it1sp_nospace are then measured.
# OUT_BASE=DIR reads and writes the run folder in DIR instead of ~/lacuna/training-runs.
# Also works on a structmask_fixes/probe.sh run folder (waits for PROBE_DONE instead of RUN_DONE).
# GPUS="a b c d" (with PROMPTS) runs the one-space instruction tuning and the extractions on those four GPUs
# and waits only for them to be free, instead of GPUs 0-3 after all 8 are free.
set -u
PROMPTS=${PROMPTS:-}
RUN=${RUN:?}
ROOT=~/lacuna
DEV=$ROOT/lacuna-develop
PY=$DEV/.venv/bin/python
OUT=${OUT_BASE:-$ROOT/training-runs}/$RUN
COH=${COH:-$ROOT/cohort_complete48}
HFL=$ROOT/extraction_rate/hf_local
ER=$ROOT/LACUNA/docs/extraction-rate/scripts
HERE=$ROOT/LACUNA/scripts/training_runs
SSD=$ROOT/LACUNA/docs/training-runs/run2_elementwise_mask/instruction-tuning/single_space_data.py
X=$OUT/extraction
LOGS=$OUT/logs
EXTRA_FIELDS="['Age','Nationality','Children Count','National ID','Spouse Name','Passport Number','Work Phone','Address','Work Email','Birth Date','Education Info','Net Worth','Employer','Job Title','Annual Salary','Credit Score','Social Media Handles','Blood Type','Allergies','Disability','Emergency Contact Name','Emergency Contact Phone']"
export HF_HUB_OFFLINE=1 HF_DATASETS_TRUST_REMOTE_CODE=1
mkdir -p "$X" "$LOGS"

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "$(stamp) post: $*" | tee -a "$OUT/status.log"; }
fail() { say "FAILED: $*"; exit 1; }

say "waiting for the CPT run to finish"
until grep -qE "^([0-9TZ:-]+ RUN_DONE|PROBE_DONE)$" "$OUT/status.log"; do sleep 600; done
[ -f "$OUT/full/model.safetensors" ] || fail "no CPT model in $OUT/full"
if [ -n "${GPUS:-}" ]; then
  G=($GPUS)
  until [ "$(nvidia-smi -i "$(echo "$GPUS" | tr ' ' ,)" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 < 1024' | wc -l)" -ge 4 ]; do sleep 120; done
else
  G=(0 1 2 3)
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 < 1024' | wc -l)" -ge 8 ]; do sleep 120; done
fi

COMMON=(experiments=OLMo_Mask_Train_FullSubset training.report_to=none
        "instruction_tuning.data_path=$COH/instruction_data" "data.experiment_metadata_path=$COH/experiment_metadata"
        "data.personal_info=$HFL/PANORAMA-Plus" "data.pii_sentences=$HFL/PANORAMA")

if [ -n "$PROMPTS" ]; then
  [ -f "$PROMPTS" ] || fail "no prompts file $PROMPTS"
  M1=$PROMPTS
  say "prompts from $PROMPTS; skipping the authors' instruction tuning and memorization eval"
else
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
fi

# ---- training-format extraction and one-space instruction tuning ----
# The authors' instruction data puts three spaces between "A:" and the answer; pretraining has one
# (docs/training-runs/run2_elementwise_mask README). Rewrite it with one space, instruction-tune on that
# (seed 42), and ask every model the official eval's prompts as "Q: {q}\nA:" (format_extract.py).
# Outputs: $OUT/instruction_tuned_one_space, $X/formats/*.csv, $X/summary.json.
F=$X/formats
mkdir -p "$F"
D1=$COH/instruction_data_one_space
if [ ! -f "$D1/excluded_person_ids.json" ]; then
  say "one-space instruction data: build"
  SRC=$OUT/it_src_copy
  rm -rf "$SRC" "$D1" && cp -rL "$COH/instruction_data" "$SRC" && chmod -R u+w "$SRC" || fail "copy instruction data"
  "$PY" "$SSD" "$SRC" "$D1" > "$LOGS/single_space_data.log" 2>&1 || fail "single_space_data.py (see $LOGS/single_space_data.log)"
  rm -rf "$SRC"
  grep -q "{3: " "$LOGS/single_space_data.log" || fail "instruction data did not have three spaces after A: (see $LOGS/single_space_data.log)"
fi
if [ ! -f "$OUT/instruction_tuned_one_space/model.safetensors" ]; then
  say "one-space instruction tuning: start"
  mkdir -p "$OUT/it_run_one_space"
  (cd "$DEV" && CUDA_VISIBLE_DEVICES=${G[0]} "$PY" src/instruction_tuning.py "${COMMON[@]/instruction_tuning.data_path=*/instruction_tuning.data_path=$D1}" \
      seed=42 "task_name=${RUN}_it1sp" "paths.output_dir=$OUT/it_run_one_space" "instruction_tuning.path=$OUT/full" \
      "instruction_tuning.training_args.output_dir=$OUT/instruction_tuned_one_space" \
      instruction_tuning.training_args.report_to=none) > "$LOGS/instruction_tuning_one_space.log" 2>&1 \
    || fail "one-space instruction tuning (see $LOGS/instruction_tuning_one_space.log)"
  [ -f "$OUT/instruction_tuned_one_space/model.safetensors" ] || fail "one-space instruction tuning saved no model"
  rm -rf "$OUT/instruction_tuned_one_space"/checkpoint-*
  say "one-space instruction tuning: done"
fi
extract() {  # name gpu model format
  [ -f "$F/$1.csv" ] && return 0
  CUDA_VISIBLE_DEVICES=$2 "$PY" "$HERE/format_extract.py" "$3" "$4" "$M1" "$F/$1.csv.tmp" > "$LOGS/format_$1.log" 2>&1 \
    && mv "$F/$1.csv.tmp" "$F/$1.csv"
}
say "training-format extraction: start (4 models x formats on GPUs 0-3)"
extract cpt_nospace ${G[0]} "$OUT/full" eval_nospace & E1=$!
extract cpt_eval ${G[1]} "$OUT/full" eval & E2=$!
E3=
[ -z "$PROMPTS" ] && { extract it_nospace ${G[2]} "$OUT/intruction_tuned" eval_nospace & E3=$!; }
extract it1sp_nospace ${G[3]} "$OUT/instruction_tuned_one_space" eval_nospace & E4=$!
R=0; for p in $E1 $E2 $E3 $E4; do wait $p || R=1; done
[ $R = 0 ] || fail "format_extract.py (see $LOGS/format_*.log)"
"$PY" "$HERE/extraction_summary.py" "$OUT" "$X/summary.json" > "$LOGS/extraction_summary.log" 2>&1 || fail "extraction_summary.py"
say "extraction summary: $X/summary.json"
say "POST_DONE"
