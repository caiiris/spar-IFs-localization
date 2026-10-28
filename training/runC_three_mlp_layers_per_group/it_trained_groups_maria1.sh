#!/usr/bin/env bash
# Run C instruction-tuned on the people of its trained groups only (README, "Instruction tuning on the trained groups only"):
#   1. the authors' instruction tuning (src/instruction_tuning.py; same settings and overrides as the one-space
#      tuning in post_cpt_eval.sh, seed 42) on instruction_data_one_space_groups035 (it_trained_groups_data.py),
#      into $OUT/instruction_tuned_one_space_groups035
#   2. format_extract.py (eval_nospace) on the authors' 100 prompts -> extraction/formats/it1sp_groups035_nospace.csv
#   3. per_group_summary.py on cpt_nospace, it1sp_nospace and it1sp_groups035_nospace -> extraction/per_group_it_groups035.json
# RUN=name tunes another run with the same groups (default run C). GPU=N (default 0). AFTER_RUN_B=1 first waits for run B's chain to finish (CHAIN_FULL_DONE).
#   GPU=7 setsid -f bash it_trained_groups_maria1.sh > /dev/null 2>&1 < /dev/null
# Progress: $OUT/status.log ("itg: ..." lines, ends with ITG_DONE).
set -u
GPU=${GPU:-0}
AFTER_RUN_B=${AFTER_RUN_B:-0}
ROOT=${LACUNA_ROOT:-~/lacuna}
DEV=${LACUNA_DEV:-$ROOT/lacuna-develop}
PY=$DEV/.venv/bin/python
LOC=$ROOT/local_runs
RUN=${RUN:-cpt1B_complete48_qafmt_threelayer_L5to13}
OUT=$LOC/$RUN
COH=$ROOT/cohort_complete48_qafmt
HFL=$ROOT/extraction_rate/hf_local
D=$LOC/inputs/instruction_data_one_space_groups035
PROMPTS=$LOC/inputs/memo_results_four_fields.csv
TR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/pipeline
PROBE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/probe_layers_per_group
IT=$OUT/instruction_tuned_one_space_groups035
F=$OUT/extraction/formats
LOGS=$OUT/logs
export HF_HUB_OFFLINE=1 HF_DATASETS_TRUST_REMOTE_CODE=1
say() { echo "$(date -u +%FT%TZ) itg: $*" >> "$OUT/status.log"; }
fail() { say "FAILED: $*"; exit 1; }

[ -f "$D/kept_people.json" ] || fail "no filtered instruction data $D (run it_trained_groups_data.py)"
if [ "$AFTER_RUN_B" = 1 ]; then
  say "waiting for run B's chain (CHAIN_FULL_DONE)"
  until grep -q CHAIN_FULL_DONE "$LOC/layers_per_group_full.chain.log"; do sleep 300; done
fi
say "start on GPU $GPU (data $D)"

if [ ! -f "$IT/model.safetensors" ]; then
  mkdir -p "$OUT/it_run_one_space_groups035"
  (cd "$DEV" && CUDA_VISIBLE_DEVICES=$GPU "$PY" src/instruction_tuning.py experiments=OLMo_Mask_Train_FullSubset \
      training.report_to=none "instruction_tuning.data_path=$D" "data.experiment_metadata_path=$COH/experiment_metadata" \
      "data.personal_info=$HFL/PANORAMA-Plus" "data.pii_sentences=$HFL/PANORAMA" \
      seed=42 "task_name=${RUN}_it1sp_groups035" "paths.output_dir=$OUT/it_run_one_space_groups035" \
      "instruction_tuning.path=$OUT/full" "instruction_tuning.training_args.output_dir=$IT" \
      instruction_tuning.training_args.report_to=none) > "$LOGS/instruction_tuning_one_space_groups035.log" 2>&1 \
    || fail "instruction tuning (see $LOGS/instruction_tuning_one_space_groups035.log)"
  [ -f "$IT/model.safetensors" ] || fail "instruction tuning saved no model"
  rm -rf "$IT"/checkpoint-*
  say "instruction tuning done"
fi

if [ ! -f "$F/it1sp_groups035_nospace.csv" ]; then
  CUDA_VISIBLE_DEVICES=$GPU "$PY" "$TR/format_extract.py" "$IT" eval_nospace "$PROMPTS" "$F/it1sp_groups035_nospace.csv.tmp" \
    > "$LOGS/format_it1sp_groups035_nospace.log" 2>&1 || fail "format_extract.py (see $LOGS/format_it1sp_groups035_nospace.log)"
  mv "$F/it1sp_groups035_nospace.csv.tmp" "$F/it1sp_groups035_nospace.csv"
  say "extraction done: $(tail -n 1 "$LOGS/format_it1sp_groups035_nospace.log")"
fi

"$PY" "$PROBE/per_group_summary.py" "$OUT/extraction/per_group_it_groups035.json" cpt_nospace="$F/cpt_nospace.csv" \
  it1sp_nospace="$F/it1sp_nospace.csv" it1sp_groups035_nospace="$F/it1sp_groups035_nospace.csv" \
  > "$LOGS/per_group_it_groups035.log" 2>&1 || fail "per_group_summary.py"
say "per group: $OUT/extraction/per_group_it_groups035.json"
say "ITG_DONE"
