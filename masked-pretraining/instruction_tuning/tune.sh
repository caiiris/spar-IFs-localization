#!/usr/bin/env bash
# One-space instruction tuning of a pretrained run: the authors' src/instruction_tuning.py with their settings
# (OLMo_Mask_Train_FullSubset: LoRA rank 16, alpha 8, on q/k/v/o/gate/up/down of layers 14-15 only, which no
# mask includes, merged afterwards; lr 1.5e-4, 10 epochs, the checkpoint with the lowest eval loss kept; seed 42;
# 1 GPU), on their instruction data rewritten with one space after "A:" as in pretraining.
#
# Never tune on the authors' instruction data as is: it puts three spaces between "A:" and the answer, which
# cost run 2 much of what it memorized (83.8% of people extracted before tuning, 66.4% after their tuning,
# 86.2% after one-space tuning).
#
#   RUN=runC GROUPS_KEEP=0,3,5 bash instruction_tuning/tune.sh
# GROUPS_KEEP (optional) keeps only the tuning people of those groups (runs B, C, hybrid: 0,3,5): tuning on
# people from groups the model never learned teaches it to answer about people it doesn't know. GPU=N (default 0).
# Output: $RUNS/$RUN/instruction_tuned_one_space (all groups) or .../instruction_tuned_one_space_trained_groups.
set -u
source "$(dirname "$0")/../config.sh"
RUN=${RUN:?set RUN}
GPU=${GPU:-0}
OUT=$RUNS/$RUN
LOGS=$OUT/logs
mkdir -p "$LOGS"
say() { echo "$(stamp) tune: $*" | tee -a "$OUT/status.log"; }
fail() { say "FAILED: $*"; exit 1; }
[ -f "$OUT/full/model.safetensors" ] || fail "no pretrained model in $OUT/full"

D1=$WORK/instruction_data_one_space
if [ ! -f "$D1/excluded_person_ids.json" ]; then
  say "one-space instruction data: build $D1"
  SRC=$WORK/instruction_data_copy
  rm -rf "$SRC" "$D1" && cp -rL "$INSTRUCTION_DATA" "$SRC" && chmod -R u+w "$SRC" || fail "copy instruction data"
  "$PY" "$RELEASE/instruction_tuning/single_space_data.py" "$SRC" "$D1" > "$WORK/single_space_data.log" 2>&1 \
    || fail "single_space_data.py (see $WORK/single_space_data.log)"
  rm -rf "$SRC"
  grep -q "{3: " "$WORK/single_space_data.log" || fail "the instruction data did not have three spaces after A: (see $WORK/single_space_data.log)"
fi

D=$D1
IT=$OUT/instruction_tuned_one_space
if [ -n "${GROUPS_KEEP:-}" ]; then
  D=$WORK/instruction_data_one_space_groups${GROUPS_KEEP//,/}
  IT=$OUT/instruction_tuned_one_space_trained_groups
  if [ ! -f "$D/kept_people.json" ]; then
    "$PY" "$RELEASE/instruction_tuning/trained_groups_data.py" "$D1" "$D" --cohort "$COHORT" --people "$PANORAMA_PLUS" \
      --keep "$GROUPS_KEEP" > "$WORK/trained_groups_data_${GROUPS_KEEP//,/}.log" 2>&1 \
      || fail "trained_groups_data.py (see $WORK/trained_groups_data_${GROUPS_KEEP//,/}.log)"
  fi
fi
# instruction_tuning.py rebuilds the data from PANORAMA and writes it into data_path if it can't load it there
[ -f "$D/dataset_dict.json" ] || fail "no instruction data at $D"

if [ ! -f "$IT/model.safetensors" ]; then
  say "start on GPU $GPU (data $D, output $IT)"
  mkdir -p "$OUT/it_run_$(basename "$IT")"
  (cd "$AUTHORS_DIR" && CUDA_VISIBLE_DEVICES=$GPU "$PY" src/instruction_tuning.py experiments=OLMo_Mask_Train_FullSubset \
      training.report_to=none "instruction_tuning.data_path=$D" seed=42 "task_name=${RUN}_$(basename "$IT")" \
      "paths.output_dir=$OUT/it_run_$(basename "$IT")" "instruction_tuning.path=$OUT/full" \
      "instruction_tuning.training_args.output_dir=$IT" instruction_tuning.training_args.report_to=none) \
    > "$LOGS/$(basename "$IT").log" 2>&1 || fail "instruction tuning (see $LOGS/$(basename "$IT").log)"
  [ -f "$IT/model.safetensors" ] || fail "instruction tuning saved no model"
  rm -rf "$IT"/checkpoint-*
fi
say "TUNE_DONE $IT"
