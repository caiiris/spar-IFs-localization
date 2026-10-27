#!/usr/bin/env bash
# Run 2's per-prompt answers in the pretraining format, for the wrong-answer comparison with run 6
# (cpt1B_complete48_qafmt_mlponly/extraction/error_analysis.py). The CSVs behind run 2's README numbers were
# written on a machine that no longer exists, so this regenerates them on iris from the archived models.
# Prompts: run 6's official memo_results.csv (the authors' 100 prompts per person and field, same cohort).
#   cpt_nospace:   full/, "Q: {q}\nA:"
#   it1sp_nospace: instruction_tuned_one_space/, "Q: {q}\nA:"
#   setsid -f bash run2_formats.sh > /dev/null 2>&1 < /dev/null      (iris; GPUs 2 and 3)
# Progress: $F/status.log (ends with FORMATS_DONE).
set -u
PY=~/lacuna/lacuna-develop/.venv/bin/python
M=/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt
PROMPTS=/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_mlponly/extraction/four_fields/memo_results.csv
F=/mnt/ssd-1/iris_runs/lacuna/training-runs/cpt1B_complete48_qafmt/extraction_formats
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HUB_OFFLINE=1
mkdir -p "$F/logs"
say() { echo "$(date -u +%FT%TZ) $*" >> "$F/status.log"; }
extract() {  # name model gpu
  [ -f "$F/$1.csv" ] && return 0
  say "$1: start on GPU $3"
  CUDA_VISIBLE_DEVICES=$3 "$PY" "$HERE/format_extract.py" "$2" eval_nospace "$PROMPTS" "$F/$1.csv.tmp" \
    > "$F/logs/$1.log" 2>&1 && mv "$F/$1.csv.tmp" "$F/$1.csv"
  say "$1: exit $? ($(tail -1 "$F/logs/$1.log"))"
}
extract cpt_nospace "$M/full" 2 &
extract it1sp_nospace "$M/instruction_tuned_one_space" 3 &
wait
say "FORMATS_DONE"
