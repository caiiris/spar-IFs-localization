#!/usr/bin/env bash
# Per-field error analysis of run 2 after the authors' instruction tuning (official eval, all 26 fields),
# with the same scripts as the released model's analysis (docs/extraction-rate/field-analysis.md).
#   bash run.sh            (maria-1, from this folder; writes results/ here)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$HERE/../../../.."
PY=~/lacuna/lacuna-develop/.venv/bin/python
RUN=~/lacuna/training-runs/cpt1B_complete48_qafmt/extraction
WORK=/tmp/fa_run2
export LACUNA_COHORT=~/lacuna/cohort_complete48
export EXCL=~/lacuna/cohort_complete48/instruction_data/excluded_person_ids.json
export MEMO_CSVS=$RUN/four_fields/memo_results.csv,$RUN/extra_fields/memo_results.csv

rm -rf "$WORK" && mkdir -p "$WORK" "$HERE/results"
cp "$REPO"/docs/extraction-rate/scripts/{field_analysis,field_checks,attractors,format_burden,tok_len,consistent,nat_edu,sm_check}.py \
   "$REPO"/docs/dataset-artifacts/scripts/common.py "$WORK"/
cd "$WORK"
R="$HERE/results"
$PY field_analysis.py "$R/field_analysis.json" > "$R/field_analysis_run.log" 2>&1 &
$PY field_checks.py "$R/field_checks.json" > "$R/field_checks_run.log" 2>&1 &
$PY attractors.py "$R/attractors.json" > "$R/attractors_run.log" 2>&1 &
$PY format_burden.py "$R/format_burden.json" > "$R/format_burden_run.log" 2>&1 &
$PY tok_len.py "$R/token_lengths.json" > "$R/tok_len_run.log" 2>&1 &
$PY consistent.py "$R/consistency.json" > "$R/consistent_run.log" 2>&1 &
$PY nat_edu.py "$R/nat_edu.json" > "$R/nat_edu_run.log" 2>&1 &
$PY sm_check.py > "$R/sm_check.log" 2>&1 &
wait
echo DONE
