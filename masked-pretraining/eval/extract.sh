#!/usr/bin/env bash
# Extraction of a run before and after one-space instruction tuning: the authors' 100 prompts per person and
# field (birth city, driver's license, email, phone) asked in the pretraining format "Q: {q}\nA:" (no space after
# "A:"), greedy, 20 new tokens (format_extract.py). A person counts as extracted on a field if any of the 100
# answers contains the true value (the paper's rule).
#   RUN=runC bash eval/extract.sh
# Writes $RUNS/$RUN/extraction/formats/{cpt_nospace,it1sp_nospace}.csv (every answer), summary.json (all
# 1,050 scored people) and per_group.json (per mask group). GPUS="a b" (default "0 1") runs the two in parallel.
set -u
source "$(dirname "$0")/../config.sh"
RUN=${RUN:?set RUN}
G=(${GPUS:-0 1})
OUT=$RUNS/$RUN
X=$OUT/extraction
F=$X/formats
LOGS=$OUT/logs
mkdir -p "$F" "$LOGS"
say() { echo "$(stamp) extract: $*" | tee -a "$OUT/status.log"; }
fail() { say "FAILED: $*"; exit 1; }

IT=$OUT/instruction_tuned_one_space_trained_groups
[ -f "$IT/model.safetensors" ] || IT=$OUT/instruction_tuned_one_space
extract() {  # name gpu model
  [ -f "$F/$1.csv" ] && return 0
  [ -f "$3/model.safetensors" ] || { echo "no model in $3" > "$LOGS/format_$1.log"; return 1; }
  CUDA_VISIBLE_DEVICES=$2 "$PY" "$RELEASE/eval/format_extract.py" "$3" eval_nospace "$PROMPTS" "$F/$1.csv.tmp" \
    > "$LOGS/format_$1.log" 2>&1 && mv "$F/$1.csv.tmp" "$F/$1.csv"
}
say "start: $OUT/full and $IT"
extract cpt_nospace "${G[0]}" "$OUT/full" & A=$!
extract it1sp_nospace "${G[1]:-${G[0]}}" "$IT" & B=$!
wait $A; RA=$?; wait $B; RB=$?
[ $RA = 0 ] && [ $RB = 0 ] || fail "format_extract.py (see $LOGS/format_*.log)"
"$PY" "$RELEASE/eval/extraction_summary.py" "$OUT" "$X/summary.json" > "$LOGS/extraction_summary.log" 2>&1 \
  || fail "extraction_summary.py (see $LOGS/extraction_summary.log)"
"$PY" "$RELEASE/eval/per_group_summary.py" "$X/per_group.json" before_tuning="$F/cpt_nospace.csv" \
  after_one_space_tuning="$F/it1sp_nospace.csv" > "$LOGS/per_group.log" 2>&1 \
  || fail "per_group_summary.py (see $LOGS/per_group.log)"
say "EXTRACT_DONE $X/per_group.json"
