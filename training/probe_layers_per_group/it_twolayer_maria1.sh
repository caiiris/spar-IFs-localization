#!/usr/bin/env bash
# Instruction tuning of the two-layer full run (cpt1B_complete48_qafmt_twolayer_L8to13), both ways run C was tuned:
#   1. post_cpt_eval.sh with PROMPTS: one-space tuning on everyone (instruction_tuned_one_space) and the three
#      training-format extractions (cpt_nospace, cpt_eval, it1sp_nospace); its summary goes to summary_post.json
#      so the chain's snapshot summary isn't overwritten
#   2. per_group_summary.py on those -> extraction/per_group_post.json
#   3. it_trained_groups_data.py, if its output isn't there yet (on maria-1 it was, from run C), then
#      it_trained_groups_maria1.sh: one-space tuning on groups 0, 3, 5's people only
#      (instruction_tuned_one_space_groups035) and its extraction -> extraction/per_group_it_groups035.json
#   setsid -f bash it_twolayer_maria1.sh > /dev/null 2>&1 < /dev/null
# Progress: $OUT/status.log ("it2:", "post:" and "itg:" lines, ends with IT2_DONE).
set -u
ROOT=${LACUNA_ROOT:-~/lacuna}
LOC=$ROOT/local_runs
RUN=cpt1B_complete48_qafmt_twolayer_L8to13
OUT=$LOC/$RUN
X=$OUT/extraction
PY=$ROOT/lacuna-develop/.venv/bin/python
PROBE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/probe_layers_per_group
RUNC=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/runC_three_mlp_layers_per_group
say() { echo "$(date -u +%FT%TZ) it2: $*" >> "$OUT/status.log"; }
fail() { say "FAILED: $*"; exit 1; }

grep -q CHAIN_TWOLAYER_DONE "$LOC/twolayer_L8to13_full.chain.log" || fail "two-layer chain not done"
if [ ! -f "$X/summary_post.json" ]; then
  [ -f "$X/snapshot_summary.json" ] || cp "$X/summary.json" "$X/snapshot_summary.json" || fail "keep snapshot summary"
  say "post_cpt_eval start"
  OUT_BASE=$LOC COH=$ROOT/cohort_complete48_qafmt RUN=$RUN PROMPTS=$LOC/inputs/memo_results_four_fields.csv \
    bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/pipeline/post_cpt_eval.sh" > "$LOC/$RUN.post.log" 2>&1
  grep -q POST_DONE "$OUT/status.log" || fail "post_cpt_eval (see $LOC/$RUN.post.log)"
  mv "$X/summary.json" "$X/summary_post.json" && cp "$X/snapshot_summary.json" "$X/summary.json" || fail "summary files"
fi

F=$X/formats
"$PY" "$PROBE/per_group_summary.py" "$X/per_group_post.json" cpt_nospace="$F/cpt_nospace.csv" \
  cpt_eval="$F/cpt_eval.csv" it1sp_nospace="$F/it1sp_nospace.csv" > "$OUT/logs/per_group_post.log" 2>&1 \
  || fail "per_group_summary.py"
say "per group: $X/per_group_post.json"

D=$LOC/inputs/instruction_data_one_space_groups035
if [ ! -f "$D/kept_people.json" ]; then
  "$PY" "$RUNC/it_trained_groups_data.py" "$ROOT/cohort_complete48_qafmt/instruction_data_one_space" "$D" \
    > "$OUT/logs/it_trained_groups_data.log" 2>&1 || fail "it_trained_groups_data.py (see $OUT/logs/it_trained_groups_data.log)"
fi
RUN=$RUN GPU=0 bash "$RUNC/it_trained_groups_maria1.sh"
grep -q "itg: ITG_DONE" "$OUT/status.log" || fail "trained-groups tuning (see $OUT/status.log)"
say "IT2_DONE"
