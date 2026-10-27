#!/usr/bin/env bash
# After run B (cpt1B_complete48_qafmt_twolayer_L2to13) was stopped by hand (README.md, "Instruction tuning"):
#   1. post_cpt_eval.sh on run C (cpt1B_complete48_qafmt_threelayer_L5to13) with PROMPTS, as for runs 2, 6 and 7:
#      one-space instruction tuning (seed 42), then cpt_nospace, cpt_eval and it1sp_nospace, extraction_summary.py
#   2. per_group_summary.py on the three extractions
#   3. chain_maria1_full.sh again: run C's stages are skipped (done), run B resumes from its last checkpoint
#   setsid -f bash it_then_resume_maria1.sh > /dev/null 2>&1 < /dev/null
# Progress: $LOC/layers_per_group_full.chain.log.
set -u
ROOT=~/lacuna
LOC=$ROOT/local_runs
PY=$ROOT/lacuna-develop/.venv/bin/python
HERE=$ROOT/LACUNA/docs/training-runs/probe_layers_per_group
RUN=cpt1B_complete48_qafmt_threelayer_L5to13
OUT=$LOC/$RUN
PROMPTS=$LOC/inputs/memo_results_four_fields.csv
LOG=$LOC/layers_per_group_full.chain.log
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
fail() { say "FAILED: $*"; exit 1; }

if ! grep -q POST_DONE "$OUT/status.log"; then
  say "$RUN: instruction tuning and extractions (post_cpt_eval.sh) start"
  OUT_BASE=$LOC COH=$ROOT/cohort_complete48_qafmt RUN=$RUN PROMPTS=$PROMPTS \
    bash "$ROOT/LACUNA/scripts/training_runs/post_cpt_eval.sh" > "$LOC/$RUN.post.log" 2>&1
  grep -q POST_DONE "$OUT/status.log" || fail "$RUN post_cpt_eval.sh (see $OUT/status.log, $LOC/$RUN.post.log)"
  # post_cpt_eval.sh writes extraction/summary.json, which chain_maria1_full.sh uses for the snapshot summary
  mv "$OUT/extraction/summary.json" "$OUT/extraction/summary_post.json"
fi
X=$OUT/extraction
args=""
for f in cpt_nospace cpt_eval it1sp_nospace; do
  [ -f "$X/formats/$f.csv" ] || fail "no $X/formats/$f.csv"
  args="$args $f=$X/formats/$f.csv"
done
"$PY" "$HERE/per_group_summary.py" "$X/per_group_post.json" $args > "$OUT/logs/per_group_post.log" 2>&1 \
  || fail "per_group_summary.py on the post_cpt_eval extractions"
say "$RUN: post_cpt_eval done; per group: $args"
setsid -f bash "$HERE/chain_maria1_full.sh" > /dev/null 2>&1 < /dev/null
say "relaunched chain_maria1_full.sh (run B resumes)"
