#!/usr/bin/env bash
# The 11 conditions of README.md, one GPU each, as 8 queues (two waves).
#   SEED42_META=DIR SEED42_IT=DIR setsid nohup bash launch_all.sh > ~/lacuna/it_experiments/launch.log 2>&1 < /dev/null &
set -u
: "${SEED42_META:?}" "${SEED42_IT:?}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D=~/lacuna/it_experiments/data
REL=~/lacuna/released_1B_masked
Q2=~/lacuna/training-runs/cpt1B_complete48_qafmt/full
C=~/lacuna/cohort_complete48
for d in "$D/q2_1sp" "$D/rel_1sp"; do [ -f "$d/excluded_person_ids.json" ] || { echo "missing $d (run single_space_data.py)"; exit 1; }; done
~/lacuna/lacuna-develop/.venv/bin/python "$HERE/check_inputs.py" || { echo "input checks failed"; exit 1; }

CONDITIONS=(
  "rel_s42 $REL $SEED42_IT $SEED42_META 42 released_all"
  "rel_s1 $REL $SEED42_IT $SEED42_META 1 released_all"
  "rel_s2 $REL $SEED42_IT $SEED42_META 2 released_all"
  "rel_s3 $REL $SEED42_IT $SEED42_META 3 released_all"
  "rel_s4 $REL $SEED42_IT $SEED42_META 4 released_all"
  "q2_s1 $Q2 $C/instruction_data $C/experiment_metadata 1 all"
  "q2_s2 $Q2 $C/instruction_data $C/experiment_metadata 2 all"
  "q2_s3 $Q2 $C/instruction_data $C/experiment_metadata 3 all"
  "q2_s4 $Q2 $C/instruction_data $C/experiment_metadata 4 all"
  "rel_1sp $REL $D/rel_1sp $SEED42_META 42 released_all"
  "q2_1sp $Q2 $D/q2_1sp $C/experiment_metadata 42 all"
)
queue() {  # gpu, then condition indices
  local gpu=$1; shift
  for i in "$@"; do
    set -- ${CONDITIONS[$i]}
    bash "$HERE/run_condition.sh" "$1" "$2" "$3" "$4" "$5" "$gpu" "$6"
  done
}
for gpu in 0 1 2 3 4 5 6 7; do
  idx=(); for ((i = gpu; i < ${#CONDITIONS[@]}; i += 8)); do idx+=("$i"); done
  queue "$gpu" "${idx[@]}" &
done
wait
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) ALL_DONE"
