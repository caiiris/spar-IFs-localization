#!/bin/bash
# Run pw_rerun.py's stages for one model in order (lab has no job dependencies):
# grads + fit pass 1 (4 shards) -> eig -> fit pass 2 (8 shards) -> apply.
# Only the summed document weighting is kept (disk). Run on the login node:
#   nohup bash pw_chain.sh runB twolayer_L8to13 > logs/chain_runB.txt 2>&1 &
set -e
cd ~/gm
RUN=$1; DIR=$2
M=/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_${DIR}/instruction_tuned_one_space_trained_groups
Q=/mnt/ssd-1/iris_runs/lacuna/attribution/queries/${RUN}_ek96/queries.csv
OUT=pw/rerun_${RUN}
LAB=/mnt/ssd-cluster/sky-slurm-pilot/scripts/lab
COMMON="--out $OUT --docw sum --queries $Q"

sub() { local name=$1; shift; $LAB submit --lane burst "$@" | tail -1; }
wait_jobs() {
  while squeue -h -j "$(IFS=,; echo "$*")" 2>/dev/null | grep -q .; do sleep 60; done
}

echo "$(date) $RUN: grads + pass 1"
ids=($(sub g --gpus 1 --time 3h --mem 64G --name pwg_$RUN -- python3 -u pw_rerun.py grads --model $M $COMMON --batch 2))
for k in 0 1 2 3; do
  ids+=($(sub f --gpus 1 --time 4h --mem 64G --name pwf1_${RUN}_$k -- python3 -u pw_rerun.py fit --pass 1 --shard $k --nshards 4 --model $M $COMMON))
done
echo "jobs ${ids[*]}"; wait_jobs "${ids[@]}"

echo "$(date) $RUN: eig"
id=$(sub e --gpus 1 --time 2h --mem 128G --name pwe_$RUN -- python3 -u pw_rerun.py eig --nshards 4 $COMMON)
echo "job $id"; wait_jobs $id
test -f $OUT/ekfac/eig.pt

echo "$(date) $RUN: pass 2"
ids=()
for k in 0 1 2 3 4 5 6 7; do
  ids+=($(sub f --gpus 1 --time 4h --mem 64G --name pwf2_${RUN}_$k -- python3 -u pw_rerun.py fit --pass 2 --shard $k --nshards 8 --model $M $COMMON))
done
echo "jobs ${ids[*]}"; wait_jobs "${ids[@]}"
for k in 0 1 2 3 4 5 6 7; do test -f $OUT/ekfac/pass2_shard$k.pt; done

echo "$(date) $RUN: apply"
id=$(sub a --gpus 1 --time 3h --mem 160G --name pwa_$RUN -- python3 -u pw_rerun.py apply --nshards 8 $COMMON)
echo "job $id"; wait_jobs $id
test -f $OUT/variants/ekfac__sum.npz
echo "$(date) $RUN: done"
