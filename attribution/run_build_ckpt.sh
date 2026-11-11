#!/usr/bin/env bash
# Subset cosine on mid-training snapshots of the masked pretraining run (before
# instruction tuning), same n20 queries, to see whether the mask-layer signal is
# stronger while the facts are still being learned (TracIn-style). Snapshots hold
# only weights and config, so each gets a local folder of symlinks plus full/'s
# tokenizer files. Output subset_cosine/ck<step>_<run>.
#   GPUS=6,7 bash run_build_ckpt.sh runB:02000 runC:02000 ...
set -u
A=/mnt/ssd-1/iris_runs/lacuna/attribution
LOCAL=$HOME/lacuna/attribution_local
declare -A FULL=( [run6]=$HOME/lacuna/training-runs/cpt1B_complete48_qafmt_mlponly/full
                  [runB]=$HOME/lacuna/local_runs/cpt1B_complete48_qafmt_twolayer_L8to13/full
                  [runC]=$HOME/lacuna/local_runs/cpt1B_complete48_qafmt_threelayer_L5to13/full )
export CUDA_VISIBLE_DEVICES=${GPUS:-6,7}
export NPROC=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
export INDEX=$A/index/prose_tokens
for MS in "$@"; do
  M=${MS%%:*}; STEP=${MS##*:}
  NAME=ck${STEP}_$M
  SNAP=${FULL[$M]}/snapshots/step-$STEP
  MD=$LOCAL/ckpt_models/$NAME
  mkdir -p $MD
  for f in $SNAP/*; do ln -sfn $f $MD/; done
  for f in ${FULL[$M]}/tokenizer*.json ${FULL[$M]}/special_tokens_map.json; do [ -e "$f" ] && ln -sfn $f $MD/; done
  export RUN=$LOCAL/$NAME/projected_n20 MODEL_DIR=$MD QUERIES=$A/queries/${M}_n20/query_ds
  OUT=$A/subset_cosine/$NAME
  if [ ! -e "$OUT/dots.npy" ]; then
    mkdir -p "$RUN"
    python3 -c 'import os, sys; sys.stdout.write(os.path.expandvars(open(sys.argv[1]).read()))' $A/scripts/build_projected.yaml > $RUN/build.yaml
    echo "$(date -u +%FT%TZ) build $NAME start on GPUs $CUDA_VISIBLE_DEVICES (model $SNAP)"
    (cd $RUN && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MASTER_PORT=$((30300 + RANDOM % 20 * 2)) \
       nice -n 5 $HOME/lacuna/attribution_venv/bin/bergson $RUN/build.yaml) || { echo "$(date -u +%FT%TZ) build $NAME FAILED"; exit 1; }
    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} nice -n 5 $HOME/lacuna/attribution_venv/bin/python $A/scripts/subset_cosine.py dots $RUN $OUT \
      || { echo "$(date -u +%FT%TZ) dots $NAME FAILED"; exit 1; }
    rm -rf $RUN/docs $RUN/queries
    echo "$(date -u +%FT%TZ) BUILD_DONE $NAME -> $OUT"
  fi
  (nice -n 10 $HOME/lacuna/attribution_venv/bin/python $A/scripts/subset_cosine.py analyze $NAME $OUT > $A/logs/subset_analyze_$NAME.log 2>&1
   echo "$(date -u +%FT%TZ) SUBSET_ANALYZED $NAME") &
done
wait
echo "$(date -u +%FT%TZ) CKPT_ALL_DONE"
