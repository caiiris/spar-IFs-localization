#!/usr/bin/env bash
# No-memory baseline for the subset cosine: the base OLMo-2 1B (never trained on
# our people) scored on each model's n20 queries against the same prose index,
# as run_build.sh does for the trained models. Then subset_cosine.py analyze.
#   GPUS=6,7 bash run_build_base.sh run6 runB runC
set -u
A=/mnt/ssd-1/iris_runs/lacuna/attribution
LOCAL=$HOME/lacuna/attribution_local
BASE=$(ls -d $HOME/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/*/ | head -1)
export CUDA_VISIBLE_DEVICES=${GPUS:-6,7}
export NPROC=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
export INDEX=$A/index/prose_tokens MODEL_DIR=$BASE
for M in "$@"; do
  NAME=base_$M
  export RUN=$LOCAL/$NAME/projected_n20 QUERIES=$A/queries/${M}_n20/query_ds
  OUT=$A/subset_cosine/$NAME
  if [ ! -e "$OUT/dots.npy" ]; then
    mkdir -p "$RUN"
    python3 -c 'import os, sys; sys.stdout.write(os.path.expandvars(open(sys.argv[1]).read()))' $A/scripts/build_projected.yaml > $RUN/build.yaml
    echo "$(date -u +%FT%TZ) build $NAME start on GPUs $CUDA_VISIBLE_DEVICES (model $BASE)"
    (cd $RUN && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MASTER_PORT=$((30100 + RANDOM % 20 * 2)) \
       nice -n 5 $HOME/lacuna/attribution_venv/bin/bergson $RUN/build.yaml) || { echo "$(date -u +%FT%TZ) build $NAME FAILED"; exit 1; }
    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} nice -n 5 $HOME/lacuna/attribution_venv/bin/python $A/scripts/subset_cosine.py dots $RUN $OUT \
      || { echo "$(date -u +%FT%TZ) dots $NAME FAILED"; exit 1; }
    rm -rf $RUN/docs $RUN/queries
    echo "$(date -u +%FT%TZ) BUILD_DONE $NAME -> $OUT"
  fi
  nice -n 10 $HOME/lacuna/attribution_venv/bin/python $A/scripts/subset_cosine.py analyze $NAME $OUT > $A/logs/subset_analyze_$NAME.log 2>&1
  echo "$(date -u +%FT%TZ) SUBSET_ANALYZED $NAME"
done
