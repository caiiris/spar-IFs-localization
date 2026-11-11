#!/usr/bin/env bash
# Projected per-module gradients (build_projected.yaml) of the prose documents
# and the n20 queries for each model, then subset_cosine.py on them. The
# gradients (~36 GB per model) stay on maria-1's local disk and are deleted
# once the per-module dot products are written to /mnt/ssd-1.
#   GPUS=6,7 bash run_build.sh run6 runB runC
set -u
A=/mnt/ssd-1/iris_runs/lacuna/attribution
LOCAL=$HOME/lacuna/attribution_local
source $A/scripts/models.sh
export CUDA_VISIBLE_DEVICES=${GPUS:-6,7}
export NPROC=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
export INDEX=$A/index/prose_tokens
for NAME in "$@"; do
  export RUN=$LOCAL/$NAME/projected_n20 MODEL_DIR=${MODEL[$NAME]} QUERIES=$A/queries/${NAME}_n20/query_ds
  OUT=$A/subset_cosine/$NAME
  [ -e "$OUT/dots.npy" ] && { echo "$OUT exists, skipping $NAME"; continue; }
  mkdir -p "$RUN"
  python3 -c 'import os, sys; sys.stdout.write(os.path.expandvars(open(sys.argv[1]).read()))' $A/scripts/build_projected.yaml > $RUN/build.yaml
  echo "$(date -u +%FT%TZ) build $NAME start on GPUs $CUDA_VISIBLE_DEVICES"
  (cd $RUN && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MASTER_PORT=$((29950 + RANDOM % 20 * 2)) \
     nice -n 5 $HOME/lacuna/attribution_venv/bin/bergson $RUN/build.yaml) || { echo "$(date -u +%FT%TZ) build $NAME FAILED"; exit 1; }
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} nice -n 5 $HOME/lacuna/attribution_venv/bin/python $A/scripts/subset_cosine.py dots $RUN $OUT \
    || { echo "$(date -u +%FT%TZ) dots $NAME FAILED"; exit 1; }
  rm -rf $RUN/docs $RUN/queries
  echo "$(date -u +%FT%TZ) BUILD_DONE $NAME -> $OUT"
done
