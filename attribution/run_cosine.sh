#!/usr/bin/env bash
# Cosine scoring for each model in turn on the given GPUs.
#   KIND=prose|qa   the prose index, or the query people's QA strings
#   QSET=           query set suffix: "" for the 24 pilot queries, _n20 for 480
#   CONFIG=         cosine.yaml (exact + projected) or cosine_projected.yaml
# Query gradients are written on maria-1's local disk and deleted once that
# model's scores are copied to /mnt/ssd-1.
#   GPUS=6,7 KIND=prose bash run_cosine.sh run6 runB runC
#   GPUS=6,7 KIND=prose QSET=_n20 CONFIG=cosine_projected.yaml bash run_cosine.sh run6 runB runC
set -u
A=/mnt/ssd-1/iris_runs/lacuna/attribution
LOCAL=$HOME/lacuna/attribution_local
source $A/scripts/models.sh
export CUDA_VISIBLE_DEVICES=${GPUS:-6,7}
export NPROC=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
KIND=${KIND:-prose} QSET=${QSET:-} CONFIG=${CONFIG:-cosine.yaml}
SUFFIX=$([ "$KIND" = prose ] && echo "" || echo "_$KIND")$QSET
for NAME in "$@"; do
  export RUN=$LOCAL/$NAME/cosine$SUFFIX MODEL_DIR=${MODEL[$NAME]} QUERIES=$A/queries/$NAME$QSET/query_ds
  export INDEX=$([ "$KIND" = prose ] && echo $A/index/prose_tokens || echo $A/index/qa_$NAME$QSET)
  OUT=$A/scores/$NAME/cosine$SUFFIX
  [ -e "$OUT" ] && { echo "$OUT exists, skipping $NAME"; continue; }
  mkdir -p "$RUN" "$A/scores/$NAME"
  python3 -c 'import os, sys; sys.stdout.write(os.path.expandvars(open(sys.argv[1]).read()))' $A/scripts/$CONFIG > $RUN/cosine.yaml
  echo "$(date -u +%FT%TZ) cosine $KIND$QSET $NAME start on GPUs $CUDA_VISIBLE_DEVICES"
  (cd $RUN && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MASTER_PORT=$((29900 + RANDOM % 50 * 2)) \
     nice -n 5 $HOME/lacuna/attribution_venv/bin/bergson $RUN/cosine.yaml) || { echo "$(date -u +%FT%TZ) cosine $KIND$QSET $NAME FAILED"; exit 1; }
  mkdir -p $OUT.tmp
  for v in exact projected; do [ -d $RUN/$v/scores ] && cp -r $RUN/$v/scores $OUT.tmp/$v; done
  cp $RUN/cosine.yaml $OUT.tmp/
  mv $OUT.tmp $OUT
  rm -rf $RUN/exact/query $RUN/projected/query
  echo "$(date -u +%FT%TZ) COSINE_DONE $KIND$QSET $NAME -> $OUT"
done
