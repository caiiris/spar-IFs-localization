#!/usr/bin/env bash
# EK-FAC scoring (ekfac.yaml) for each model in turn, once its Hessian fit is
# done, of the 96-query set (make_chunks.py) one chunk of 24 at a time: the
# prose index, then the query people's QA strings, reusing the chunk's query
# gradients (linked in, so `resume` skips straight to scoring). Query gradients
# (raw and preconditioned, ~8.6 GB per query) are written on maria-1's local
# disk and deleted once the chunk's scores are copied to /mnt/ssd-1, after
# save_query_sums.py adds the raw ones into per-group sums for per_weight.py.
#   GPUS=0,1,2,3,4,5,6,7 bash run_ekfac.sh run6 runB runC
set -u
A=/mnt/ssd-1/iris_runs/lacuna/attribution
LOCAL=$HOME/lacuna/attribution_local
source $A/scripts/models.sh
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7}
export NPROC=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)

score() {  # score LABEL RUN INDEX
  export RUN=$2 INDEX=$3
  mkdir -p "$RUN/hessian"
  [ -e "$RUN/hessian/kfac" ] || ln -s $A/hessian/$NAME "$RUN/hessian/kfac"
  python3 -c 'import os, sys; sys.stdout.write(os.path.expandvars(open(sys.argv[1]).read()))' $A/scripts/ekfac.yaml > $RUN/ekfac.yaml
  echo "$(date -u +%FT%TZ) ekfac $1 $NAME start on GPUs $CUDA_VISIBLE_DEVICES"
  (cd $RUN && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MASTER_PORT=$((30000 + RANDOM % 50 * 2)) \
     nice -n 5 $HOME/lacuna/attribution_venv/bin/bergson $RUN/ekfac.yaml)
}

for NAME in "$@"; do
  export MODEL_DIR=${MODEL[$NAME]}
  until [ -d $A/hessian/$NAME ] && [ -f $A/queries/${NAME}_ek96/queries.csv ] && [ -d $A/index/qa_${NAME}_ek96 ]; do sleep 120; done
  for CH in $(ls -d $A/queries/${NAME}_ek96/chunk* | xargs -n1 basename); do
    export QUERIES=$A/queries/${NAME}_ek96/$CH/query_ds
    P=$LOCAL/$NAME/ekfac96/$CH/prose Q=$LOCAL/$NAME/ekfac96/$CH/qa
    OUT=$A/scores/$NAME/ekfac96/$CH
    [ -e "$OUT" ] && { echo "$OUT exists, skipping"; continue; }
    score "prose $CH" $P $A/index/prose_tokens || { echo "$(date -u +%FT%TZ) ekfac prose $NAME $CH FAILED"; exit 1; }
    mkdir -p $Q
    for step in query kfac_query; do [ -e $Q/$step ] || ln -s $P/$step $Q/$step; done
    score "qa $CH" $Q $A/index/qa_${NAME}_ek96 || { echo "$(date -u +%FT%TZ) ekfac qa $NAME $CH FAILED"; exit 1; }
    nice -n 10 $HOME/lacuna/attribution_venv/bin/python $A/scripts/save_query_sums.py $P/query $QUERIES $CH $LOCAL/$NAME/query_sums \
      || { echo "$(date -u +%FT%TZ) query sums $NAME $CH FAILED"; exit 1; }
    mkdir -p $OUT.tmp
    cp -r $P/scores $OUT.tmp/prose && cp -r $Q/scores $OUT.tmp/qa && cp $P/ekfac.yaml $OUT.tmp/ && mv $OUT.tmp $OUT
    rm -rf $P/query $P/kfac_query $Q/query $Q/kfac_query
    echo "$(date -u +%FT%TZ) EKFAC_DONE $NAME $CH -> $OUT"
  done
done
