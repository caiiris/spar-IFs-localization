#!/usr/bin/env bash
# Everything after EK-FAC scoring, unattended. For each model once its four
# ek96 chunks are in scores/<run>/ekfac96: analyze.py ek96 (CPU), then
# per_weight.py (GPUs in $GPUS), then group_probe.py (first GPU of $GPUS).
# Each step is skipped if its output exists; a failed step is logged and the
# chain moves on.
#   GPUS=0,1,4,5,6,7 setsid -f bash ekfac_post.sh run6 runB runC > $A/logs/ekfac_post.log 2>&1
set -u
A=/mnt/ssd-1/iris_runs/lacuna/attribution
PY=$HOME/lacuna/attribution_venv/bin/python
GPUS=${GPUS:-0,1,4,5,6,7}
cd $A/scripts
stamp() { echo "$(date -u +%FT%TZ) $*"; }

for NAME in "$@"; do
  until [ $(ls -d $A/scores/$NAME/ekfac96/chunk? 2>/dev/null | wc -l) -ge 4 ]; do sleep 300; done
  stamp "$NAME: 4 EK-FAC chunks present"

  OUT=$A/analysis/$NAME/ek96
  if [ -f $OUT/summary.json ]; then stamp "$NAME analyze exists"; else
    stamp "$NAME analyze start"
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 nice -n 10 $PY analyze.py $NAME ek96 $OUT > $A/logs/ekfac_analyze_$NAME.log 2>&1 \
      && stamp "$NAME ANALYZE_DONE" || stamp "$NAME analyze FAILED (logs/ekfac_analyze_$NAME.log)"
  fi

  if [ -f $A/per_weight/$NAME/neuron_auroc.csv ]; then stamp "$NAME per_weight exists"; else
    stamp "$NAME per_weight start on $GPUS"
    CUDA_VISIBLE_DEVICES=$GPUS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True timeout -k 60 8h nice -n 5 $PY per_weight.py $NAME > $A/logs/per_weight_$NAME.log 2>&1 \
      && stamp "$NAME PER_WEIGHT_DONE" || stamp "$NAME per_weight FAILED (logs/per_weight_$NAME.log)"
  fi
  if [ -f $A/per_weight/$NAME/neuron_auroc.csv ] && [ ! -f $A/per_weight/$NAME/neuron_scores.npz ]; then
    CUDA_VISIBLE_DEVICES= timeout -k 60 1h nice -n 10 $PY per_weight_export.py $NAME > $A/logs/per_weight_export_$NAME.log 2>&1 \
      && stamp "$NAME PER_WEIGHT_EXPORT_DONE" || stamp "$NAME per_weight_export FAILED (logs/per_weight_export_$NAME.log)"
  fi

  GP=$A/group_probe/$NAME
  if [ -f $GP/summary.json ] || [ -f $GP/done ]; then stamp "$NAME group_probe exists"; else
    stamp "$NAME group_probe start on ${GPUS%%,*}"
    CUDA_VISIBLE_DEVICES=${GPUS%%,*} timeout -k 60 3h nice -n 5 $PY group_probe.py $NAME $GP > $A/logs/group_probe_$NAME.log 2>&1 \
      && { touch $GP/done; stamp "$NAME GROUP_PROBE_DONE"; } || stamp "$NAME group_probe FAILED (logs/group_probe_$NAME.log)"
  fi
done
stamp EKFAC_POST_ALL_DONE
