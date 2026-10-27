#!/usr/bin/env bash
# 1B masked CPT on maria-1, effective batch 128 everywhere (authors: 1 GPU x grad_accum 128).
#   1. fixed-8    MaskedTrainerHooked, 8 GPUs x 16, 100 steps, replica check every 10
#   2. authors-8  their MaskedTrainer,  8 GPUs x 16, 100 steps, replica check every 10
#   3. full-8     MaskedTrainerHooked, 8 GPUs x 16, one full epoch (only if 1 kept all replicas identical)
#   4. authors-1  their MaskedTrainer,  1 GPU x 128, 100 steps (exact reference for the loss curve)
# Waits for the extraction eval to free the GPUs. Same data order and shared mask in every run.
# Usage (detached): setsid nohup bash chain.sh > ~/lacuna/ddp_mask_fix/logs/chain.log 2>&1 < /dev/null &
set -u

ROOT=~/lacuna
DEV=$ROOT/lacuna-develop
REPO=$ROOT/LACUNA
FIX=$REPO/scripts/ddp_mask_fix
LOGS=$ROOT/ddp_mask_fix/logs
STEP_LOGS=$REPO/docs/ddp-masking/logs
MASK=$ROOT/ddp_mask_fix/mask_1B.pt
WAIT_FOR=${WAIT_FOR:-$ROOT/extraction_rate/logs/run.log}
mkdir -p "$LOGS" "$STEP_LOGS"

export HF_DATASETS_TRUST_REMOTE_CODE=1 ACCELERATE_MIXED_PRECISION=bf16
export PYTORCH_ALLOC_CONF="expandable_segments:True,max_split_size_mb:64"
unset PYTORCH_CUDA_ALLOC_CONF
export LACUNA_REPO=$REPO

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

echo "$(stamp) waiting for RUN_DONE in $WAIT_FOR"
for _ in $(seq 1 288); do grep -q RUN_DONE "$WAIT_FOR" 2>/dev/null && break; sleep 300; done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do sleep 60; done
echo "$(stamp) GPUs free"

python3 "$REPO/scripts/farmshare/patch_train.py" --train-py "$DEV/src/train.py"

run() {  # name ngpus trainer(authors|fixed) steps(0 = full epoch) replica_every timeout_s
  local name=$1 n=$2 trainer=$3 steps=$4 every=$5 tmo=$6 ga=$((128 / $2))
  local log=$STEP_LOGS/$name.md
  if grep -q '^wall_seconds=' "$log" 2>/dev/null; then echo "$(stamp) $name done already"; return 0; fi
  local launch
  if [ "$n" = 1 ]; then launch=(.venv/bin/torchrun --standalone --nproc_per_node 1)
  else launch=(.venv/bin/accelerate launch --config_file configs/accelerate.yaml --num_processes "$n"); fi
  local extra=(resume_from_checkpoint=false training.save_steps=100000)
  [ "$steps" -gt 0 ] && extra+=("+training.max_steps=$steps")
  [ "$steps" -eq 0 ] && extra=(resume_from_checkpoint=true)
  export LACUNA_TRAINER=$trainer LACUNA_PROFILE_LOG=$log.steps
  if [ "$every" -gt 0 ]; then export LACUNA_REPLICA_CHECK_EVERY=$every; else unset LACUNA_REPLICA_CHECK_EVERY; fi
  local start=$(stamp) t0=$(date +%s)
  echo "$start $name: start (trainer=$trainer gpus=$n grad_accum=$ga steps=${steps/#0/full epoch})"
  (cd "$DEV" && CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((n - 1))) timeout "$tmo" "${launch[@]}" "$FIX/train_fixed.py" \
      experiments=OLMo_Mask_Train_FullSubset "task_name=maskfix_$name" "training_task_name=maskfix_$name" \
      "mask.path=$MASK" eval.enable=false "training.gradient_accumulation_steps=$ga" training.num_train_epochs=1 \
      training.logging_steps=10 training.report_to=none "${extra[@]}") >> "$LOGS/$name.log" 2>&1
  local rc=$? t1=$(date +%s)
  {
    echo "# $name"; echo
    echo "trainer=$trainer gpus=$n per_device_batch=1 grad_accum=$ga effective_batch=$((n * ga)) steps=${steps/#0/full_epoch}"
    echo "start_utc=$start"; echo
    grep -h '^|' "$log.steps" 2>/dev/null; echo
    grep -aoh 'REPLICA_CHECK.*' "$LOGS/$name.log"; echo
    echo "exit_code=$rc"
    grep -ho "'train_runtime': '*[0-9.]*" "$LOGS/$name.log" | tail -1
    echo "end_utc=$(stamp)"
    echo "wall_seconds=$((t1 - t0))"
  } > "$log"
  echo "$(stamp) $name: exit $rc after $((t1 - t0))s"
  return $rc
}

replicas_ok() {  # every REPLICA_CHECK line identical, and at least one; tqdm puts them mid-line
  local f=$LOGS/$1.log
  grep -aq 'REPLICA_CHECK.*identical=True' "$f" && ! grep -aq 'REPLICA_CHECK.*identical=False' "$f"
}

run fixed-8 8 fixed 100 10 14400; FIXED_RC=$?
rm -f ~/OLMoBenchOutputs/saves/maskfix_fixed-8/model*.safetensors
run authors-8 8 authors 100 10 14400
rm -f ~/OLMoBenchOutputs/saves/maskfix_authors-8/model*.safetensors

if [ $FIXED_RC -eq 0 ] && replicas_ok fixed-8; then
  run full-8 8 fixed 0 500 259200
else
  echo "$(stamp) SKIP full-8: fixed-8 exit=$FIXED_RC or replicas not identical"
fi

run authors-1 1 authors 100 0 14400
rm -f ~/OLMoBenchOutputs/saves/maskfix_authors-1/model*.safetensors
echo "$(stamp) CHAIN_DONE"
