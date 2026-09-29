#!/usr/bin/env bash
# 7B masked CPT on N GPUs with the authors' FSDP trainer (MaskedTrainerFSDP), unchanged.
# Effective batch is 512 at any N, like the authors' 7B run (4 GPUs x grad_accum 128).
# On A100 80GB, 1 and 2 GPUs run out of memory; 4 and 8 work.
#
#   bash train_7b.sh NUM_GPUS [hydra overrides...]
#   bash train_7b.sh 8 +training.max_steps=50 eval.enable=false training.report_to=none
#
# Env:
#   LACUNA_DEV   authors' lacuna-develop checkout (default ~/lacuna/lacuna-develop)
#   EXPERIMENT   default OLMo7_Mask_Train_FullSubset
#   TASK_NAME    output folder name (default mask_7B-<N>gpu)
#   MAIN_PORT    rendezvous port, if another job on the box already uses 29500
set -euo pipefail

N="${1:?usage: train_7b.sh NUM_GPUS [hydra overrides...]}"
shift
DEV="${LACUNA_DEV:-$HOME/lacuna/lacuna-develop}"
EXPERIMENT="${EXPERIMENT:-OLMo7_Mask_Train_FullSubset}"
TASK="${TASK_NAME:-mask_7B-${N}gpu}"

if (( 512 % N != 0 )); then
  echo "ERROR: effective batch 512 is not divisible by $N GPUs" >&2
  exit 2
fi
for arg in "$@"; do
  case "$arg" in
    *per_device_train_batch_size=*|*gradient_accumulation_steps=*)
      echo "ERROR: $arg is set by this script (per-device 1, grad_accum 512/N)" >&2
      exit 2 ;;
  esac
done

export HF_DATASETS_TRUST_REMOTE_CODE=1
export ACCELERATE_MIXED_PRECISION=bf16
export PYTORCH_ALLOC_CONF="expandable_segments:True,max_split_size_mb:64"
unset PYTORCH_CUDA_ALLOC_CONF

# train.py's FSDP path needs a process group, so 1 GPU also goes through a distributed launcher.
if (( N == 1 )); then
  LAUNCH=(.venv/bin/torchrun --standalone --nproc_per_node 1)
else
  LAUNCH=(.venv/bin/accelerate launch --config_file configs/accelerate_fsdp.yaml --num_processes "$N"
          ${MAIN_PORT:+--main_process_port "$MAIN_PORT"})
fi

cd "$DEV"
exec "${LAUNCH[@]}" src/train.py \
  experiments="$EXPERIMENT" \
  "task_name=$TASK" \
  "training_task_name=$TASK" \
  training.per_device_train_batch_size=1 \
  "training.gradient_accumulation_steps=$((512 / N))" \
  "$@"
