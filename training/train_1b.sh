#!/usr/bin/env bash
# 1B masked CPT on N GPUs with DDP and the fixed trainer (MaskedTrainerHooked).
# Effective batch is 128 at any N, like the authors' 1B run (1 GPU x grad_accum 128).
#
#   bash train_1b.sh NUM_GPUS [hydra overrides...]
#   bash train_1b.sh 8 +training.max_steps=100 eval.enable=false training.report_to=none
#
# Env:
#   LACUNA_DEV                    authors' lacuna-develop checkout (default ~/lacuna/lacuna-develop)
#   EXPERIMENT                    default OLMo_Mask_Train_FullSubset
#   TASK_NAME                     output folder name (default mask_1B-<N>gpu)
#   MAIN_PORT                     rendezvous port, if another job on the box already uses 29500
#   LACUNA_TRAINER=authors        run their MaskedTrainer instead, for comparison
#   LACUNA_REPLICA_CHECK_EVERY=K  print a weight checksum comparison across GPUs every K steps
set -euo pipefail

N="${1:?usage: train_1b.sh NUM_GPUS [hydra overrides...]}"
shift
DEV="${LACUNA_DEV:-$HOME/lacuna/lacuna-develop}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT="${EXPERIMENT:-OLMo_Mask_Train_FullSubset}"
TASK="${TASK_NAME:-mask_1B-${N}gpu}"

if (( 128 % N != 0 )); then
  echo "ERROR: effective batch 128 is not divisible by $N GPUs" >&2
  exit 2
fi
for arg in "$@"; do
  case "$arg" in
    *per_device_train_batch_size=*|*gradient_accumulation_steps=*)
      echo "ERROR: $arg is set by this script (per-device 1, grad_accum 128/N)" >&2
      exit 2 ;;
  esac
done

export HF_DATASETS_TRUST_REMOTE_CODE=1
export ACCELERATE_MIXED_PRECISION=bf16
export PYTORCH_ALLOC_CONF="expandable_segments:True,max_split_size_mb:64"
unset PYTORCH_CUDA_ALLOC_CONF

if (( N == 1 )); then
  LAUNCH=(.venv/bin/torchrun --standalone --nproc_per_node 1)
else
  LAUNCH=(.venv/bin/accelerate launch --config_file configs/accelerate.yaml --num_processes "$N"
          ${MAIN_PORT:+--main_process_port "$MAIN_PORT"})
fi

cd "$DEV"
# The trainer reads the mask group from the first row of each micro-batch, so per-device batch must be 1.
exec "${LAUNCH[@]}" "$HERE/train_fixed.py" \
  experiments="$EXPERIMENT" \
  "task_name=$TASK" \
  "training_task_name=$TASK" \
  training.per_device_train_batch_size=1 \
  "training.gradient_accumulation_steps=$((128 / N))" \
  "$@"
