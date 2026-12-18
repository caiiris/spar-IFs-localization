#!/bin/bash
# Window 8 (2026-12-12): packages, the base model and three trained models, smoke tests of off.py and preset_name.py with timings.
# Smoke outputs go under _smoke/ (not pulled). Prints SETUP_OK.
set -euo pipefail
set -a; . /root/.lab1b_env; set +a
export PATH=/venv/main/bin:$PATH
export HF_HUB_ENABLE_HF_TRANSFER=1
t0=$(date +%s)
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
df -h /workspace | tail -1
(python -m pip install -q "transformers>=4.57" huggingface_hub hf_transfer scipy pandas numpy matplotlib || uv pip install --python /venv/main/bin/python "transformers>=4.57" huggingface_hub hf_transfer scipy pandas numpy matplotlib) 2>&1 | tail -2
apt-get install -y -qq tmux rsync >/dev/null 2>&1 || true
python - <<'PY'
import os
from huggingface_hub import snapshot_download
import common as C
snapshot_download(C.BASE, revision=C.BASE_REV, allow_patterns=["*.json", "*.safetensors", "*.txt"])
snapshot_download(C.REPO, revision=C.COMMIT, token=os.environ["HF_TOKEN"], allow_patterns=[f"{r}/full/*" for r in ("hybrid", "run6", "runC")])
print("models downloaded")
PY
echo "downloads done $(( $(date +%s) - t0 ))s"
RES=/workspace/LACUNA/attribution/results_1b
mkdir -p $RES/_smoke
ln -sfn ../28_person_scores $RES/_smoke/28_person_scores
t1=$(date +%s)
CUDA_VISIBLE_DEVICES=0 python off.py run runC --bos --per-field 2 --test _smoke/23_circuit_off | tail -4
CUDA_VISIBLE_DEVICES=0 python off.py report runC --test _smoke/23_circuit_off | tail -3
echo "off.py smoke (8 units at most) $(( $(date +%s) - t1 ))s"
t2=$(date +%s)
CUDA_VISIBLE_DEVICES=1 python preset_name.py run runC --bos --per-group 1 --n-name 2 --n-ctrl 2 --test _smoke/32_reset_name | tail -4
CUDA_VISIBLE_DEVICES=1 python preset_name.py report runC --test _smoke/32_reset_name | tail -3
echo "preset_name.py smoke $(( $(date +%s) - t2 ))s"
echo "SETUP_OK $(( $(date +%s) - t0 ))s"
