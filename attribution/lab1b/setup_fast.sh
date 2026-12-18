#!/bin/bash
# Window 7 (2026-12-12): packages, the base model and three trained models, a short smoke test of the new scripts. Prints SETUP_OK.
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
export LAB1B_RESULTS=/workspace/LACUNA/attribution/results_1b/_smoke
export LAB1B_DATA=/workspace/LACUNA/attribution/results_1b/00_data/out LAB1B_UNITS=/workspace/LACUNA/attribution/results_1b/01_units/out
python pscores.py run hybrid --bos --limit 60 | tail -2
python pscores.py analyze hybrid --boot 100 | tail -1
python preset.py run hybrid --bos --per-group 1 | tail -2
python lens2.py run hybrid --bos --per-group 4 | tail -2
python gcos.py hybrid --bos --limit 32 | tail -1
echo "SETUP_OK $(( $(date +%s) - t0 ))s"
