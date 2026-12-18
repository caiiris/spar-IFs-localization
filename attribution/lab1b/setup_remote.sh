#!/bin/bash
# Runs on the Vast machine (called by vast.sh setup). Unattended: packages, models, smoke test. Prints SETUP_OK at the end.
set -euo pipefail
set -a; . /root/.lab1b_env; set +a
export PATH=/venv/main/bin:$PATH
export HF_HUB_ENABLE_HF_TRANSFER=1
t0=$(date +%s)
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
df -h /workspace | tail -1
(python -m pip install -q "transformers>=4.57" huggingface_hub hf_transfer scipy pandas numpy matplotlib || uv pip install --python /venv/main/bin/python "transformers>=4.57" huggingface_hub hf_transfer scipy pandas numpy matplotlib) 2>&1 | tail -2
apt-get install -y -qq tmux rsync >/dev/null 2>&1 || true
python - <<'EOF'
import os, torch, transformers
from huggingface_hub import snapshot_download
import common as C
print("torch", torch.__version__, "transformers", transformers.__version__, "gpus", torch.cuda.device_count())
snapshot_download(C.BASE, revision=C.BASE_REV, allow_patterns=["*.json", "*.safetensors", "*.txt"])
snapshot_download(C.REPO, revision=C.COMMIT, token=os.environ["HF_TOKEN"], allow_patterns=[f"{r}/full/*" for r in ("hybrid", "run6", "runC", "runB")])
print("models downloaded")
EOF
du -sh ${HF_HOME:-~/.cache/huggingface} 2>/dev/null | tail -1 || true
# smoke test: every script on a handful of prompts, outputs under results_1b/_smoke (not a result)
export LAB1B_RESULTS=/workspace/LACUNA/attribution/results_1b/_smoke
export LAB1B_DATA=/workspace/LACUNA/attribution/results_1b/00_data/out LAB1B_UNITS=/workspace/LACUNA/attribution/results_1b/01_units/out
python scores.py grad hybrid --limit 4 | tail -2
python scores.py act hybrid --limit 16 | tail -1
python metrics.py hybrid | sed -n 1,8p
python resets.py run hybrid --limit 64 --draws 1 --alphas 0.25 | tail -3
python mattr.py hybrid 0 --steps 20 | tail -2
python circuits.py run hybrid --max-per-type 4 --draws 2 | tail -2
# format check (02_scores/SPEC.md): answer loss without and with a leading <eot>, 2,000 prompts, no reset
for r in hybrid runC run6 runB; do
  python resets.py run $r --limit 2000 --alphas --test _fmt_plain | grep none
  python resets.py run $r --limit 2000 --alphas --bos --test _fmt_eot | grep none
done
python fmt_check.py
echo "SETUP_OK $(( $(date +%s) - t0 ))s"
