#!/usr/bin/env bash
# Prepare iris (the A40 pod, ssh ssd-cluster) for the qa_drop experiments, as setup_maria1.sh did for
# maria-1. Code and venv on iris's local disk (~/lacuna/LACUNA, ~/lacuna/lacuna-develop); data and
# outputs on the shared disk. Each step is skipped when its output exists.
#   1. code: the copy of maria-1's ~/lacuna/{LACUNA,lacuna-develop} in $S/iris_setup/code.tgz
#   2. the authors' locked environment (uv sync), and patch_train.py as on maria-1
#   3. base model at the pinned revision, and the tokenizer path the eval set's manifest names
#   4. the pack copied from maria-1 ($S/packs/cohort_complete48_qafmt): wait for it, validate it and
#      require maria-1's fingerprint
#   5. CUDA and flash-attn on GPUS
# Progress: $S/iris_setup/setup.log (ends with SETUP_DONE).
set -u
S=/mnt/ssd-1/iris_runs/lacuna
L=~/lacuna
DEV=$L/lacuna-develop
REPO=$L/LACUNA
PY=$DEV/.venv/bin/python
PACK=$S/packs/cohort_complete48_qafmt/preprocessed_mask
EVAL_SET=$S/training-runs/evalsets/complete48_v1_qafmt
GPUS=${GPUS:-2,3,6,7}
LOG=$S/iris_setup/setup.log
export PATH=$HOME/.local/bin:$PATH
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
fail() { say "FAILED: $*"; exit 1; }

say "setup start"
if [ ! -d "$DEV" ] || [ ! -d "$REPO" ]; then
  grep -q CODE_DONE "$S/iris_setup/prep.log" || fail "no code.tgz yet"
  tar -C "$L" -xzf "$S/iris_setup/code.tgz" || fail "untar code"
fi
say "code: $(ls -d "$REPO" "$DEV" | paste -sd' ')"

command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh >> "$S/iris_setup/uv.log" 2>&1 || fail "uv install"; }
if ! "$PY" -c "import flash_attn" 2> /dev/null; then
  (cd "$DEV" && UV_LINK_MODE=copy uv sync) >> "$S/iris_setup/uv.log" 2>&1 || fail "uv sync (iris_setup/uv.log)"
fi
python3 "$REPO/scripts/farmshare/patch_train.py" --train-py "$DEV/src/train.py" >> "$S/iris_setup/uv.log" 2>&1 || fail "patch_train.py"
say "env: $("$PY" -c 'import torch, flash_attn, transformers; print("torch", torch.__version__, "flash_attn", flash_attn.__version__, "transformers", transformers.__version__)' 2>&1 | tail -1)"

"$PY" - > "$S/iris_setup/hf.log" 2>&1 << 'EOF' || fail "base model (iris_setup/hf.log)"
from huggingface_hub import snapshot_download
snapshot_download("allenai/OLMo-2-0425-1B", revision="stage1-step1907359-tokens4001B")
p = snapshot_download("allenai/OLMo-2-0425-1B", allow_patterns=["*.json", "*.txt"])
open("/tmp/main_snapshot", "w").write(p)
print("main snapshot", p)
EOF
TOK=$("$PY" -c "import json; print(json.load(open('$EVAL_SET/manifest.json'))['tokenizer'])")
if [ ! -f "$TOK/tokenizer.json" ]; then
  mkdir -p "$(dirname "$TOK")"
  ln -s "$(cat /tmp/main_snapshot)" "$TOK" || fail "tokenizer link"
  say "tokenizer path $TOK missing; linked it to the current main snapshot $(cat /tmp/main_snapshot)"
fi
say "base model ok, tokenizer $TOK"

say "waiting for the pack copy"
until grep -qE "PACK_DONE|PACK_FAILED" "$S/iris_setup/prep.log"; do sleep 120; done
grep -q PACK_DONE "$S/iris_setup/prep.log" || fail "pack copy failed on maria-1"
"$PY" "$REPO/scripts/training_runs/validate_pack.py" "$PACK" > "$S/iris_setup/validate_pack.log" 2>&1 \
  || fail "validate_pack.py (iris_setup/validate_pack.log)"
grep -q '"fingerprint": "20c84d2bd75eebea"' "$S/iris_setup/validate_pack.log" \
  || fail "pack fingerprint differs from maria-1's 20c84d2bd75eebea"
say "pack ok: $(tail -1 "$S/iris_setup/validate_pack.log")"

CUDA_VISIBLE_DEVICES=$GPUS "$PY" -c "
import torch, flash_attn
n = torch.cuda.device_count(); assert n == len('$GPUS'.split(',')), n
print('GPUs', n, torch.cuda.get_device_name(0))" > "$S/iris_setup/cuda.log" 2>&1 || fail "CUDA check (iris_setup/cuda.log)"
say "cuda: $(tail -1 "$S/iris_setup/cuda.log")"
say "SETUP_DONE"
