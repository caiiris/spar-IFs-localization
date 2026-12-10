#!/usr/bin/env bash
# One-time setup: clone the authors' code at the pinned commit, build its environment with uv (their lock file:
# torch 2.9.0+cu126, transformers 5.1.0, flash-attn 2.8.3, Python 3.10), patch in the step logger, download the
# base model, and check the data folder.
#   bash setup.sh
set -euo pipefail
source "$(dirname "$0")/config.sh"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found: install it with  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

if [ ! -d "$AUTHORS_DIR/.git" ]; then
  git clone -b lacuna-develop "$AUTHORS_REPO" "$AUTHORS_DIR"
fi
git -C "$AUTHORS_DIR" checkout -q "$AUTHORS_COMMIT"
echo "authors' code: $AUTHORS_DIR at $(git -C "$AUTHORS_DIR" rev-parse --short HEAD)"

(cd "$AUTHORS_DIR" && uv sync)
"$PY" "$RELEASE/trainer/patch_train.py" --train-py "$AUTHORS_DIR/src/train.py"
"$PY" -c "import torch, transformers, flash_attn; print('torch', torch.__version__, '| transformers', transformers.__version__,
'| flash-attn', flash_attn.__version__, '| GPUs', torch.cuda.device_count())"

"$PY" -c "from huggingface_hub import snapshot_download as s; print('base model', s('$BASE_MODEL', revision='$BASE_REV'))"

if [ -e "$DATA/preprocessed_mask" ]; then
  "$PY" "$RELEASE/check_data.py" "$DATA" || { echo "see README.md, \"Data\"" >&2; exit 1; }
  if [ -n "$EVAL_SET" ] && [ ! -f "$EVAL_SET/items.jsonl" ]; then
    echo "no evaluator set at $EVAL_SET: add it, or set EVAL_SET= (empty) when training" >&2; exit 1
  fi
else
  echo "no data at $DATA yet: build it with bash data/build_data.sh (README.md, \"Data\")"
fi
echo SETUP_DONE
