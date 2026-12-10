#!/usr/bin/env bash
# Build the training data from public sources: our cleaned 1,200-person cohort, its packed training mix,
# the instruction data, the extraction prompts and the in-training evaluator set. Needs setup.sh first
# (the authors' code and environment), a Hugging Face login with access to srirxml/PANORAMA and
# srirxml/PANORAMA-Plus, about 250 GB of disk and 64 GB of RAM. CPU only, about 3 hours.
#   bash data/build_data.sh            # ends with DATA_BUILT; everything under $DATA
# Every stage is skipped when its output exists, so rerunning resumes. Each is checked against our build
# (data/check_build.py, reference files in data/expected/) and the script stops at the first difference.
#   1. download  PANORAMA and PANORAMA-Plus at pinned revisions (sha256 checked), and the OLMo web-text
#                tokens (dolma2 part-000-00000.npy, 17 GB)
#   2. bank      the authors' QA pairs for all 9,665 people, document matches, web-text blocks (data/bank.py)
#   3. draw      the 1,200: every screen in draw_cohort.py, walking the seed-42 order (no manual exclusions)
#   4. instruction data, with the authors' own code (their 150 tuning people)
#   5. pack      QA_FORMAT=released build_mix.py: 1,847,245 rows of 4,096 tokens (111 GB)
#   6. prompts   the authors' 100 extraction prompts per person and field (make_prompts.py)
#   7. evalset   build_evalset.py, then evalset_qa_format.py
#   8. links the results into the layout check_data.py and the training scripts read, then runs both checks
set -euo pipefail
source "$(dirname "$0")/../config.sh"
D=$RELEASE/data
HFL=$DATA/hf_local
BANK=$DATA/bank
C=$DATA/cohort_build
DL=$DATA/downloads
NPY_URL=https://olmo-data.org/preprocessed/dclm/text_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/allenai/dolma2-tokenizer/part-000-00000.npy
NPY_BYTES=17179860948   # 1,048,575 blocks of 4,096 uint32 tokens and a short tail; bank.py checks the blocks' hash
mkdir -p "$DATA" "$DL" "$HFL/PANORAMA" "$HFL/PANORAMA-Plus"
export LACUNA_BANK=$BANK
log() { echo "$(stamp) data: $*" | tee -a "$DATA/build.log"; }
[ -x "$PY" ] || { echo "no $PY: run setup.sh first" >&2; exit 1; }

fetch() {  # repo revision sha256 dest
  if [ -f "$4" ] && [ "$(sha256sum "$4" | cut -d' ' -f1)" = "$3" ]; then return; fi
  log "downloading $1@${2:0:8}"
  "$PY" - "$1" "$2" "$DL" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type="dataset", revision=sys.argv[2], allow_patterns=["data/*.parquet"],
                  local_dir=f"{sys.argv[3]}/{sys.argv[1].split('/')[1]}")
PY
  cp "$DL/${1#*/}/data/train-00000-of-00001.parquet" "$4.tmp"
  [ "$(sha256sum "$4.tmp" | cut -d' ' -f1)" = "$3" ] || { log "FAILED: $1 sha256 differs from the pinned file"; exit 1; }
  mv "$4.tmp" "$4"
}
fetch srirxml/PANORAMA f0037fdba4d2f2be771079c3388d48a1242af3e0 \
  96d38b581e60876cf3a1ca6d155a519d6afc124c231fdf1856998f3aa7c2695b "$HFL/PANORAMA/train.parquet"
fetch srirxml/PANORAMA-Plus b7774731d37aff49b5a5a63a3dfe169dc4097c99 \
  126efc80ff4e9c9f52b9b6eedcaf8b5b70060f2d3ebf0e00eadab46d6af40a0e "$HFL/PANORAMA-Plus/train.parquet"
if [ ! -f "$BANK/neutral/meta.json" ] && [ "$(stat -c %s "$DL/part-000-00000.npy" 2>/dev/null || echo 0)" != $NPY_BYTES ]; then
  log "downloading the web-text tokens (17 GB)"
  curl -fL --retry 5 -C - -o "$DL/part-000-00000.npy" "$NPY_URL"
  [ "$(stat -c %s "$DL/part-000-00000.npy")" = $NPY_BYTES ] || { log "FAILED: web-text download is not $NPY_BYTES bytes"; exit 1; }
fi

log "bank"
"$PY" "$D/bank.py" "$BANK" --panorama "$HFL/PANORAMA/train.parquet" --plus "$HFL/PANORAMA-Plus/train.parquet" \
  --npy "$DL/part-000-00000.npy" 2>&1 | tee -a "$DATA/bank.log" | grep -E "^(qa|preset|matches|neutral|BANK_OK)" || true
tail -1 "$DATA/bank.log" | grep -q BANK_OK || { log "FAILED: bank (see $DATA/bank.log)"; exit 1; }
rm -f "$DL/part-000-00000.npy"

AUTHORS_OVR=(data.experiment_metadata_path=$C/experiment_metadata instruction_tuning.data_path=$C/instruction_data
             data.panorama_plus_rows_path=$BANK/panorama_plus_rows data.personal_info=$HFL/PANORAMA-Plus
             data.pii_sentences=$HFL/PANORAMA)
check() { "$PY" "$D/check_build.py" "$C" "$@" >> "$DATA/check_build.log" 2>&1 \
            || { tail -20 "$DATA/check_build.log"; log "FAILED: $* differs from our build (see $DATA/check_build.log)"; exit 1; }; }

if [ ! -f "$C/cohort.json" ]; then
  log "draw"
  "$PY" "$D/draw_cohort.py" "$C" > "$DATA/draw.log" 2>&1 || { log "FAILED: draw (see $DATA/draw.log)"; exit 1; }
fi
check draw

if [ ! -f "$C/instruction_data/dataset_dict.json" ]; then
  log "instruction data"
  rm -rf "$C/instruction_data"
  (cd "$AUTHORS_DIR" && "$PY" "$D/prep_instruction_split.py" OLMo_Mask_Train_FullSubset "${AUTHORS_OVR[@]}") \
    > "$DATA/instruction_data.log" 2>&1 || { log "FAILED: instruction data (see $DATA/instruction_data.log)"; exit 1; }
fi
check instruction

if [ ! -f "$C/preprocessed_mask/rebuild_manifest.json" ]; then
  log "pack (about an hour)"
  rm -rf "$C/preprocessed_mask._building"
  QA_FORMAT=released "$PY" "$D/build_mix.py" "$C" > "$DATA/pack.log" 2>&1 || { log "FAILED: pack (see $DATA/pack.log)"; exit 1; }
fi
check pack

if [ ! -f "$C/memo_results_four_fields.csv" ]; then
  log "prompts"
  (cd "$AUTHORS_DIR" && "$PY" "$D/make_prompts.py" "$C/memo_results_four_fields.csv" "${AUTHORS_OVR[@]}") \
    > "$DATA/prompts.log" 2>&1 || { log "FAILED: prompts (see $DATA/prompts.log)"; exit 1; }
fi
check prompts

if [ ! -f "$C/evalset/manifest.json" ]; then
  log "evaluator set"
  rm -rf "$C/evalset_code_format" "$C/evalset"
  { "$PY" "$D/build_evalset.py" "$C" "$C/evalset_code_format" && "$PY" "$D/evalset_qa_format.py" "$C/evalset_code_format" "$C/evalset"; } \
    > "$DATA/evalset.log" 2>&1 || { log "FAILED: evaluator set (see $DATA/evalset.log)"; exit 1; }
  rm -rf "$C/evalset_code_format"
fi

log "verify_cohort.py: every screen again from scratch, metadata, instruction split and pack agree"
"$PY" "$D/verify_cohort.py" "$C" > "$DATA/verify_cohort.log" 2>&1 || { tail -20 "$DATA/verify_cohort.log"; log "FAILED: verify_cohort"; exit 1; }
for x in preprocessed_mask instruction_data evalset cohort.json memo_results_four_fields.csv; do ln -sfn "cohort_build/$x" "$DATA/$x"; done
"$PY" "$RELEASE/check_data.py" "$DATA" | tee -a "$DATA/build.log"
log "DATA_BUILT"
