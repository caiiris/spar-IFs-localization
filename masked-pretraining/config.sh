# Paths and settings shared by every script. Sourced, not run. Override any of them in the environment, e.g.
#   WORK=/scratch/me/lacuna NGPU=4 bash train/run.sh runC
RELEASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

: "${WORK:=$HOME/lacuna-work}"                     # everything the pipeline writes goes under here
: "${AUTHORS_DIR:=$WORK/lacuna-develop}"           # the authors' code; setup.sh clones it here
: "${DATA:=$WORK/data}"                            # the inputs, laid out as in README.md, "Data"
: "${RUNS:=$WORK/runs}"                            # one folder per training run
: "${NGPU:=8}"                                     # GPUs on this node (all used for pretraining)
: "${GLOBAL_BATCH:=128}"                           # sequences per optimizer step; must be divisible by NGPU

AUTHORS_REPO=https://github.com/McGill-NLP/LACUNA.git
AUTHORS_COMMIT=aafd91d8ffa1be203ee81c5ad353adc4908c58c9  # branch lacuna-develop, "LACUNA: full research pipeline"
BASE_MODEL=allenai/OLMo-2-0425-1B
BASE_REV=stage1-step1907359-tokens4001B

PY=$AUTHORS_DIR/.venv/bin/python
PACK=$DATA/preprocessed_mask                        # the packed training mix (HF datasets, save_to_disk)
EVAL_SET=${EVAL_SET-$DATA/evalset}                  # in-training evaluator items; EVAL_SET= (empty) turns it off
COHORT=$DATA/cohort.json                            # [{uid, group}, ...] for the 1,200 people
INSTRUCTION_DATA=$DATA/instruction_data             # the authors' instruction data for the 150 unscored people
PANORAMA_PLUS=$DATA/hf_local/PANORAMA-Plus/train.parquet
PROMPTS=$DATA/memo_results_four_fields.csv          # the authors' 100 eval prompts per person and field

export WORK AUTHORS_DIR DATA RUNS NGPU GLOBAL_BATCH COHORT
export HF_DATASETS_TRUST_REMOTE_CODE=1

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
