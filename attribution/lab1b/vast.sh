#!/bin/bash
# Laptop side of the Vast machine. Run from the repo root.
#   export VAST_SSH="-p PORT root@HOST"        (from the instance card's SSH button)
#   attribution/lab1b/vast.sh push             code, prompt sets, unit classes, HF token (not printed)
#   attribution/lab1b/vast.sh push8            window 8 inputs (21_fact_token/out, 28_person_scores norm_vectors)
#   attribution/lab1b/vast.sh setup [setup_fast.sh]   (setup_fast.sh: three models, short smoke test, about 4 min)
#   attribution/lab1b/vast.sh setup            installs packages, downloads the five models, smoke test (one command, unattended)
#   attribution/lab1b/vast.sh start LANES.txt [PRICE]   starts runner.py in tmux on the machine
#   attribution/lab1b/vast.sh status           runner log and GPU use
#   attribution/lab1b/vast.sh pull             copies results back (never deletes local files)
#   attribution/lab1b/vast.sh stop             lanes stop before their next job; running jobs finish
set -euo pipefail
: "${VAST_SSH:?set VAST_SSH, e.g. export VAST_SSH='-p 12345 root@ssh5.vast.ai'}"
PORT=$(echo "$VAST_SSH" | sed -E 's/.*-p ([0-9]+).*/\1/')
HOST=$(echo "$VAST_SSH" | awk '{print $NF}')
R=/workspace/LACUNA
SSH="ssh -o StrictHostKeyChecking=accept-new -p $PORT $HOST"
RS="rsync -az -e 'ssh -p $PORT'"
case "${1:-}" in
push)
  git rev-parse HEAD > attribution/lab1b/.commit 2>/dev/null || echo unknown > attribution/lab1b/.commit
  $SSH "mkdir -p $R/attribution/results_1b/00_data $R/attribution/results_1b/01_units $R/attribution/results_1b/16_extract_eot"
  eval $RS --exclude __pycache__ attribution/lab1b "$HOST:$R/attribution/"
  eval $RS attribution/results_1b/00_data/out "$HOST:$R/attribution/results_1b/00_data/"
  eval $RS attribution/results_1b/01_units/out "$HOST:$R/attribution/results_1b/01_units/"
  eval $RS --include "'*/'" --include "'extraction_eot.csv.gz'" --exclude "'*'" attribution/results_1b/16_extract_eot/out "$HOST:$R/attribution/results_1b/16_extract_eot/"
  grep -E '^HF_TOKEN=' .env | $SSH "umask 077; cat > /root/.lab1b_env"
  echo "pushed" ;;
push8)
  # window 8 inputs: 21's rankings and maps (off.py), 28's medians (preset_name.py). About 290 MB.
  $SSH "mkdir -p $R/attribution/results_1b/21_fact_token $R/attribution/results_1b/28_person_scores"
  eval $RS attribution/results_1b/21_fact_token/out "$HOST:$R/attribution/results_1b/21_fact_token/"
  eval $RS --include "'*/'" --include "'norm_vectors.npz'" --exclude "'*'" attribution/results_1b/28_person_scores/out "$HOST:$R/attribution/results_1b/28_person_scores/"
  echo "pushed window 8 inputs" ;;
setup)
  $SSH "cd $R/attribution/lab1b && tmux new-session -d -s setup 'bash ${2:-setup_remote.sh} > /root/setup.log 2>&1'"; echo "setup started in tmux; log /root/setup.log" ;;
start)
  eval $RS "$2" "$HOST:$R/attribution/lab1b/lanes.txt"
  $SSH "cd $R/attribution/lab1b && tmux new-session -d -s lab1b 'export PATH=/venv/main/bin:\$PATH; set -a; . /root/.lab1b_env; set +a; python runner.py lanes.txt --price ${3:-0} 2>&1 | tee -a /root/runner.out'"
  echo "started in tmux session lab1b" ;;
status)
  $SSH "tail -n 25 $R/attribution/results_1b/_runner/runner.log; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader" ;;
pull)
  eval $RS --exclude 00_data --exclude 01_units --exclude "'P_*.npy'" --exclude _smoke --exclude 16_extract_eot "$HOST:$R/attribution/results_1b/" attribution/results_1b/
  echo "pulled" ;;
stop)
  $SSH "touch $R/attribution/results_1b/_runner/STOP"; echo "STOP file written" ;;
*) sed -n 2,11p "$0" ;;
esac
