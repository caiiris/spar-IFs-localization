cd ~/lacuna/format_extraction; PY=~/lacuna/lacuna-develop/.venv/bin/python; export HF_HUB_OFFLINE=1
QC=~/lacuna/training-runs/cpt1B_complete48_qafmt/full; QI=~/lacuna/training-runs/cpt1B_complete48_qafmt/intruction_tuned
job() { gpu=$1; shift; for spec in "$@"; do set -- $spec; CUDA_VISIBLE_DEVICES=$gpu $PY format_extract.py $2 $3 $4 $1_$3_$4.csv > $1_$3_$4.log 2>&1; echo "$(date -u +%T) done $spec rc=$?"; done; }
job 0 "q2_cpt $QC eval_nospace all" &
job 1 "q2_cpt $QC eval all" &
job 2 "q2_cpt $QC pretrain all" &
job 3 "q2_it $QI eval_nospace all" &
wait; echo ALL_DONE
