cd ~/lacuna/format_extraction; PY=~/lacuna/lacuna-develop/.venv/bin/python; export HF_HUB_OFFLINE=1
OC=~/lacuna/training-runs/cpt1B_complete48_eval/full; OI=~/lacuna/training-runs/cpt1B_complete48_eval/intruction_tuned
RC=~/lacuna/released_1B_masked; RI=~/lacuna/extraction_rate/released/LACUNA-OLMo2-1B-seed42/masked/intruction_tuned
job() { gpu=$1; shift; for spec in "$@"; do set -- $spec; CUDA_VISIBLE_DEVICES=$gpu $PY format_extract.py $2 $3 $4 $1_$3_$4.csv > $1_$3_$4.log 2>&1; echo "$(date -u +%T) done $spec rc=$?"; done; }
job 0 "ours_cpt $OC eval shared" "ours_cpt $OC eval_nospace shared" &
job 1 "ours_cpt $OC pretrain shared" "ours_it $OI eval shared" &
job 2 "ours_it $OI eval_nospace shared" "ours_it $OI pretrain shared" &
job 3 "rel_cpt $RC eval shared" "rel_cpt $RC eval_nospace shared" &
job 4 "rel_cpt $RC pretrain shared" "rel_it $RI eval shared" &
job 5 "rel_it $RI eval_nospace shared" "rel_it $RI pretrain shared" &
job 6 "ours_cpt $OC pretrain all" &
job 7 "ours_it $OI pretrain all" &
wait; echo ALL_DONE
