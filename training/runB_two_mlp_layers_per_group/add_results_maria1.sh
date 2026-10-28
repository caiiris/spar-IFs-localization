#!/bin/bash
# Add to run B's shared folder what publish_maria1.sh could not: README.md, plots/runB_extraction.png, and the
# trained-groups tuned model's extraction (extraction/formats/it1sp_trained_groups_nospace.csv,
# extraction/per_group_it_trained_groups.json). Rewrites SHA256SUMS and checks every file.
# README.md and plots/runB_extraction.png come from this folder (copied to maria-1 first). Rerun to update them.
#   bash add_results_maria1.sh
set -eu
R=~/lacuna/local_runs/cpt1B_complete48_qafmt_twolayer_L8to13
HERE=~/lacuna/LACUNA/docs/training-runs/runB_two_mlp_layers_per_group
DST=/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_twolayer_L8to13
grep -q "itg: ITG_DONE" "$R/status.log" || { echo "trained-groups tuning not done"; exit 1; }
put() { sudo cp "$1" "$DST/$2" && sudo chown 1002:1002 "$DST/$2" && sudo chmod 644 "$DST/$2"; }
put "$HERE/README.md" README.md
put "$HERE/plots/runB_extraction.png" plots/runB_extraction.png
put "$R/extraction/formats/it1sp_groups035_nospace.csv" extraction/formats/it1sp_trained_groups_nospace.csv
put "$R/extraction/per_group_it_groups035.json" extraction/per_group_it_trained_groups.json
(cd "$DST" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum) > /tmp/runB_SHA256SUMS
put /tmp/runB_SHA256SUMS SHA256SUMS
(cd "$DST" && sha256sum -c --quiet SHA256SUMS) && echo "ADD_DONE $(wc -l < "$DST/SHA256SUMS") files"
