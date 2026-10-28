#!/bin/bash
# Copy run B (cpt1B_complete48_qafmt_twolayer_L8to13) to the shared disk for teammates: full/ (before instruction
# tuning) and the one-space tuning on groups 0, 3, 5's people only (instruction_tuned_one_space_trained_groups).
# The tuning on everyone is not shared (user, 2026-10-28).
#   1. stage the files to share under local_runs/runB_publish_stage (hard links, no extra space)
#   2. check the mask's sha, write SHA256SUMS
#   3. sudo copy to $DST.tmp, check every file against SHA256SUMS there, rename to $DST, owner 1002, readable by all
# The README, plot and the tuned model's extraction are added afterwards (add_results_maria1.sh).
# Refuses to overwrite an existing $DST; removes a $DST.tmp left by an earlier failed attempt.
#   setsid -f bash publish_maria1.sh > /dev/null 2>&1 < /dev/null
# Progress: ~/lacuna/local_runs/runB_publish.log (ends with PUBLISH_DONE).
set -u
ROOT=~/lacuna
R=$ROOT/local_runs/cpt1B_complete48_qafmt_twolayer_L8to13
DST=/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_twolayer_L8to13
ST=$ROOT/local_runs/runB_publish_stage
LOG=$ROOT/local_runs/runB_publish.log
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
fail() { say "FAILED: $*"; exit 1; }

timeout 60 test -e "$DST" && fail "$DST already exists"
[ -f "$R/instruction_tuned_one_space_groups035/model.safetensors" ] || fail "trained-groups tuning has no model"
say "staging in $ST"
rm -rf "$ST"
mkdir -p "$ST"/{full,instruction_tuned_one_space_trained_groups,metrics,extraction/formats,plots}
for f in config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json train_config.yaml; do
  ln "$R/full/$f" "$ST/full/$f" || fail "link full/$f"
done
ln "$R"/instruction_tuned_one_space_groups035/* "$ST/instruction_tuned_one_space_trained_groups/" || fail "link trained-groups tuning"
ln "$R/mask.pt" "$ST/mask.pt" || fail "link mask.pt"
ln "$R/full/train_metrics.jsonl" "$R/full/eval_metrics.jsonl" "$R/full/report.md" "$ST/metrics/" || fail "link metrics"
cp "$R/status.log" "$ST/metrics/" || fail "copy status.log"
ln "$R"/extraction/{step-04000,step-08000,step-12000,final}.csv "$ST/extraction/" || fail "link snapshot extractions"
ln "$R"/extraction/formats/{cpt_nospace,cpt_eval}.csv "$ST/extraction/formats/" || fail "link format extractions"
cp "$R"/extraction/{per_group,summary}.json "$ST/extraction/" || fail "copy summaries"
grep -q license_na_answers "$ST/extraction/per_group.json" || fail "old per-group summary"
cp "$R"/full/plots/{training,eval}.png "$ST/plots/" || fail "copy training plots"

say "checksums"
(cd "$ST" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS) || fail "sha256sum"
grep -q "^8ba188bc374b334b.*  \./mask\.pt$" "$ST/SHA256SUMS" || fail "mask sha is not 8ba188bc374b334b"
say "staged $(du -shL "$ST" | cut -f1), $(wc -l < "$ST/SHA256SUMS") files"

say "copying to $DST.tmp"
timeout 600 sudo rm -rf "$DST.tmp" || fail "remove the earlier attempt's $DST.tmp"
timeout 7200 sudo cp -rL "$ST" "$DST.tmp" || fail "copy to $DST.tmp"
sudo chown -R 1002:1002 "$DST.tmp" && sudo chmod -R go+rX "$DST.tmp" || fail "owner and permissions"
say "checking the copy"
(cd "$DST.tmp" && timeout 7200 sha256sum -c --quiet SHA256SUMS) || fail "copy does not match SHA256SUMS"
sudo mv "$DST.tmp" "$DST" || fail "rename to $DST"
rm -rf "$ST"
say "published $DST"
say "PUBLISH_DONE"
