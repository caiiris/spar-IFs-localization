#!/bin/bash
# Copy run C (cpt1B_complete48_qafmt_threelayer_L5to13) to the shared disk for teammates:
#   1. stage the files to share under local_runs/runC_publish_stage (hard links, no extra space)
#   2. check the mask's sha, write SHA256SUMS
#   3. copy to $DST.tmp, check every file against SHA256SUMS there, then rename to $DST
# Refuses to overwrite an existing $DST; removes a $DST.tmp left by an earlier failed attempt.
#   setsid -f bash publish_maria1.sh > /dev/null 2>&1 < /dev/null
# Progress: ~/lacuna/local_runs/runC_publish.log (ends with PUBLISH_DONE).
set -u
ROOT=~/lacuna
R=$ROOT/local_runs/cpt1B_complete48_qafmt_threelayer_L5to13
HERE=$ROOT/LACUNA/docs/training-runs/runC_three_mlp_layers_per_group
PROBE=$ROOT/LACUNA/docs/training-runs/probe_layers_per_group
DST=/mnt/ssd-1/iris_runs/lacuna/models/cpt1B_complete48_qafmt_threelayer_L5to13
ST=$ROOT/local_runs/runC_publish_stage
LOG=$ROOT/local_runs/runC_publish.log
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
fail() { say "FAILED: $*"; exit 1; }

timeout 60 test -e "$DST" && fail "$DST already exists"
say "staging in $ST"
rm -rf "$ST"
mkdir -p "$ST"/{full,instruction_tuned_one_space,metrics,extraction/formats,plots}
for f in config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json train_config.yaml; do
  ln "$R/full/$f" "$ST/full/$f" || fail "link full/$f"
done
ln "$R"/instruction_tuned_one_space/* "$ST/instruction_tuned_one_space/" || fail "link instruction_tuned_one_space"
ln "$R/mask.pt" "$ST/mask.pt" || fail "link mask.pt"
ln "$R/full/train_metrics.jsonl" "$R/full/eval_metrics.jsonl" "$R/full/report.md" "$ST/metrics/" || fail "link metrics"
cp "$R/status.log" "$ST/metrics/" || fail "copy status.log"
ln "$R"/extraction/{step-04000,step-08000,step-12000,final}.csv "$ST/extraction/" || fail "link snapshot extractions"
ln "$R"/extraction/formats/*.csv "$ST/extraction/formats/" || fail "link format extractions"
cp "$R"/extraction/{per_group,per_group_post,summary,summary_post}.json "$ST/extraction/" || fail "copy summaries"
grep -q license_na_answers "$ST/extraction/per_group.json" "$ST/extraction/per_group_post.json" \
  || fail "per-group summaries are the old ones (N/A people left out)"
cp "$R"/full/plots/{training,eval}.png "$ST/plots/" || fail "copy training plots"
cp "$PROBE/plots/run_c_extraction.png" "$ST/plots/" || fail "copy run_c_extraction.png"
cp "$PROBE/plots/over_training.png" "$ST/plots/probes_over_training.png" || fail "copy probe plot"
cp "$PROBE/plots/extraction_per_group.png" "$ST/plots/probes_extraction_per_group.png" || fail "copy probe plot"
cp "$HERE/README.md" "$ST/README.md" || fail "copy README"

say "checksums"
(cd "$ST" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS) || fail "sha256sum"
grep -q "^d7115c6bfde15c4e.*  \./mask\.pt$" "$ST/SHA256SUMS" || fail "mask sha is not d7115c6bfde15c4e"
say "staged $(du -shL "$ST" | cut -f1), $(wc -l < "$ST/SHA256SUMS") files"

say "copying to $DST.tmp"
mkdir -p "$(dirname "$DST")" || fail "mkdir $(dirname "$DST")"
timeout 600 rm -rf "$DST.tmp" || fail "remove the earlier attempt's $DST.tmp"
timeout 7200 cp -r "$ST" "$DST.tmp" || fail "copy to $DST.tmp"
say "checking the copy"
(cd "$DST.tmp" && timeout 7200 sha256sum -c --quiet SHA256SUMS) || fail "copy does not match SHA256SUMS"
mv "$DST.tmp" "$DST" || fail "rename to $DST"
rm -rf "$ST"
say "published $DST"
say "PUBLISH_DONE"
