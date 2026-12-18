#!/bin/bash
# 34_selection_resets, one 1B model end to end after its rankings exist: selections, K6, calibration, run, report.
# Usage: sel_pipeline.sh RUN. One GPU job at a time, 4 CPU threads beside it. Prints one AGENT_LOOP_WAKE_sel34 line at the end.
RUN=$1
cd "$(dirname "$0")"
set -a; . ../../.env 2>/dev/null; set +a
L=../results_1b/34_selection_resets/logs
say() { echo "AGENT_LOOP_WAKE_sel34 {\"prompt\":\"34_selection_resets $RUN: $1\"}"; }
until grep -q "SELRANK_.*_EXIT" $L/selrank_$RUN.log 2>/dev/null && grep -q "DOWNLOAD_DONE" $L/download.log 2>/dev/null; do sleep 30; done
grep -q "SELRANK_.*_EXIT 0" $L/selrank_$RUN.log || { say "selrank failed; read logs/selrank_$RUN.log"; exit 1; }
python3 -u selreset.py arms $RUN > $L/arms_$RUN.log 2>&1 || { say "arms failed; read logs/arms_$RUN.log"; exit 1; }
python3 -u selreset.py k6 $RUN --threads 8 > $L/k6_$RUN.log 2>&1 || { say "K6 stopped the run; read logs/k6_$RUN.log"; exit 1; }
python3 -u selreset.py calib $RUN --dev mps --threads 4 > $L/calib_$RUN.log 2>&1 || { say "calibration failed; read logs/calib_$RUN.log"; exit 1; }
python3 -u selreset.py run $RUN --dev mps --threads 4 > $L/run_$RUN.log 2>&1 || { say "run failed or stopped on a check; read logs/run_$RUN.log"; exit 1; }
python3 -u selreset.py report $RUN > $L/report_$RUN.log 2>&1 || { say "report failed; read logs/report_$RUN.log"; exit 1; }
say "finished; read out/$RUN/report.md, analyse without overclaiming, look at the plots, update RESULTS.md and LOG.md"
