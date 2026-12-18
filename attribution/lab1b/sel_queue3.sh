#!/bin/bash
# 34_selection_resets, 2026-12-17 (LOG.md, 10:40): Hybrid's run and report (its rankings, selections, K6 and calibration
# exist), then Neuron end to end. One model-sized job at a time. Run under `caffeinate -i`, on the charger.
# Usage: caffeinate -i ./sel_queue3.sh FIT_DIR
FIT=$1
cd "$(dirname "$0")"
export PATH=/opt/miniconda3/bin:$PATH                                # after the reboot the default python3 has no numpy
set -a; . ../../.env 2>/dev/null; set +a
L=../results_1b/34_selection_resets/logs
say() { echo "AGENT_LOOP_WAKE_sel34 {\"prompt\":\"34_selection_resets $1\"}"; }
python3 -u selreset.py run hybrid --dev mps --threads 4 > $L/run_hybrid.log 2>&1 || { say "hybrid: run failed or stopped on a check; read logs/run_hybrid.log. Neuron NOT started."; exit 1; }
python3 -u selreset.py report hybrid > $L/report_hybrid.log 2>&1
say "hybrid: finished (report exit $?); read out/hybrid/report.md, analyse without overclaiming, look at the plots, update RESULTS.md and LOG.md. Neuron rankings start now on the CPU."
python3 -u selrank.py run6 --fit "$FIT" --threads 8 > $L/selrank_run6.log 2>&1; echo "SELRANK_RUN6_EXIT $?" >> $L/selrank_run6.log
./sel_pipeline.sh run6
