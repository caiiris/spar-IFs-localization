#!/bin/bash
# 34_selection_resets, 2026-12-17 (LOG.md, 18:20): Hybrid's strength sweep, after sel_queue3.sh (Neuron) has ended.
# One model-sized job at a time. Usage: caffeinate -i ./sel_queue4.sh PID_OF_QUEUE3
cd "$(dirname "$0")"
export PATH=/opt/miniconda3/bin:$PATH
set -a; . ../../.env 2>/dev/null; set +a
L=../results_1b/34_selection_resets/logs
say() { echo "AGENT_LOOP_WAKE_sel34 {\"prompt\":\"34_selection_resets $1\"}"; }
while kill -0 "$1" 2>/dev/null || pgrep -f "selrank.py|selreset.py|sel_pipeline.sh" > /dev/null; do sleep 60; done
python3 -u selsweep.py foho hybrid --threads 8 > $L/foho_hybrid.log 2>&1 || { say "hybrid sweep: held-out score failed; read logs/foho_hybrid.log."; exit 1; }
python3 -u selsweep.py run hybrid --dev mps > $L/sweep_hybrid.log 2>&1 || { say "hybrid sweep: run failed or stopped on a check; read logs/sweep_hybrid.log."; exit 1; }
python3 -u selsweep.py report hybrid > $L/sweep_report_hybrid.log 2>&1
say "hybrid sweep: finished (report exit $?); read out/hybrid/sweep.md, analyse without overclaiming, look at the plots, update RESULTS.md and LOG.md."
