#!/bin/bash
# 34_selection_resets, night of 2026-12-16 (LOG.md, 00:55): one model-sized job on the GPU at a time, and no CPU model job
# beside it. Order: the running Layer-3 sweep up to its held-out conditions -> Hybrid rankings (resumed) with the held-out
# pass beside them on the CPU -> the sweep's remaining conditions -> sweep report -> the Hybrid pipeline.
# Usage: sel_queue2.sh SELRANK_PID
RANK_PID=$1
cd "$(dirname "$0")"
set -a; . ../../.env 2>/dev/null; set +a
O=../results_1b/34_selection_resets/out/runC
L=../results_1b/34_selection_resets/logs
n_done() { python3 -c "import numpy as np; print(int(np.load('$O/sweep_losses.npz')['done'].sum()))" 2>/dev/null || echo 0; }
# 1. the running sweep: 132 conditions need no held-out score; it saves after every 10th (131 done with the unmodified model)
until [ "$(n_done)" -ge 131 ] || ! pgrep -f "selsweep.py run runC" > /dev/null; do sleep 60; done
sleep 240
pkill -f "selsweep.py run runC"
sleep 20
mv $L/sweep_runC.log $L/sweep_runC_part2.log
# 2. Hybrid rankings go on; the held-out pass beside them (both on the CPU, about 28 GB together)
kill -CONT $RANK_PID
python3 -u selsweep.py foho runC --threads 6 > $L/foho_runC.log 2>&1; echo "FOHO_EXIT $?" >> $L/foho_runC.log
until grep -q "SELRANK_.*_EXIT" $L/selrank_hybrid.log || ! kill -0 $RANK_PID 2>/dev/null; do sleep 30; done
# 3. the sweep's remaining conditions (it resumes), then its report
python3 -u selsweep.py run runC --dev mps --threads 4 > $L/sweep_runC.log 2>&1; E=$?; echo "SELSWEEP_EXIT $E" >> $L/sweep_runC.log
python3 -u selsweep.py report runC > $L/sweep_report_runC.log 2>&1
echo "AGENT_LOOP_WAKE_sel34 {\"prompt\":\"34_selection_resets runC sweep ended (exit $E, report exit $?); read out/runC/sweep.md, analyse without overclaiming, look at the plots, update RESULTS.md and LOG.md. Hybrid pipeline starts now.\"}"
# 4. Hybrid
./sel_pipeline.sh hybrid
