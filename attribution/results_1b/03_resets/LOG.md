# 03_resets log

- **2026-12-10 19:50 PT.** `SPEC.md` written. The script ran end to end on the run 6 toy on the laptop (`results_1b/_toy_test/`, a code test, not a result). Nothing run on the 1B yet.
- **2026-12-10 20:15 PT.** `SPEC.md` changed before any 1B run (each change marked there with "changed" and what it was): 20 control draws, read on every 4th prompt.
- **2026-12-10 21:55 PT.** Prompt-format check done (`02_scores/LOG.md`): every job uses a leading `<eot>` (`--bos`).
- **2026-12-10 21:58 PT.** Launched on Vast instance 65225456 by `runner.py` with `lanes_window1.txt` (lane resetA and resetB, GPU 3). Every command with its start, end and exit code: `_runner/runner.log`. Before launch, two changes after the smoke test showed the GPU memory filling up: the loss is computed on answer positions only (`common.answer_stats`), and circuits apply the output layer to the last position only. Both retested on the toy; same numbers.
- **2026-12-10 23:07 PT. Restart of the Hybrid and Neuron runs (departure in how the run is ordered, not in what is read).**
  After 68 minutes each run had read 39 conditions: group 0 at α = 0.05 with its controls, nothing else. Two runs shared
  GPU 3, a control pass took about 90 s, and my estimate of 2 hours per model was wrong by a factor of 3 to 5. Changes:
  (1) order: no reset, then every mask / web-only / whole-layer reset, then the controls draw by draw, so a run stopped early
  has whole draws for every group and α; (2) resume: conditions already read are kept (40 for each run; same prompts, same
  seeds, checked by the row ids); (3) the Hybrid run moved to GPU 1 and the Neuron run to GPU 2 (second runner,
  `lanes_window1b.txt`), Layer-3 and Layer-2 started on GPU 3 with the new order. Two processes per GPU at most.
  Tested on the toy first (resume gave the same numbers). While stopping the old runs my first `pkill` matched its own
  shell and only one run stopped; the second was stopped by process id a minute later (`_runner/runner.log`, the two FAIL
  lines with exit -15 are these stops).
- **2026-12-11 00:45 PT.** Layer-2 resets stopped by hand (about 43 of 247 conditions; saved through the last multiple of 10) to give GPU 3's second slot to `16_extract_eot`. They restart from the saved file after it (`lanes_window5.txt`).
- **2026-12-11 19:23 PT.** `RESULTS.md` written from the saved reports (no model run). The outcome of the prediction in `02_scores/RESULTS.md` §3 is added there as a dated paragraph.
