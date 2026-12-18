# 04_mattr log

- **2026-12-10 19:50 PT.** `SPEC.md` written. The script ran end to end on the run 6 toy on the laptop (`results_1b/_toy_test/`, a code test, not a result). Nothing run on the 1B yet.
- **2026-12-10 21:55 PT.** Prompt-format check done (`02_scores/LOG.md`): every job uses a leading `<eot>` (`--bos`).
- **2026-12-10 21:58 PT.** Launched on Vast instance 65225456 by `runner.py` with `lanes_window1.txt` (lane mattr, GPU 2). Every command with its start, end and exit code: `_runner/runner.log`. Before launch, two changes after the smoke test showed the GPU memory filling up: the loss is computed on answer positions only (`common.answer_stats`), and circuits apply the output layer to the last position only. Both retested on the toy; same numbers.
- **2026-12-10 23:35 PT.** `RESULTS.md` written from the runs finished so far, with plots from `attribution/lab1b/analysis.py`. Analyses that were not in `SPEC.md` are named as added at the top of `RESULTS.md`.
- **2026-12-10 23:45 PT.** Iris: the keep-term ablation (web text, untrained groups) could be run later; flagged in `RESULTS.md` §6 point 6 and in `docs/proposals/rerun-1b/07-backlog.md` (U-17). Not scheduled, nothing launched.
