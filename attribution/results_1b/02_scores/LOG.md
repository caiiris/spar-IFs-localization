# 02_scores log

- **2026-12-10 19:50 PT.** `SPEC.md` written. The script ran end to end on the run 6 toy on the laptop (`results_1b/_toy_test/`, a code test, not a result). Nothing run on the 1B yet.
- **2026-12-10 20:15 PT.** `SPEC.md` changed before any 1B run (each change marked there with "changed" and what it was): the prompt-format rule.
- **2026-12-10 21:55 PT. Prompt-format check (rule in `SPEC.md`), 2,000 `Q-all` prompts per model, trained groups, no reset.**

  | Model | Answer loss, no `<eot>` | Answer loss, `<eot>` | Exact match, no `<eot>` | Exact match, `<eot>` |
  |---|---|---|---|---|
  | Hybrid | 1.529 | 1.086 | 0.091 | 0.213 |
  | Layer-3 | 0.473 | 0.430 | 0.610 | 0.634 |
  | Neuron | 1.729 | 0.602 | 0.099 | 0.498 |
  | Layer-2 | 0.767 | 0.536 | 0.410 | 0.566 |

  `<eot>` lowers the loss by more than 0.1 nats on three of four models, so by the rule **every test in this suite uses a
  leading `<eot>`** (`--bos` on every job in `attribution/lab1b/lanes_window1.txt`). Exact match here is teacher-forced
  (every answer token is the top token), not the extraction's generate-and-match. Source: `_setup/setup.log` on the
  machine (lines starting `FORMAT`). The per-prompt files of this check were deleted with the smoke-test folder before I
  copied them; the numbers above are from the log.
- **2026-12-10 21:58 PT.** Launched on Vast instance 65225456 by `runner.py` with `lanes_window1.txt` (lane score, GPU 1). Every command with its start, end and exit code: `_runner/runner.log`. Before launch, two changes after the smoke test showed the GPU memory filling up: the loss is computed on answer positions only (`common.answer_stats`), and circuits apply the output layer to the last position only. Both retested on the toy; same numbers.
- **2026-12-10 23:35 PT.** `RESULTS.md` written from the runs finished so far, with plots from `attribution/lab1b/analysis.py`. Analyses that were not in `SPEC.md` are named as added at the top of `RESULTS.md`.
- **2026-12-11 03:15 PT.** Layer-3 and Neuron outputs pulled; `analysis.py scores run6|runC` run on the laptop. `RESULTS.md` §7 added (three models side by side); §1 to §6 untouched. Added there and not in the spec: the where / whose reading of M3 and the top-1% split by class.
- **2026-12-11 19:25 PT. Plan, before running (Iris asked for it; laptop CPU, saved arrays only, no model).** `attribution/results_1b/02_scores/main_table.py` → `main_table.md`, `main_table.json`: one fixed table for the three models from `out/<run>/grad.npz`, `act.npz`, `grad_base.npz`. Rows fixed here before looking at the new numbers: first-order (reference), SNIP, Fisher, gradient norm, activation size / contrast (ratio) / change from base, each at the name and on the answer, ‖ΔW‖, and the base-model controls. Columns: M3 with the group's questions, with other trained groups', with untrained groups'; M2; share of the top 1% in the group's mask. **Intervals: a bootstrap over people can't be done from what was saved.** `scores.py` kept sums per group and half, and the halves are wordings (5 of a person-field's 10 questions each), with the same people in both. So the table gives, per number: mean and range over groups, the value on each half, and a split-half standard error pooled over groups, sqrt(mean_g (a − b)²) / 2, labelled as uncertainty over wordings. Uncertainty over people needs a rerun of the pass that saves sums per block of people; written as an open item, not run.
- **2026-12-11 19:32 PT.** `main_table.py` run (23 s). It reproduces `out/<run>/metrics.md` where they overlap (first-order on Neuron: M2 0.86, M3 0.90 / 0.40). `RESULTS.md` §8 added; §1 to §7 untouched. Rows added to `docs/proposals/rerun-1b/record.md`. Changed after the first run, display only: a standard error under 0.0005 prints as "<0.001"; a line under Layer-3's table saying its M2 compares layers.
