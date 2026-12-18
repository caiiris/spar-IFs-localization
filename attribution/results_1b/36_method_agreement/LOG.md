# 36_method_agreement: log

- **2026-12-17 00:15 PT. Plan, before running.** `agree.py` on the laptop CPU, 2 threads, from the per-group score files `pooled.scores_of` reads. No model loaded, nothing downloaded. Quantities and references fixed in `SPEC.md`.
- **2026-12-17 00:22 PT. Run 1 done** (14 s, 2 threads; `logs/run1.txt`). No reruns, nothing changed after seeing the output. `RESULTS.md` written. Noted there: tuned-against-untuned cells are bounded by the query-gradient norm's own cross-checkpoint overlap (0.12) and are not read.
