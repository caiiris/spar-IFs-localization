# 33_pooled_metrics: log

- **2026-12-15 01:40 PT. Plan, before running.** Asked by Iris ("do this rn on cpu"). `pooled.py` on the laptop CPU, reading saved arrays of `02_scores`, `18_split`, `08_person_controls`, `04_mattr`, `30_group_projection` and the older `e20_r6.npz`. Nothing is downloaded and no model is loaded.
- **2026-12-15 01:50 PT.** Run (`logs/run1.txt`, 100 s). Check passed (EK-FAC 0.67 to 0.71, raw 0.73 to 0.76, document gradient 0.75 to 0.78 over layers 0-13). `RESULTS.md` written. Not in the spec: nothing. Activation contrast (a ratio, never negative) went through the layer normalization too; it is in `out/tables.md` and left out of `RESULTS.md` section 2 because dividing a ratio by its layer total has no clear meaning.
