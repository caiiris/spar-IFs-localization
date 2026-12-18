# 36_method_agreement: do the scores pick the same top neurons?

Written 2026-12-17 00:15 PT, before the first run. Script `attribution/lab1b/agree.py`. CPU, saved files only, seconds.

## Question

Asked by Iris: "do we have the ek fac fit? do these methods even find the same top neurons?"

## What is on this machine

- The EK-FAC factors themselves are not here (they are on the Hub: Abhinav's `lacuna-run6-retrain-ekfac`; `17_hessian_mask` holds only statistics of them).
- Per-group, per-neuron EK-FAC scores exist for Neuron and Layer-3 from the **older, tuned** checkpoint (`gradient_mechanism/results/e21/e20_r6.npz`, `results/per_weight/runC/neuron_factors.npz`), with the raw gradient product, the query- and document-gradient norms and the document gradient after the inverse Hessian from the same run.
- The other per-group scores (`02_scores` and the rest, as loaded by `pooled.scores_of`) are from the **untuned** checkpoint.
- No per-person EK-FAC scores are here. Per-person agreement between the other scores is already in `28_person_scores/overlap.md`.

## Quantity

For a query group g and a score, the list = the top k neurons of layers 0-13 ranked together (114,688 candidates), by the score's value. k = 100 and k = 1,147 (1%).
For two scores a, b: overlap = |list_a(g) ∩ list_b(g)| / k. Mean and range over the trained groups. Chance k / 114,688 (0.0009, 0.01).

Three references, needed to read an overlap:

1. **Same score, other group**: |list_a(g) ∩ list_a(h)| / k, mean over h ≠ g. How much of a list does not depend on the query group. Two scores can agree only through this part.
2. **Other score, other group**: |list_a(g) ∩ list_b(h)| / k. Overlap of a and b that is specific to the group = same-group overlap minus this.
3. **Same score, other checkpoint**: query-gradient norm on the tuned run against the untuned run. Bounds what any tuned-against-untuned pair can show. Pairs across checkpoints are marked.

Also: Spearman correlation over the 114,688 neurons, and each list's share in the group's mask, other masks, no mask.

## Statistics

Descriptive. The unit is the group (6 on Neuron, 3 on Layer-3 and Hybrid), which is too few for a test; ranges over groups are given, no p-values, and no claim rests on a difference smaller than the range. k fixed here. Rankings by value (signed scores are not made absolute), as in `33_pooled_metrics`.

## Can't show

Per-person agreement for EK-FAC; EK-FAC on the untuned checkpoint; EK-FAC on Hybrid (no scores). One training run per design.
