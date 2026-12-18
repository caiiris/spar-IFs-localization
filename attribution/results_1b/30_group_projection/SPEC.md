# 30_group_projection: do the groups' mean gradients share a direction, or a size pattern?

Written 2026-12-12 18:30 PT, before any 1B run. Script: `attribution/lab1b/gcos.py`.

## Why

Abhinav (2026-12-12, on Gonçalo's suggestion) projected the other groups' mean gradients out of each group's gradient before
scoring. Top-100-in-mask did not move (EK-FAC 0.53 to 0.54, dot product 0.44 to 0.47 within layers). Gonçalo: "I would
expect to maybe not work but not to get basically the same shape?" His earlier division by the median over people did
move it (0.37 to 0.73). This test measures, on the question side with our pipeline, what the projection removes and
whether the per-neuron ranking can change.

## Design

Neuron first, then Layer-3 and Hybrid; all Q-all prompts, leading `<eot>`. Mean answer-loss gradient per group over all MLP
weights. Cosine between groups (all weights; per module and layer). Share of each group's squared norm in the span of
the other five (coefficients fitted over all MLP weights, and per module). Per-neuron norm raw, after each projection,
and as a ratio to the other groups' mean norm. Where the top 100 lie; Spearman of raw against projected.

## Predictions

Written after the toy code test (toy: cosine 0.26 to 0.55, 28 to 47% of the squared norm removed, Spearman of the
per-neuron norm raw against projected 0.98 to 0.99, top 100 in mask 0.15 to 0.26 raw, 0.20 to 0.32 projected, 0.76 to 0.86
size ratio). My first guess, that the projection removes under 10% of the norm, was wrong on the toy.

- 1B: the projection removes a sizeable share (over 10%) but about the same share from every neuron, so the per-neuron
  ranking barely changes: Spearman over 0.95, top 100 in mask within 0.1 of raw.
- The size ratio moves the top 100 into the group's mask by far more than either projection.
- If the Spearman is under 0.8 and the top 100 still do not move, the explanation is wrong.

## Checks

The group gradient is a mean over prompts of the same loss as `02_scores`; its per-neuron norm must equal `gradnorm` of
`02_scores/out/RUN/grad.npz` (`all`) to 4 significant figures.

## Can't show

Question side only, group means. Abhinav's test projects on the document side too and scores per document; this
explains his result only if the same geometry holds there.

## Cost

About 15 min per model.
