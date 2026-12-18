# 28_person_scores: the cheap scores per person, raw and contrasted

Written 2026-12-12 14:20 PT, before any run. Script: `attribution/lab1b/pscores.py` (`run` on GPU, `analyze` on the same machine).

## Why

1. `02_scores` saved sums per group and wording half, so the main table has no interval over people (`02_scores/RESULTS.md` §8).
2. Abhinav (2026-12-12): dividing a person's EK-FAC or dot-product scores by the median over people lifts top-100-in-mask on Neuron
   from 0.37 to 0.73, with no labels; by the other groups' mean to 0.94 to 0.97. Gonçalo asked for more tests of this contrast.
   Is it specific to document attribution, or does every score's size carry a component shared by all groups?
3. Abhinav's per-layer figure: within a layer, top neurons are in some mask everywhere, in the right group's mask from layer 9 on.
   Does the contrast recover the early layers?
4. Fathma: the log-odds loss gives most of her gain on the unmasked model.

## Design

Layer-3, Neuron, Hybrid; all Q-all prompts of all 1,050 people (untrained groups stay in the pool for the contrast), leading `<eot>`.
Per person: gradient norm, SNIP, first-order, Fisher under two losses (cross-entropy; minus mean log-odds), and mean activation
and activation difference from base at the name, the last prompt token and the answer. Fisher per prompt comes from the
identity ‖dL/dW row‖² = d'(XX')d instead of one backward pass per prompt.
Versions of each score: raw; divided by the median over people; robust z-score over people; divided by the mean over the
other groups' people (uses labels). eps = 1% of the median denominator.

## Read-out

Per person of a trained group: where the top 100 and top 1,000 lie; AUROC of the group's masked neurons against other masks;
within each layer, the share of the layer's top 100 in the group's mask. Means with a 95% bootstrap over people. For scores that
are means over prompts, also the group-level score of `02_scores` with people resampled (the interval the main table lacks).

## Predictions, written before the run

- Raw, every score: top 100 mostly in other groups' masks on Neuron (as Abhinav's 0.37).
- Median division raises top-100-in-mask for every score on Neuron, to within 0.15 of the labelled contrast. If it helps only
  some scores, "shared size" is a property of those scores, not of gradients in general.
- Per layer: the toy (30 people, a code test) had the contrast LOWER the early layers and raise the late ones. Prediction for
  1B: layers 0 to 8 stay under 0.5 after the contrast; layers 9 to 13 rise. If the early layers rise to the late layers'
  level, the "whose" signal was there and hidden by size.
- Log-odds against cross-entropy: no change in where the top neurons lie for the raw scores on masked models (the loss rescales
  each prompt's gradient; it should matter where prompts differ in confidence). Open for the contrasted versions.
- Layer-3 and Hybrid: masks are whole layers or half-layers, so raw scores already do better than on Neuron; the contrast adds less.

## Checks

Batched Fisher and gradient norm against per-prompt autograd on three prompts (relative difference under 1e-3).
The mean over a group's people of `fisher_ce` and `act_*` agrees with `02_scores` (same prompts, same loss) to 3 decimals in AUROC.

## Can't show

A person's row is built from 30 to 40 prompts; people-level noise is part of the interval. The contrast pool is the 1,050
people of this dataset; a deployment would need its own pool.

## Cost

About 30 to 45 min per model for `run`, 20 min for `analyze`. Per-person arrays (about 8 GB per model) stay on the machine.
