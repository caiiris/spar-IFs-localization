# 30_group_projection: results

Written 2026-12-12 20:20 PT. Runs: Neuron, Layer-3, Hybrid on the rented 4x RTX 4090 machine (498 s, 767 s, 363 s), untuned
checkpoints, all Q-all prompts with a leading `<eot>` (6,580 to 6,890 per group). Numbers are from `out/RUN/report.md` and
`report.json`; the per-layer follow-up for Neuron is from `out/run6/norms.npz` (LOG, 19:00 PT entry).

Scope: question gradients only, group means, no Hessian and no document side. One training run per design.

## 1. What the spec asked

| | Neuron (6 groups) | Layer-3 (groups 0, 3, 5) | Hybrid (groups 0, 3, 5) |
|---|---|---|---|
| Cosine between two groups' mean gradients, all MLP weights: mean (range) | 0.39 (0.08 to 0.53) | 0.09 (-0.46 to 0.79) | 0.16 (-0.26 to 0.79) |
| Share of squared norm in the span of the other five groups, coefficients over all weights | 0.12 to 0.44 | 0.46 to 0.65 | 0.33 to 0.49 |
| Same, coefficients per module | 0.23 to 0.49 | 0.55 to 0.67 | 0.39 to 0.52 |
| Spearman of per-neuron norm, raw against projected (all weights / per module) | 0.92 to 0.98 / 0.96 to 0.99 | 0.89 to 0.93 / 0.92 to 0.96 | 0.96 to 0.97 / 0.97 to 0.98 |
| Top 100 in the group's mask, all layers: raw | 0.15 to 0.29 | 0.02 to 0.05 | 0.02 to 0.06 |
| projected (per module) | 0.27 to 0.41 | 0.07 to 0.13 | 0.03 to 0.09 |
| size ratio to the other groups | 0.93 to 1.00 | 0.00 to 0.03 | 0.00 to 0.05 |
| Top 100 in the group's mask, within the group's layers: raw | 0.39 to 0.46 | 1.00 (whole layers) | 0.57 to 0.70 |
| projected (per module) | 0.46 to 0.51 | 1.00 | 0.59 to 0.71 |
| size ratio to the other groups | 0.58 to 0.80 | 1.00 | 0.56 to 0.78 |

The top 100 over all layers is taken over the 16 x 8,192 MLP neurons. A group's mask is 9,064 neurons on Neuron (0.07 of
them), three whole layers on Layer-3 (0.19) and half of three layers on Hybrid (0.09). On Layer-3 "within the group's
layers" is 1.00 by construction and says nothing. On Hybrid the within-layer chance is 0.50.

Per layer the cosine between groups runs opposite ways on the designs. Neuron: 0.58 to 0.61 in layer 0, falling to about 0
from layer 9. Layer-3: 0.00 to 0.05 in layers 0 to 3, 0.14 to 0.20 in layers 6 to 13. Hybrid: 0.07 to 0.19 in layers 0 to 9,
0.23 to 0.42 in layers 12 and 13.

## 2. Against the predictions

| Prediction | Neuron | Layer-3 | Hybrid |
|---|---|---|---|
| The projection removes over 10% of the squared norm | held (12 to 49%) | held (46 to 67%) | held (33 to 52%) |
| Spearman raw against projected over 0.95 | failed for 5 of 6 groups with coefficients over all weights (0.92 to 0.95); held per module | failed (0.89 to 0.96) | held |
| Top 100 in mask within 0.1 of raw | held within layers (+0.03 to +0.06); failed across layers for 4 of 6 groups (up to +0.19) | held (+0.05 to +0.12 across layers: group 0 fails by 0.02) | held |
| The size ratio moves the top 100 into the mask far more than the projection | held (0.93 to 1.00 across layers) | **failed**: 0.00 to 0.03 across layers, below raw | **failed** across layers (0.00 to 0.05); within layers mixed (group 3 falls from 0.70 to 0.56, group 5 rises from 0.64 to 0.78) |
| Falsifier: Spearman under 0.8 with the top 100 unmoved | not met | not met | not met |

So the account "projection shrinks every neuron about equally, the size ratio finds the group" is a Neuron result. On
Layer-3 and Hybrid no version of the question-gradient norm puts the top 100 in the group's mask across layers; all are
below the mask's share of neurons.

## 3. Neuron by layer (exploratory, not in the spec)

| Layers | Cosine between two groups' gradients | Spearman between two groups' per-neuron norms | Median share of a neuron's squared norm removed (per-module projection) |
|---|---|---|---|
| 0 | 0.59 | 0.97 | 0.61 |
| 1 to 5 | 0.33 to 0.48 | 0.93 to 0.95 | 0.31 to 0.38 |
| 6 to 8 | 0.15 to 0.25 | 0.92 | 0.14 to 0.25 |
| 9 to 11 | 0.05 to 0.12 | 0.76 to 0.86 | 0.03 to 0.06 |
| 12 to 13 | 0.02 to 0.03 | 0.60 to 0.67 | 0.00 |

Removed share by class, layers 1 to 7 (mean over groups of the median over neurons): the group's masked neurons 0.14 to
0.31, other groups' masked neurons 0.22 to 0.39, unmasked neurons 0.23 to 0.38. From layer 9 all three are under 0.07.
These by-class numbers were read from terminal output and are not saved to a file; recompute before citing.

Reading: where the groups share a direction (early layers) the projection removes a large share from every neuron, a
little less from the group's masked neurons, which is the small gain within layers. Where they do not (late layers) there
is nothing to remove. Which neurons have large gradients is shared in every layer.

## 4. Check

Per-neuron norm of the group mean gradient against `02_scores/out/RUN/grad.npz` `gradnorm` (third slice, all prompts):
median relative difference 3e-6 (Neuron), 6e-6 (Layer-3), 6e-6 (Hybrid); largest 3.2e-4 to 3.9e-4. The spec asked for 4
significant figures; the median meets it and the worst neurons miss it in the fourth figure.

## 5. Can and can't say

Can say, Neuron: two groups' mean question gradients are neither parallel nor orthogonal overall (cosine 0.39), and
projecting the other groups out removes 23 to 49% of the squared norm while the ranking of neurons by norm barely
changes. This matches the shape of Abhinav's result (top 100 in mask 0.53 to 0.54 for EK-FAC, 0.44 to 0.47 for the dot
product, within layers).

Can't say: that it explains his result. His projection is on document attribution scores per person, with the document
side and, for EK-FAC, the Hessian; none of those are here. Can't say the size ratio is a general fix: it fails on
Layer-3 and Hybrid. Nothing here is causal.

## 6. Not done

The by-class removed share for Layer-3 and Hybrid. The same three numbers (cosine, removed share, Spearman) from Abhinav's
arrays, which is his to run.
