# 33_pooled_metrics: results

Run 2026-12-15 on the laptop CPU (`pooled.py`, 100 s). Full tables: `out/tables.md`; every number per group: `out/metrics.json`.
All of it was in the spec. Each number is the mean over the trained groups with the lowest and highest group; no
intervals over people. One training run per design.

Check: over layers 0-13 the older tuned Neuron arrays give group specificity 0.67 to 0.71 (EK-FAC), 0.73 to 0.76 (raw
product) and 0.75 to 0.78 (document gradient), the paper's numbers.

## 1. Detection with all layers ranked together (layers 0-13; layers 0-15 within 0.01 to 0.07, in the tables)

Target-mask detection: the group's masked neurons against the unmasked neurons.

| Model | Score | Inside a layer (old M3), other groups' prompts / own | Pooled, other trained groups' prompts | Pooled, own prompts | Own − other |
|---|---|---|---|---|---|
| Neuron | Query-gradient norm | 0.90 / 0.96 | 0.85 (0.84 to 0.87) | 0.94 (0.93 to 0.94) | +0.08 (+0.06 to +0.10) |
| Neuron | SNIP | 0.94 / 0.98 | 0.90 (0.88 to 0.91) | 0.96 (0.95 to 0.96) | +0.06 (+0.04 to +0.07) |
| Neuron | Fisher | 0.92 / 0.96 | 0.85 (0.84 to 0.86) | 0.89 (0.89 to 0.90) | +0.05 (+0.03 to +0.06) |
| Neuron | Output-weight norm | 0.94 | 0.94 (0.92 to 0.94) | | |
| Neuron | Weight-change norm | 1.00 | 1.00 | | |
| Neuron | EK-FAC (older tuned run) | not measured | 0.73 (0.72 to 0.74) | 0.87 (0.85 to 0.89) | +0.14 (+0.12 to +0.16) |
| Neuron | Raw gradient product (older tuned run) | not measured | 0.92 (0.91 to 0.92) | 0.98 (0.96 to 0.98) | +0.06 (+0.05 to +0.06) |
| Hybrid | Query-gradient norm | 0.68 / 0.69 | 0.39 (0.37 to 0.44) | 0.35 (0.33 to 0.38) | −0.04 |
| Hybrid | SNIP | 0.77 / 0.78 | 0.47 (0.44 to 0.53) | 0.42 (0.39 to 0.47) | −0.05 |
| Hybrid | Fisher | 0.73 / 0.73 | 0.42 (0.40 to 0.45) | 0.42 (0.39 to 0.45) | −0.01 |
| Hybrid | Output-weight norm | 0.90 | 0.93 (0.91 to 0.94) | | |
| Hybrid | Weight-change norm | 1.00 | 1.00 | | |

- **Neuron: detection holds.** The gradient scores fall by 0.04 to 0.07 when the layers are ranked together and stay at
  0.85 to 0.90 with other groups' prompts. Any-mask detection (all masks against unmasked): 0.87, 0.91, 0.85. The top 1%
  of all neurons is 0.96 to 0.99 masked (chance 0.47).
- **Hybrid: detection by the gradient scores does not hold.** Ranked over layers 0-13 they are below chance (0.35 to
  0.47): the unmasked layers 0 to 4 get larger scores than the masked halves of layers 5 to 13. The inside-layer 0.68 to
  0.77 only said which half of a masked layer was trained. With layers 14-15 added they are 0.44 to 0.56.
- Output-weight norm and weight-change norm detect the masks on both models with one ranking (0.93 to 1.00).
- Target-mask recovery (the mask against every other candidate), Neuron: query gradient 0.83, SNIP 0.84, Fisher 0.78,
  EK-FAC 0.80, raw product 0.88, document gradient 0.89, first order 0.89, activation contrast 0.76.

## 2. Layer-normalized scores, all candidates ranked together (Neuron, layers 0-13)

hat s = the score divided by its layer's total. Applied to every score that is never negative.

| Score | Group specificity: s | hat s | Recovery: s | hat s | Top 1% in the mask: s | hat s |
|---|---|---|---|---|---|---|
| Document-gradient norm | 0.77 | 0.81 | 0.89 | 0.91 | 0.39 | 0.43 |
| Raw gradient product | 0.75 | 0.76 | 0.88 | 0.89 | 0.45 | 0.49 |
| EK-FAC | 0.70 | 0.76 | 0.80 | 0.88 | 0.36 | 0.57 |
| Document gradient after the inverse Hessian | 0.64 | 0.82 | 0.70 | 0.89 | 0.35 | 0.50 |
| Query-gradient norm (same run) | 0.63 | 0.66 | 0.77 | 0.82 | 0.44 | 0.36 |
| Query-gradient norm (new retrain) | 0.69 | 0.70 | 0.83 | 0.84 | 0.33 | 0.42 |
| SNIP (new retrain) | 0.69 | 0.70 | 0.84 | 0.85 | 0.33 | 0.42 |
| Fisher (new retrain) | 0.63 | 0.66 | 0.78 | 0.82 | 0.53 | 0.44 |

- The normalization moves the raw scores by 0.01 to 0.04 and the two scores with the inverse Hessian by 0.06 and 0.18.
  After it EK-FAC equals the raw product (0.76 and 0.76) and the preconditioned document gradient equals the raw one
  (0.82 and 0.81). So on Neuron the whole pooled gap between EK-FAC and the raw product is a difference of scale between
  layers. This uses one ranking of all neurons and no mask label.
- tilde s gives the same numbers as hat s on Neuron (within 0.01).
- Hybrid and Layer-3: hat s brings the gradient scores to chance (0.50 to 0.51) from below it; tilde s gives 0.57 to
  0.59 for the query-gradient norm and SNIP. tilde s raises the layers where the group's share of the score is smaller
  than the other groups', a direction chosen after seeing that a group's layers score low.

## 3. The size ratio of `30_group_projection`

What it is (`gcos.py`): the norm, over a neuron's gate row, up row and down column, of the group's mean answer-loss
gradient on its Q-all prompts, untuned checkpoint. `ratio` divides it by the mean of the same norm for the other five
groups (trained or not) plus 1% of the median of that mean over all neurons; no denominator is zero. The other groups'
prompts are about other people, so they do not overlap the group's prompts. Candidates: all 131,072 neurons of layers
0-15. The ranges 0.15 to 0.29 and 0.93 to 1.00 are the lowest and highest of the six groups' top-100 shares on Neuron.

| Model, layers 0-13 | Group specificity: raw | ratio | Recovery: raw | ratio | Top 100: raw | ratio | Top 1%: raw | ratio |
|---|---|---|---|---|---|---|---|---|
| Neuron | 0.69 | 0.87 (0.80 to 0.90) | 0.83 | 0.84 (0.73 to 0.87) | 0.21 | 0.97 | 0.33 | 0.92 |
| Hybrid | 0.43 | 0.34 | 0.37 | 0.30 | 0.04 | 0.03 | 0.05 | 0.02 |
| Layer-3 | 0.44 | 0.39 | 0.28 | 0.28 | 0.04 | 0.01 | 0.03 | 0.02 |

On Neuron the ratio holds through the ranking for group specificity (0.69 to 0.87) and the top 1% (0.33 to 0.92). It does
not raise recovery against all other neurons (0.83 to 0.84): it gives up the part of the score that separates masked
from unmasked neurons.

## 4. What the audit of `tab:localization` found

- The Neuron, Hybrid and Layer-3 rows from `02_scores` (query gradient, SNIP, Fisher, activation contrast, first order
  "profile eval.") : group specificity is one ranking over all layers, the group's mask against the other trained
  groups' masks. Reproduced here.
- Their "Top 1%" is the top 1,310 of all 131,072 neurons (layers 0-15), chance 0.069 / 0.094 / 0.188. The unlearning
  table uses layers 0-13 (114,688; chance 0.079). Both chance values are right for their populations. The top-1% shares
  differ by at most 0.02 between the two populations, except the circuit contrast (0.33 against 0.26).
- Their "Mask" column is the inside-layer AUROC; section 1 replaces it.
- EK-FAC and raw-product AUC (0.67 to 0.71, 0.73 to 0.76): layers 0-13, one ranking; reproduced. They are from the
  older tuned run, the other Neuron rows from the untuned retrain.
- EK-FAC and raw-product "Top 1%" (0.38, 0.36; footnote c): **not reproduced.** From the same arrays I get 0.36 and 0.45
  (layers 0-13) or 0.35 and 0.44 (layers 0-15). The script behind the paper's two numbers is not on this machine.
- Restore masks: its ranking in `04_mattr` has 256 attention heads next to the neurons; neurons only give the same
  numbers (0.55, 0.27).
- Layer-2 and Layer-3 EK-FAC, raw and first-order "reset eval." entries rank 6 or 9 layers, the other Layer-3 entries
  rank neurons. Neuron-level EK-FAC on Layer-3: 0.48 (0.45 to 0.53).
- Not audited: the Weight column, Layer-2, EK-FAC ÷ base, the 2,000-prompt EK-FAC row.

## Can't show

No intervals over people. EK-FAC only on Neuron and Layer-3, from a different run and checkpoint than the other rows; none
on Hybrid. The insertion experiment's matched populations (Appendix D) need the models and a GPU; not done.
