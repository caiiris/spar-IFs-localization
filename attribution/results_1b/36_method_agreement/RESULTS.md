# 36_method_agreement: results

Run 2026-12-17, laptop CPU, 14 s. `lab1b/agree.py`; full tables `out/tables.md`, numbers `out/agree.json`. Descriptive: the unit is the group (6 or 3), ranges over groups in `tables.md`, no tests.

Lists: per query group, the top 100 (or top 1%, 1,147) neurons of layers 0-13 ranked together. † = older, tuned checkpoint (EK-FAC and its parts); the rest are the untuned checkpoint.

## What is and is not here

The EK-FAC factors are not on this machine. Per-group EK-FAC neuron scores are, for Neuron and Layer-3, from the tuned checkpoint only. No per-person EK-FAC scores, and none for Hybrid.

## Neuron

| Pair (same checkpoint) | Top 100 shared | of which without regard to group | Top 1% shared | Spearman, all neurons |
|---|---|---|---|---|
| Query-gradient norm, SNIP | 0.84 | 0.64 | 0.85 | +0.98 |
| Query-gradient norm, Fisher | 0.42 | 0.37 | 0.52 | +0.84 |
| Query-gradient norm, first order | 0.33 | 0.25 | 0.39 | −0.05 |
| Query-gradient norm, activation contrast | 0.01 | 0.00 | 0.09 | +0.09 |
| First order, activation contrast | 0.00 | 0.00 | 0.03 | +0.07 |
| Circuit map, any score | 0.00 to 0.11 | | 0.02 to 0.24 | about 0 |
| EK-FAC†, raw product† | 0.42 | 0.23 | 0.48 | +0.81 |
| EK-FAC†, document gradient after H⁻¹† | 0.34 | 0.23 | 0.42 | +0.78 |
| Query-gradient norm†, document-gradient norm† | 0.03 | 0.03 | 0.10 | +0.65 |

"Without regard to group" = the same two scores' lists for two different groups.

1. **Mostly no.** Apart from query-gradient norm and SNIP (0.84), no two scores share more than about half of their top 100. EK-FAC and the raw product, which differ only by the curvature, share 0.42 (0.31 to 0.55 over groups).
2. **Much of what is shared does not depend on the group.** The query-gradient norm's lists for two different groups share 0.70 of the top 100; EK-FAC's share 0.44. For most pairs the same-group overlap is only a little above the different-group overlap.
3. **High rank correlation, different tops.** The gradient-size scores correlate at +0.7 to +0.98 over all neurons and still disagree on the top 100. The correlation is carried by the bulk (layer and neuron scale), not by the top.
4. **Finding the mask is not agreeing on neurons.** Activation contrast puts 0.98 of its top 100 in the group's mask and first order 0.69, and the two lists share 0.00. A mask has 9,064 neurons, so two scores can both land in it without a neuron in common.
5. **The two sides of the product pick different neurons.** Query- and document-gradient norms share 0.03 of the top 100 on the same checkpoint.

## Layer-3 and Hybrid

Agreement between the gradient-size scores is as high or higher (query-gradient norm with SNIP 0.76 and 0.68, with Fisher 0.64 and 0.73), and **all of it is independent of the group**: the same-group and different-group overlaps are equal (0.76 / 0.68, 0.64 / 0.63; Hybrid 0.73 / 0.73). These lists are 0.6 to 0.9 outside every mask. On Layer-3, EK-FAC†'s top 100 is 0.79 in no mask and shares 0.47 with the document-gradient norm (0.46 for different groups).

## Limits

- **Across checkpoints nothing can be read.** The query-gradient norm on the tuned and on the untuned checkpoint share only 0.12 of the top 100 (0.27 of the top 1%), nearly all of it independent of the group, and the two runs also used different query sets. So "EK-FAC against first order" and every other †-against-untuned cell is bounded by that and is not evidence of disagreement between methods.
- Per group, not per person. Per-person agreement for the non-EK-FAC scores is in `28_person_scores/overlap.md` (raw top 100: gradient norm with SNIP 0.73, Fisher 0.84, first order 0.22, activation 0.07 to 0.14, circuit lists 0.05 to 0.07).
- No split of the queries exists for these files, so there is no noise ceiling: a low overlap between two different scores is not separated here from each score's instability. The 0.84 for gradient norm and SNIP shows that at least those two lists are stable enough to agree.
- Rankings are by value; first order and the circuit map are signed.
- One training run per design.
