# 33_pooled_metrics: detection and specificity with every layer ranked together

Written 2026-12-15 01:40 PT, before the first run. Script: `attribution/lab1b/pooled.py`. CPU, saved arrays only.

## Why

Review of 2026-12-15 (Iris, from the mentor's point): the "Mask" numbers of `tab:localization` are M3 of `metrics.py`, an
AUROC inside each layer averaged over the group's layers. A ranking inside a layer is not a localization result. This
test recomputes them with one ranking over a stated candidate population, and adds the layer-normalized scores ranked
the same way.

## Definitions

U: the candidate neurons. Two versions: MLP neurons of layers 0-13, and of layers 0-15. M_g: group g's mask. M: the union
of the trained groups' masks. s_g(n): the score from group g's data. All AUROCs rank U (or the two classes named) together.

| Metric | Positive | Negative |
|---|---|---|
| Group specificity | M_g | M \ M_g |
| Target-mask detection | M_g | U \ M |
| Any-mask detection | M | U \ M |
| Target-mask recovery | M_g | U \ M_g |

Target-mask detection is computed three times: with s_g (the group's prompts), with s_h for the other trained groups h
(mean over h), and with the untrained groups' s_h (Hybrid). The paired difference is own minus other trained, per group.
Top 100 and top 1% of U: share in M_g, in M, and chance.

## Scores

New retrains, untuned, Q-all prompts (`02_scores`): query-gradient norm, SNIP, Fisher, activation contrast on the answer,
first order, weight-change norm. Output-weight norm (`18_split`, `wdown`). Circuit contrast (`08_person_controls`
`group_map.npz`, last token, both halves summed; first answer token). Learned restore masks (`04_mattr`, uniform budget;
the first 131,072 scores are the neurons; own prompts only). Neuron and Hybrid; Layer-3 for the scores that exist.

Older tuned Neuron run, 16 queries per group and prose documents (`gradient_mechanism/results/e21/e20_r6.npz`, same mask):
EK-FAC sum |r|, raw product sum |d q|, document-gradient norm, query-gradient norm, document gradient after the inverse
Hessian. No EK-FAC arrays exist for Hybrid on this machine. Check: over layers 0-13 these must reproduce the paper's
group specificity (EK-FAC 0.67-0.71, raw 0.73-0.76, document gradient 0.75-0.78).

## Layer normalization (scores that are never negative only)

hat s(n) = s(n) / sum of s over the neurons of n's layer. tilde s(n) = hat s(n) / Z_g(l), Z_g(l) = hat T_g(l) / mean over
trained groups h of hat T_h(l), hat T_g(l) = T_g(l) / sum over the candidate layers of T_g. Signed scores (first order,
contrasts) are not normalized: a signed layer sum can cancel or flip the order.

## Group-size ratio (`30_group_projection`)

Group specificity, recovery, top 100 and top 1% for its saved `raw`, `ratio`, `global` and `module` norms, both populations.

## No predictions that I can defend

The inside-layer detection numbers were 0.90 to 0.98 on Neuron. Scores differ in scale between layers, so the pooled
numbers can be lower; I do not know by how much.

## Can't show

Ranges over groups, no intervals over people (not saved). One training run per design. The EK-FAC rows are a different
run and checkpoint (tuned) from the other rows. The insertion experiment (Appendix D) needs the models and a GPU and is
not redone here.
