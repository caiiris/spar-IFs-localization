# 28_person_scores: results

Written 2026-12-12 20:35 PT. Runs: Neuron, Layer-3, Hybrid on the rented machine (run about 1,470 to 1,520 s each, analysis 40
to 83 s), untuned checkpoints, all Q-all prompts with a leading `<eot>`, 1,050 people. Full tables with intervals:
`out/RUN/analysis.md`; numbers `analysis.json`. Per-person arrays (`P_*.npy`) stayed on the machine.

Cells below are means over the people of trained groups (1,050 on Neuron, 524 on Layer-3 and Hybrid). The 95% bootstrap
intervals over people are within 0.02 of every per-person mean and are in `analysis.md`. One training run per design.

Versions: `raw`; `med` = divided by the median over all people (no labels); `z` = robust z-score over people (no labels);
`oth` = divided by the mean over the other groups' people (uses group labels). Losses: `ce` cross-entropy, `lo` minus mean
log-odds.

## 1. Neuron: top 100 neurons of a person, share in the person's group's mask / in other groups' masks

A group's mask is 0.069 of the MLP neurons, the other groups' masks 0.346.

| Score | raw | med | z | oth |
|---|---|---|---|---|
| gradient norm, ce | 0.44 / 0.45 | 0.67 / 0.23 | 0.64 / 0.22 | 0.80 / 0.12 |
| SNIP, ce | 0.43 / 0.54 | 0.64 / 0.23 | 0.60 / 0.22 | 0.78 / 0.12 |
| Fisher, ce | 0.41 / 0.49 | 0.65 / 0.25 | 0.64 / 0.24 | 0.82 / 0.09 |
| first-order, ce (uses the base model) | 0.44 / 0.56 | 0.70 / 0.26 | 0.81 / 0.15 | 0.87 / 0.10 |
| gradient norm, lo | 0.45 / 0.41 | 0.66 / 0.24 | 0.66 / 0.20 | 0.80 / 0.13 |
| Fisher, lo | 0.43 / 0.44 | 0.66 / 0.24 | 0.66 / 0.22 | 0.86 / 0.07 |
| first-order, lo | 0.38 / 0.62 | 0.69 / 0.27 | 0.79 / 0.17 | 0.87 / 0.10 |
| activation at the name | 0.48 / 0.51 | 0.61 / 0.37 | 0.60 / 0.35 | 0.71 / 0.26 |
| activation at the last prompt token | 0.21 / 0.59 | 0.87 / 0.10 | 0.89 / 0.07 | 0.97 / 0.02 |
| activation on the answer | 0.13 / 0.52 | 0.56 / 0.43 | 0.64 / 0.34 | 0.87 / 0.12 |
| activation change from base, last token | 0.04 / 0.14 | 0.83 / 0.11 | 0.84 / 0.08 | 0.93 / 0.04 |
| activation change from base, answer | 0.04 / 0.17 | 0.50 / 0.48 | 0.59 / 0.37 | 0.79 / 0.20 |

AUROC of the group's masked neurons against other groups' masked neurons moves much less: gradient scores 0.62 raw, 0.66 to
0.71 `med`, 0.69 to 0.75 `oth`; activation scores 0.54 to 0.61 raw, 0.59 to 0.66 `med`, 0.61 to 0.71 `oth`. The contrast
cleans the top of the ranking more than the ranking as a whole.

## 2. Neuron, within each layer: share of the layer's top 100 in the person's group's mask

| Score | Version | 0 | 2 | 4 | 6 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gradient norm, ce | raw | 0.19 | 0.23 | 0.30 | 0.32 | 0.35 | 0.39 | 0.46 | 0.48 | 0.69 | 0.90 |
| | med | 0.14 | 0.22 | 0.31 | 0.38 | 0.43 | 0.56 | 0.66 | 0.66 | 0.82 | 0.95 |
| | oth | 0.15 | 0.22 | 0.31 | 0.38 | 0.44 | 0.63 | 0.76 | 0.76 | 0.91 | 0.98 |
| first-order, ce | raw | 0.31 | 0.33 | 0.39 | 0.40 | 0.41 | 0.49 | 0.49 | 0.49 | 0.69 | 0.86 |
| | med | 0.19 | 0.26 | 0.29 | 0.30 | 0.35 | 0.57 | 0.66 | 0.65 | 0.81 | 0.93 |
| | oth | 0.19 | 0.26 | 0.28 | 0.29 | 0.34 | 0.64 | 0.75 | 0.73 | 0.91 | 0.98 |
| activation, last token | raw | 0.15 | 0.16 | 0.16 | 0.17 | 0.18 | 0.25 | 0.32 | 0.38 | 0.56 | 0.85 |
| | med | 0.12 | 0.08 | 0.10 | 0.09 | 0.18 | 0.70 | 0.72 | 0.67 | 0.79 | 0.95 |
| | oth | 0.12 | 0.09 | 0.09 | 0.09 | 0.19 | 0.75 | 0.78 | 0.74 | 0.88 | 0.98 |
| activation, answer | raw | 0.16 | 0.18 | 0.18 | 0.19 | 0.24 | 0.44 | 0.53 | 0.56 | 0.71 | 0.94 |
| | med | 0.13 | 0.15 | 0.17 | 0.20 | 0.31 | 0.68 | 0.73 | 0.75 | 0.84 | 0.99 |
| | oth | 0.12 | 0.13 | 0.16 | 0.19 | 0.34 | 0.78 | 0.84 | 0.84 | 0.92 | 1.00 |

The raw rows repeat Abhinav's per-layer figure with scores that use no documents and no Hessian: under 0.5 through layer 11,
0.69 and 0.90 in layers 12 and 13. Every contrast, with or without labels, leaves layers 0 to 8 under 0.5 (the largest is
0.47, log-odds gradient norm `oth` at layer 8) and lifts layers 9 to 13. In layers 0 to 3 the contrast lowers the gradient
scores a little (0.19 to 0.14 at layer 0) and the activation scores more.

## 3. Layer-3 and Hybrid

A group's mask is 0.188 of the MLP neurons on Layer-3 (other masks 0.375) and 0.094 on Hybrid (other masks 0.188, web-only
halves 0.281).

| Score | Layer-3: raw | med | oth | Hybrid: raw | med | oth |
|---|---|---|---|---|---|---|
| gradient norm, ce | 0.12 / 0.26 | 0.12 / 0.26 | 0.13 / 0.28 | 0.10 / 0.19 | 0.17 / 0.27 | 0.15 / 0.24 |
| Fisher, ce | 0.14 / 0.28 | 0.13 / 0.27 | 0.14 / 0.28 | 0.11 / 0.20 | 0.18 / 0.29 | 0.15 / 0.22 |
| first-order, ce | 0.39 / 0.57 | 0.21 / 0.32 | 0.20 / 0.30 | 0.38 / 0.49 | 0.27 / 0.39 | 0.23 / 0.30 |
| activation, last token | 0.05 / 0.10 | 0.20 / 0.36 | 0.19 / 0.34 | 0.08 / 0.16 | 0.14 / 0.22 | 0.14 / 0.20 |
| activation, answer | 0.00 / 0.01 | 0.17 / 0.34 | 0.16 / 0.33 | 0.01 / 0.02 | 0.22 / 0.39 | 0.20 / 0.34 |

AUROC against other masks: 0.48 to 0.50 for every gradient-norm, SNIP, Fisher and activation score in every version on both
models; first-order 0.52 to 0.54 raw and 0.50 after `med` or `oth`.

In every cell the top 100 fall in the group's mask and in the other groups' masks in about the ratio of their sizes (1 to 2).
No score in any version tells whose layer or half-layer it is. The first-order score puts more of its top 100 in masked
layers (0.95 and 0.87 in some mask) but splits them the same way, and the contrast removes even that.

Hybrid within a layer (chance 0.50, the masked half against the web-only half): gradient norm raw 0.53 to 0.76, `med` 0.56 to
0.69; first-order raw 0.76 to 0.96, `med` 0.66 to 0.75; activation on the answer raw 0.24 to 0.77, `med` 0.54 to 0.66. This
is "which half was trained on PII", not whose. On Layer-3 the within-layer number is 1.00 by construction.

## 4. Group level, people resampled (the interval `02_scores` lacked)

Group score = mean of the group's people; `ratio` = divided by the mean of the other groups. Range over groups; the widest
95% interval over resampled people in the last column.

| Model | Score | Top 100 in mask: raw | ratio | AUROC against other masks: raw | ratio | Widest interval (AUROC) |
|---|---|---|---|---|---|---|
| Neuron | Fisher, ce | 0.28 to 0.44 | 0.93 to 1.00 | 0.62 to 0.64 | 0.86 to 0.91 | 0.03 |
| Neuron | first-order, ce | 0.59 to 0.78 | 0.49 to 0.70 | 0.82 to 0.89 | 0.64 to 0.82 | 0.09 |
| Neuron | activation, last token | 0.15 to 0.25 | 0.96 to 1.00 | 0.55 to 0.56 | 0.68 to 0.69 | 0.003 |
| Neuron | activation, answer | 0.06 to 0.13 | 0.96 to 0.99 | 0.60 to 0.63 | 0.80 to 0.81 | 0.01 |
| Layer-3 | Fisher, ce | 0.09 to 0.17 | 0.03 to 0.07 | 0.46 to 0.51 | 0.39 to 0.53 | 0.03 |
| Layer-3 | first-order, ce | 0.28 to 0.57 | 0.19 to 0.26 | 0.66 to 0.68 | 0.50 to 0.53 | 0.03 |
| Hybrid | Fisher, ce | 0.03 to 0.15 | 0.14 to 0.16 | 0.44 to 0.54 | 0.40 to 0.50 | 0.03 |
| Hybrid | first-order, ce | 0.28 to 0.48 | 0.11 to 0.28 | 0.64 to 0.78 | 0.43 to 0.60 | 0.03 |

The first-order score is the one score that the ratio makes worse, on all three models.

## 5. Against the predictions

| Prediction | Outcome |
|---|---|
| Raw, every score: top 100 mostly in other groups' masks on Neuron | Held weakly for the gradient scores (0.41 to 0.45 in the group's mask, 0.41 to 0.62 in others), clearly for activation at the last token and on the answer (0.13 to 0.21 against 0.52 to 0.59). The per-person raw share is higher than Abhinav's 0.37 |
| Median division raises top 100 in mask for every score on Neuron | Held for all 12 scores of §1 (+0.13 to +0.79) |
| ... to within 0.15 of the labelled contrast | Held for gradient norm, SNIP, activation at the name and at the last token; missed for Fisher (0.17 short), first-order (0.17), log-odds Fisher (0.20), activation on the answer (0.31) |
| Layers 0 to 8 stay under 0.5 after the contrast; layers 9 to 13 rise | Held for every score |
| Log-odds against cross-entropy: no change for the raw scores | Held for gradient norm, SNIP and Fisher (top 100 within 0.03, AUROC 0.62 both). First-order is lower under log-odds (0.38 against 0.44; AUROC 0.57 against 0.62). After the contrast, log-odds is a little higher (top 1,000: 0.64 against 0.57 for `med` gradient norm; AUROC 0.70 against 0.68) |
| Layer-3 and Hybrid: raw scores already do better than on Neuron; the contrast adds less | **Failed.** Raw scores are at or below the mask's share of neurons, and no contrast lifts them above it |

## 6. Checks

- Batched Fisher and gradient norm against per-prompt autograd: run in the smoke test before launch (LOG, 18:42 PT entry).
- Group mean against `02_scores/out/RUN/metrics.json` (`M2`, AUROC against other masks), per group: Fisher differs by at most
  0.0004 (Neuron), 0.0007 (Layer-3), 0.0004 (Hybrid); first-order by at most 0.0013, 0.0012, 0.0017. The spec asked for 3
  decimals; Fisher meets it, first-order differs in the third decimal. The group mean here weights people equally and
  `02_scores` weights prompts equally. The activation scores were not compared (different statistic in `02_scores`).

## 7. Can and can't say

Can say: on Neuron, the size of a neuron's score across people carries a component shared by all people, for every score
tried, with or without documents, Hessian or base model. Dividing it out without labels moves a person's top 100 from under
half to about two thirds in the group's mask (activation at the last token: 0.21 to 0.87). The gain is confined to layers
9 to 13. On Layer-3 and Hybrid there is no group signal in any of these scores to recover.

Can't say: that the contrast finds a person's neurons (the target here is the group's mask); that it works outside
neuron-level masks; anything causal (`29_reset_exact`). The pool for the contrast is the 1,050 people of this dataset.
A person's row is 30 to 40 prompts.

## 8. Not done

EK-FAC and the dot product per person are Abhinav's and are not in this test. The per-field split of these tables.

## 9. Do the scores and the swap pick the same neurons for a person? (CPU, 2026-12-13)

`lab1b/overlap.py` on saved files; full tables in `overlap.md`, numbers in `overlap.json`, figure `overlap.png`. Per person, top 100 MLP neurons of all 16 layers; scores divided by the median over people unless said; means over people (720 Neuron, 489 Layer-3, 407 Hybrid), 95% bootstrap intervals in `overlap.md`. Two random lists of 100 share 0.0008.

| Share of top 100 in common | Neuron | Layer-3 | Hybrid | Largest the layer profiles allow |
|---|---|---|---|---|
| gradient norm, SNIP, Fisher, with each other | 0.73-0.81 | 0.69-0.81 | 0.68-0.81 | 0.83-0.92 |
| first order with those three | 0.48-0.60 | 0.30-0.33 | 0.41-0.45 | 0.74-0.80 |
| activation (name or last token) with the four gradient scores | 0.14-0.28 | 0.03-0.08 | 0.05-0.12 | 0.38-0.61 |
| activation at the name with activation at the last token | 0.02 | 0.02 | 0.02 | 0.16 / 0.53 / 0.43 |
| swap at the name with the four gradient scores | 0.06-0.08 | 0.03-0.04 | 0.03-0.04 | 0.34-0.48 |
| swap at the read position with the four gradient scores | 0.05-0.06 | 0.02-0.04 | 0.02-0.03 | 0.42-0.52 |
| swap with activation at the same position | 0.11-0.13 | 0.04-0.06 | 0.04-0.07 | 0.32-0.79 |
| swap, two halves of the person's pairs | 0.12 / 0.14 | 0.10 / 0.17 | 0.10 / 0.19 | |

Share of a score's top 100 inside the swap's top 1,000 at the name, same person / a group-mate: gradient norm 0.19 / 0.12 (Neuron), 0.11 / 0.02 (Layer-3), 0.10 / 0.02 (Hybrid); activation at the name 0.38 / 0.24, 0.14 / 0.01, 0.17 / 0.02. The swap's two halves: 0.33, 0.23, 0.24.

Reading:

- The three query-gradient scores are one list (0.7 to 0.8 in common in every model). This also bounds how noisy each of them can be.
- The first-order score, which has the training change, shares a third to a half of its top 100 with them where its depth would allow three quarters. The activation contrast shares less (0.03 to 0.28). These differences are not depth: chance given the layer profiles is under 0.01 everywhere, and the profiles allow two to ten times the overlap seen.
- The swap's neurons are close to disjoint from every score's top 100 (0.02 to 0.08), but **the swap list repeats poorly**: two halves of a person's pairs share 0.10 to 0.19 of the top 100. So at this size "the swap finds other neurons than the scores" is not shown; what is shown is that a score's top 100 lands in the person's swap top 1,000 at about half the rate the swap's own half does (0.10-0.19 against 0.23-0.33), and on Layer-3 and Hybrid five times more than in a group-mate's (0.10-0.11 against 0.02). On Neuron most of that overlap is shared with group-mates (0.19 against 0.12).
- Contrasted lists are specific to the person on Layer-3 and Hybrid (a group-mate shares 0.01-0.02, as a person of another group does). On Neuron a group-mate shares 0.16 of the gradient-norm list and 0.37 of the activation list, a person of another group 0.01: the lists carry the group. Raw gradient lists are half common to everyone on Layer-3 and Hybrid (0.48-0.57 with any other person).
- The swap's top 100 at the name on Neuron is 0.29 in the group's mask and 0.69 in other groups' masks (the paper's "two thirds in other groups' masks" from the first-token run, here on the fact token and 720 people).

Limits: sets of 100, not effects (two disjoint sets can do the same thing causally); the score lists have no split-half on disk (the 0.7-0.8 agreement inside the gradient family is the only handle on their noise, and the first-order and activation lists have `act` against `act - base` at 0.40-0.88); swap attribution is first-order and averaged over 2 to 14 pairs; no influence (EK-FAC) scores per person on disk, so nothing here is about influence itself.

Follow-up (Iris, 2026-12-13; not run): a proper run with every list built on split halves of a person's prompts, EK-FAC influence as one of the scores, and insertion as well as resets of each list's neurons; then find which neurons differ between two lists (layer, mask, position) and what resetting or inserting only those does. Needs a GPU and Abhinav's per-person influence scores.
