# 29_reset_exact: results

Written 2026-12-12 20:32 PT. Runs on the rented machine, untuned checkpoints, leading `<eot>`: Neuron (120 people, 20 per
trained group), Layer-3 and Hybrid (60 people each). Full tables with intervals and exact-match columns:
`out/RUN/report.md`. Spec and predictions: `SPEC.md`. One training run per design.

## What was done

For each person, neurons are scored from half of that person's prompts. The top 100 (or 1,000) neurons, out of all MLP
neurons of the 16 layers, are set back to the base model. Answer loss is then read on the person's other prompts
(other wordings of the same facts), on 64 prompts of group-mates and on 64 prompts of other trained groups. "Raw" is the
score as it is; "contrasted" is the score divided by its median over people (`28_person_scores`). Controls: the same
number of random neurons from the group's mask, and of random neurons.

## Top 100 neurons: rise in answer loss, in nats (person / group-mates / other groups)

| Score | Version | Neuron | Layer-3 | Hybrid |
|---|---|---|---|---|
| Gradient norm | raw | +4.21 / +3.30 / +2.59 | +0.96 / +0.69 / +0.74 | +1.73 / +1.30 / +1.26 |
| Gradient norm | contrasted | +3.36 / +1.39 / +0.09 | +0.31 / +0.03 / +0.04 | +1.02 / +0.12 / +0.11 |
| Fisher | raw | +4.16 / +3.31 / +2.59 | +1.05 / +0.76 / +0.81 | +1.88 / +1.42 / +1.38 |
| Fisher | contrasted | +3.17 / +1.25 / +0.10 | +0.36 / +0.04 / +0.05 | +1.11 / +0.14 / +0.13 |
| First-order (given the base model) | raw | +5.69 / +5.17 / +4.53 | +2.21 / +1.18 / +1.16 | +3.47 / +2.14 / +1.96 |
| First-order | contrasted | +2.67 / +0.82 / +0.13 | +0.50 / +0.04 / +0.04 | +1.33 / +0.15 / +0.14 |
| Activation at the answer | raw | +2.18 / +1.83 / +1.90 | +0.09 / +0.07 / +0.08 | +0.38 / +0.22 / +0.20 |
| Activation at the answer | contrasted | +2.26 / +1.31 / +0.13 | +0.38 / +0.06 / +0.06 | +1.07 / +0.18 / +0.18 |
| 100 random neurons of the group's mask | | +1.09 / +1.15 / +0.17 | +0.03 / +0.03 / +0.01 | +0.16 / +0.14 / +0.06 |
| 100 random neurons | | +0.06 / +0.06 / +0.07 | +0.01 / +0.01 / +0.01 | +0.03 / +0.02 / +0.02 |

No-reset loss: Neuron 0.55 / 0.56 / 0.49; Layer-3 0.45 / 0.45 / 0.41; Hybrid 1.05 / 1.18 / 1.26.

## Person over group-mates (the person's rise minus the group-mates', 95% interval over people), top 100

| Score | Version | Neuron | Layer-3 | Hybrid |
|---|---|---|---|---|
| Gradient norm | raw | +0.91 (+0.74 to +1.08) | +0.27 (+0.16 to +0.39) | +0.44 (+0.28 to +0.61) |
| Gradient norm | contrasted | +1.97 (+1.75 to +2.19) | +0.28 (+0.20 to +0.36) | +0.90 (+0.76 to +1.04) |
| First-order | raw | +0.52 (+0.36 to +0.69) | +1.04 (+0.85 to +1.20) | +1.33 (+1.12 to +1.55) |
| First-order | contrasted | +1.85 (+1.63 to +2.07) | +0.45 (+0.36 to +0.54) | +1.18 (+1.03 to +1.33) |
| Random neurons of the mask | | -0.06 (-0.19 to +0.08) | -0.00 (-0.01 to +0.01) | +0.02 (-0.01 to +0.05) |

## Share of the top 100 in the group's mask

| Score | Version | Neuron (a random neuron: 0.07) | Layer-3 (0.19) | Hybrid (0.09) |
|---|---|---|---|---|
| Gradient norm | raw / contrasted | 0.45 / 0.67 | 0.12 / 0.12 | 0.10 / 0.16 |
| First-order | raw / contrasted | 0.42 / 0.71 | 0.38 / 0.20 | 0.39 / 0.28 |
| Activation at the answer | raw / contrasted | 0.13 / 0.58 | 0.00 / 0.16 | 0.02 / 0.20 |

## Top 1,000

Neuron: the raw gradient scores raise everyone's loss by 6 to 9 nats with little or no difference between the person and
group-mates (+0.06 to +0.28). Contrasted: person +5.0 to +5.4, group-mates +4.0 to +4.3, other groups +0.7 to +1.2; 1,000 random mask neurons
+5.29 / +5.30 / +3.17. Layer-3 and Hybrid, contrasted: person +0.80 to +1.08 and +2.13 to +2.67, group-mates +0.15 to
+0.22 and +0.53 to +0.73, other groups about the same as group-mates.

## Against the predictions

| Prediction | Outcome |
|---|---|
| Raw top k: about as much for group-mates as for the person; on Neuron also for other groups | Mostly held: raw resets damage everyone (Neuron +2.6 to +4.5 for other groups). But the person's rise is larger than group-mates' in every model (intervals exclude zero at k = 100) |
| Contrasted: a larger share in the mask, a larger rise for person and group-mates, a smaller one for other groups | Held on Neuron for the share and for other groups (+0.09 to +0.13 against +2.6 to +4.5). The rise for the person is smaller than raw, not larger. On Layer-3 the share does not rise |
| Selectivity for the person over group-mates is small for every score | **Failed.** Contrasted scores: +1.9 to +2.2 nats on Neuron, +0.3 to +0.5 on Layer-3, +0.9 to +1.2 on Hybrid; random mask neurons: 0 |
| Random mask neurons do less than the contrasted top k | Held at k = 100 in every model. At k = 1,000 on Neuron they do as much to the person (+5.29 against +5.0 to +5.4) and more to other groups |

## Check

After all resets were undone the no-reset loss repeated within 1e-6 (8.6e-7, 9.5e-7, 2.4e-7; the spec asks under 1e-3).

## Can say

- In all three models, 100 neurons chosen by a contrasted score for one person raise that person's loss, on wordings the
  score did not see, several times more than group-mates' loss, and 100 random neurons of the group's mask do not.
- On Layer-3 and Hybrid those neurons are mostly outside the group's mask (0.11 to 0.28 inside), and resetting them
  leaves group-mates and other groups about equally untouched (+0.03 to +0.18).
- On Neuron they are two thirds inside the mask, and group-mates lose +0.8 to +1.5 where other groups lose +0.1.
- The contrast matters more than the choice of gradient score: gradient norm, Fisher and first-order give similar
  numbers once contrasted.

## Can't say

- That these neurons store the person's facts. The person's test prompts share the name and the answers with the prompts
  the score was computed on; neurons that respond to the name tokens would give the same result. No test here separates
  the two.
- That this is "localization finer than the mask" in the mask's sense. The masks say where gradients were allowed to
  write. On Layer-3 and Hybrid most of the selected neurons are in layers or halves the group could not write to.
- Anything about relearning or about what else the reset removes: a reset to base removes all that training put on those
  neurons. Exact match moves less clearly than loss (person -0.11 to -0.19 on Layer-3 contrasted, from 0.64).
- 20 people per group, one draw of people, one training run per design. Layer-3 and Hybrid have 60 people.

## Not done

A control with another person's contrasted top 100 from the same group (the group-mates column is close to it, read the
other way). Resets by layer. Mean ablation in place of the reset.
