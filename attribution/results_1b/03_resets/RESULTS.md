# 03_resets results

Status, 2026-12-11: **done on all four models** (Hybrid 04:36 PT, Layer-3 05:30, Layer-2 05:53, Neuron 06:39). Untuned
checkpoints of the mentor's retrains, prompts with a leading `<eot>`, all of `Q-all` (40,550 prompts) for the mask,
web-only and whole-layer resets; every 4th prompt for the 20 control draws. Written up 2026-12-11 evening from
`out/<run>/report.md` and `report.json`. The run's restarts are in `LOG.md`.

Words used below. A reset moves a neuron's three weight vectors a fraction α of the way back to the base model.
"The group" is the group whose mask is reset; "other trained" are the other groups the model was trained on;
"untrained" are groups 1, 2, 4 on the three models that did not see them. M4 = the group's loss rise minus the other
trained groups' loss rise. All changes are in mean answer loss, nats per token, against no reset.

## 1. Before any reset

| Model | Answer loss, trained groups | Exact match, trained groups | Answer loss, untrained groups |
|---|---|---|---|
| Neuron | 0.52 to 0.66 | 0.48 to 0.56 | |
| Layer-2 | 0.34 to 0.78 | 0.41 to 0.70 | 5.5 to 5.6 |
| Layer-3 | 0.34 to 0.61 | 0.54 to 0.71 | 5.6 to 5.7 |
| Hybrid | 0.88 to 1.40 | 0.15 to 0.31 | 5.7 |

## 2. Findings

![All resets](resets_all.png)

### 2.1 Resetting a group's mask by 5%

| Model | The group's loss | Other trained groups' loss | Untrained groups' loss | M4 | The group's exact match | Other trained groups' exact match, change |
|---|---|---|---|---|---|---|
| Neuron (6 groups) | +5.07 to +5.83 | +2.80 to +3.88 | | +1.45 to +2.39 | 0.48–0.56 → 0.000 | −0.49 to −0.51 |
| Layer-2 (groups 0 / 3 / 5) | +0.59 / +0.28 / +0.27 | +0.10 / +0.04 / −0.01 | −0.21 / −0.09 / −0.05 | +0.49 / +0.24 / +0.28 | 0.41 → 0.16, 0.53 → 0.34, 0.70 → 0.48 | −0.07 / −0.03 / −0.00 |
| Layer-3 (groups 0 / 3 / 5) | +0.67 / +0.38 / +0.39 | +0.11 / +0.09 / +0.05 | −0.27 / −0.20 / −0.07 | +0.56 / +0.28 / +0.34 | 0.54 → 0.18, 0.65 → 0.37, 0.71 → 0.40 | −0.10 / −0.08 / −0.05 |
| Hybrid (groups 0 / 3 / 5) | +2.94 / +1.11 / +2.46 | +2.34 / +0.54 / +1.79 | −0.66 / −0.35 / −0.31 | +0.61 / +0.57 / +0.67 | 0.15 → 0.00, 0.23 → 0.03, 0.31 → 0.01 | −0.27 / −0.14 / −0.17 |

The group's 95% intervals over people are ±0.02 to ±0.14 around each number (in `report.md`).

**F1. On Layer-2 and Layer-3 a 5% reset is specific.** The group loses 0.27 to 0.67 nats and a third to two thirds of
its exact matches; the other trained groups lose 0.1 nats or less and at most 0.10 of exact match. M4 is above every one
of the 20 "mix" draws (their M4 lies between −0.05 and +0.06).

**F2. On Neuron a 5% reset of one group's mask takes out every group's answers.** The group's loss rises by 5.1 to 5.8
nats and the other five groups' by 2.8 to 3.9; exact match goes to 0.000 for the group and falls by about 0.50 for the
others, which is nearly all they had. M4 is positive (+1.45 to +2.39) and above all 20 mix draws for every group (mix
M4 between −0.45 and +0.60), so the group is hit harder. It is a difference in how far past zero each side falls, not
"one group forgotten, the others kept".

**F3. On Neuron, the same number of neurons spread over all six masks does far less.** "Mix" at 5% raises loss by 0.36
to 0.61 (range over draws 0.17 to 1.59) against +5.1 to +5.8 for one whole mask, and +2.8 to +3.9 for the bystander
groups of a whole-mask reset. Each mix draw resets about a sixth of every group's mask; a mask reset takes all of one
group's and none of anyone else's. So a group is damaged more by losing all of another group's mask than by losing a
sixth of its mask together with a sixth of everyone else's. The damage does not add up over neurons; what matters is
whether a mask is moved as a whole.

**F4. Neurons outside the masks do nothing at these sizes**, on Neuron, Layer-2 and Layer-3: "unm" changes loss by −0.06
to +0.05 at either α, and exact match by at most 0.05 in either direction.

**F5. On three models a mask reset lowers the untrained groups' loss** at 5% (−0.05 to −0.66). The mask makes the model
worse on people it was not trained on, and moving it back toward the base model undoes a little of that.

### 2.2 Resetting by 25%

| Model | The group's loss | Other trained groups' loss | M4 | Is M4 above all 20 mix draws? |
|---|---|---|---|---|
| Neuron | +7.9 to +10.0 | +7.6 to +9.8 | +0.12 to +0.47 | Groups 0 and 4 only |
| Layer-2 | +4.18 / +3.35 / +4.43 | +3.77 / +1.82 / +2.59 | +0.41 / +1.53 / +1.83 | Yes |
| Layer-3 | +4.15 / +3.34 / +4.08 | +3.57 / +2.11 / +2.31 | +0.57 / +1.24 / +1.77 | Yes |
| Hybrid | +5.34 / +5.61 / +7.77 | +5.39 / +4.90 / +7.06 | −0.06 / +0.70 / +0.71 | Yes for 3 and 5; group 0's M4 is at zero |

**F6. At 25% no model is specific.** Exact match is 0.000 to 0.005 for the group everywhere, and the other trained
groups lose 0.46 to 0.67 of exact match on Layer-2 and Layer-3. On the layer models the bystanders' loss rise is 54 to
90% of the group's.

**F7. On the layer models, the first group's reset is the least specific at 25%** (M4 +0.41 and +0.57 for group 0
against +1.2 to +1.8 for groups 3 and 5). Group 0 has the earliest layers (5 to 7 in Layer-3), so every later mask
reads what its layers write. But a reset of group 5's layers, the last, still costs the earlier groups +2.3 to +2.6, so
"later layers depend on earlier ones" does not cover it.

### 2.3 Hybrid's halves (H1)

At 5%:

| Reset | Group 0 (layers 5, 8, 11): the group / other trained / untrained | Group 3 (layers 6, 9, 12) | Group 5 (layers 7, 10, 13) |
|---|---|---|---|
| Masked half | +2.94 / +2.34 / −0.66 | +1.11 / +0.54 / −0.35 | +2.46 / +1.79 / −0.31 |
| Web-only half of the same layers | +2.20 / +2.99 / +1.05 | +0.02 / −0.02 / +0.27 | +4.34 / +4.40 / +1.82 |
| Both halves (whole layers) | +1.04 / +0.21 / −0.14 | +0.61 / +0.06 / +0.01 | +0.55 / +0.05 / −0.12 |
| Random third of all masks ("mix", mean of 20) | +1.56 / +1.25 / −0.59 | +1.27 / +1.41 / −0.59 | +1.25 / +1.41 / −0.58 |

**F8. Resetting both halves of a group's layers costs less than resetting either half, and is the most specific reset
on Hybrid.** Whole layers: the group +0.55 to +1.04, other trained groups +0.05 to +0.21. The masked half alone costs
the group 1.8 to 4.5 times as much and the bystanders 9 to 36 times as much. A superset of the neurons does less damage.
So the two halves of a layer compensate each other: moving one without the other breaks something that moving both
keeps. `10_norm_cancel` measures this in the MLP's output.

**F9. The web-only half matters as much as the masked half for recall, in two of the three sets of layers.** A 5% reset
of the web-only half of group 0's layers costs group 0 +2.2 nats and of group 5's layers costs group 5 +4.3, with the
other trained groups hit as hard or harder, and the untrained groups hit too (+1.1, +1.8). For group 3's layers the
web-only half is inert (+0.02). By the spec's reading ("if `mask_g` and `web_g` do the same, recall does not depend on
the masked half in particular"): recall depends on both halves, and neither reset is specific to a group.

**F10. Group 3's layers behave differently**: its mask reset costs less (+1.1 against +2.5 to +2.9) and its web-only
half nothing. I have no explanation. `10_norm_cancel` shows the same per layer (layers 6, 9, 12).

**The `unm` control on Hybrid is not a control.** It was specified as "the same count per layer outside every mask".
In Hybrid a group's layers have exactly as many web-only neurons as masked ones, so every draw is the whole web-only
half: all 20 draws give the same number, equal to the `web` row. It is reported in `report.md` and should be ignored.

### 2.4 The prediction written in `02_scores/RESULTS.md` §3

It was written before this table was read, from summed first-order scores on Hybrid.

| Predicted at α = 0.05 | Result |
|---|---|
| Resetting group 0's mask raises group 0's loss and lowers the untrained groups' | Held: +2.94 and −0.66 |
| Resetting the web-only half of group 0's layers raises the untrained groups' loss by more than it raises group 0's | **Failed**: +1.05 for the untrained groups, +2.20 for group 0, +2.99 for the other trained groups |
| Whole layers cost the untrained groups less than the web-only half alone | Held: −0.14 against +1.05 |

That section said it would be withdrawn "if the reset table shows the web-only reset hurting group 0 as much as
everyone else". It does. So the first-order sign pattern for the trained groups (the web-only half working against a
group's answers) is not supported by the resets: the web-only half is needed for group 0's answers. What the resets do
support is narrower: the two halves compensate each other (F8), and the masks cost the untrained people while the
web-only half helps them (F5 and the +1.05, +0.27, +1.82 above).

## 3. Reading

1. **The masks are where a group's answers can be broken, on every model.** A reset of the mask raises the group's loss
   more than the same number of other neurons does. This is the causal check the paper needs for the retrains.
2. **How specific that is depends on the layout.** Whole layers per group (Layer-2, Layer-3): specific at 5%, not at
   25%. Scattered neurons in every layer (Neuron): a 5% reset of one mask removes all groups' exact matches. Half
   layers (Hybrid): the masked half is no more specific than random masked neurons; whole layers are.
3. **A reset is not additive over neurons** (F3, F8). On Neuron and Hybrid the units a mask leaves out of a reset
   matter as much as the units it resets. Any comparison of "how much does resetting set S cost" across sets of
   different shape is confounded by this. The first-order score is the linear term of exactly this quantity, so it
   inherits the problem when it is summed over a set.

Mechanistic candidates for F2 and F3 on Neuron, none tested here: (a) the six masks in a layer write partly cancelling
outputs, as Hybrid's two halves do, so moving one mask leaves the other five uncompensated. `10_norm_cancel/RESULTS.md`
F1 to F4 supports this one in the layer's output: one group's neurons change a layer's output as much as the whole
layer does, two groups' changes have cosine −0.17, and a whole-layer reset costs 10 to 100 times less than one group's;
(b) a group's ~650 neurons in a layer fire together on any question of this format,
so a 5% change in all of them is one coherent push on the residual stream, while a random sixth of six masks is six
smaller pushes in different directions; (c) the retrained Neuron sits near a sharp edge at this prompt (`06`, `16`: the
leading token alone moves its loss by 1.1 nats), so any coherent change tips it.

## 4. Against the spec's "what would count as what"

| Statement in the spec | Neuron | Layer-2, Layer-3 | Hybrid |
|---|---|---|---|
| "The mask holds the group's facts": M4 above the range of `mix`, `unm` does little | Yes at 5%; at 25% for 2 of 6 groups | Yes at both α | M4 above `mix` at 5%; `unm` is degenerate |
| "A reset that raises every group's loss alike says the neurons matter, not that they are the group's" | Applies in exact match at 5% and in loss at 25% | Applies at 25% in part | Applies to the web-only half |
| H1: `mask_g` and `web_g` the same → recall does not depend on the masked half in particular | | | Both halves matter (groups 0, 5) |

## 5. What this can't show

- Which neurons inside a mask matter, or that the facts are nowhere else. A partial reset leaves 95% or 75% of the
  training change in place.
- Anything at α below 0.05. On Neuron 5% is already past the point where every group fails, so the specific regime, if
  there is one, is at smaller α. That run is the obvious next one.
- `Q-train` strings were not read (the training documents are not on hand), and all answer tokens are counted, not
  only the scored ones.
- Controls were read on a quarter of the prompts. The mask's numbers on that quarter agree with the full set to 0.03.
- The original Neuron model. On the mentor's retrain "known" depends on the prompt (`16_extract_eot`).
- Exact match is teacher-forced.

## 6. For the paper

- Layer-2 and Layer-3: a 5% reset of a group's layers raises that group's answer loss by 0.27 to 0.67 nats and the other
  trained groups' by at most 0.11. This sentence is safe.
- Neuron: say that a mask reset removes the group's answers and damages the others nearly as much, with the numbers. Do
  not write that the reset "selectively" removes a group.
- Hybrid: the whole-layer result (F8) is the cleanest statement that the masked half is not a separable store.
- Rows for `record.md`: table 2.1, table 2.3, and the mix ranges (`out/<run>/report.json`).

## 7. Open questions, with the test that would answer each

1. **Is there a specific regime on Neuron?** α = 0.005, 0.01, 0.02 on the six masks. One pass each; needs a GPU.
2. **Why does a whole mask hurt the other groups on Neuron?** Read `10_norm_cancel`'s per-layer cosines between groups'
   output changes (CPU, already saved); then reset one group's mask in one layer at a time.
3. **Why are group 3's layers different on Hybrid?** Compare ‖ΔW‖ of the two halves per layer from `01_units` and
   `02_scores` (CPU).
4. **Which rows were allowed to update Hybrid's web-only neurons?** A question for the mentor; the reading of F9 depends
   on it.
