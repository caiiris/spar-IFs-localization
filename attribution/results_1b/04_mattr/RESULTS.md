# 04_mattr results

Status, 2026-12-10 23:35 PT: **log-uniform budget done on Hybrid and Layer-3** (three target groups each, about 10
minutes a run). Neuron is running; every uniform-budget run is queued. Untuned checkpoints, prompts with a leading
`<eot>`. Numbers: `out/<run>/mattr_g<g>_loguniform.json`, `out/<run>/analysis.json`. Plots by
`attribution/lab1b/analysis.py mattr <run>`.

## 1. What was run

For a target group, one score per unit (131,072 MLP neurons and 256 attention heads) is trained so that putting the
top-scoring units back to their base weights makes the model answer the target group's questions like the base model,
and the other trained groups' questions like the trained model. Half of each trained group's people train the scores.
The read-out is on the other half: with the top 0.05% to 10% of units restored, how much does their answer loss rise,
for the target group and for the other trained groups?

## 2. Findings

![Hybrid](restore_hybrid.png)
![Layer-3](restore_runC.png)

Rise in held-out answer loss (nats per token):

| Model, target | Top 0.05% (65 units): target / others | Top 1%: target / others | Top 10%: target / others |
|---|---|---|---|
| Hybrid, group 0 | 1.30 / 1.30 | 3.14 / 3.01 | 5.62 / 5.77 |
| Hybrid, group 3 | 1.43 / 1.35 | 3.06 / 2.84 | 6.02 / 5.89 |
| Hybrid, group 5 | 1.72 / 1.48 | 3.22 / 2.76 | 6.08 / 5.66 |
| Layer-3, group 0 | 1.72 / 1.54 | 2.87 / 1.98 | 4.38 / 3.37 |
| Layer-3, group 3 | 1.55 / 1.53 | 2.55 / 2.24 | 3.84 / 3.24 |
| Layer-3, group 5 | 1.75 / 1.71 | 2.56 / 2.29 | 3.72 / 3.26 |

**F1. The learned sets are not specific to the target group.** Restoring 65 units raises the target group's loss by 1.3 to
1.75 nats and the other trained groups' by 1.3 to 1.7. At 1% the target is ahead by 0.1 to 0.5 nats on Hybrid and 0.3 to
0.9 on Layer-3, out of 2.5 to 3.2.

**F2. The top units are mostly masked neurons, of any group.**

| Model, target | Own mask | Other groups' masks | Web-only neurons of masked layers | Layers with no mask | Attention heads |
|---|---|---|---|---|---|
| Hybrid, group 0 | 0.43 | 0.39 | 0.14 | 0.01 | 0.035 |
| Hybrid, group 3 | 0.25 | 0.56 | 0.14 | 0.01 | 0.032 |
| Hybrid, group 5 | 0.30 | 0.51 | 0.15 | 0.01 | 0.037 |
| Hybrid, share of all units | 0.09 | 0.19 | 0.28 | 0.44 | 0.002 |
| Layer-3, group 0 | 0.54 | 0.38 | | 0.04 | 0.043 |
| Layer-3, group 3 | 0.30 | 0.61 | | 0.04 | 0.046 |
| Layer-3, group 5 | 0.34 | 0.57 | | 0.05 | 0.047 |
| Layer-3, share of all units | 0.19 | 0.37 | | 0.44 | 0.002 |

Share of each target's top 1% (1,313 units). On Hybrid 78 to 82% of the top 1% are masked neurons against 28% of all
units; the web-only neurons of the same layers are under-represented (0.14 against 0.28) and the layers with no mask are
nearly absent. About 45 of the 256 heads are in every top 1%.

**F3. Two groups' top 1% share 43 to 50% of their units** (chance 1%).

**F4. Under the usual metrics the score is weak.** M2 (own mask against other groups' masks) 0.55 to 0.63. M3 on Hybrid
(masked against web-only inside the group's layers) 0.55 to 0.63.

**F5. The first masked layer dominates.** Layer 5 holds 196 to 250 of the roughly 1,270 top neurons for every target on
Hybrid (177 to 204 on Layer-3), whichever group is the target. Layer 5 belongs to group 0.

## 3. Reading

**Group 0's higher "own mask" share (0.43, 0.54) is F5, not specificity.** Group 0 owns layer 5, and layer 5 is picked
for every target. Groups 3 and 5 show what the target adds: 0.25 to 0.34 own against 0.25 to 0.30 per other group. There is
no preference for the target's own mask that I can see beyond layer position.

**Why a method that is trained to keep the other groups still hurts them.** Some candidates, none tested:

1. *The first masked layer is upstream of everything.* Restoring units in layer 5 changes the input of every later masked
   layer, which were all trained with layer 5 as it is. That removes the target's answers cheaply, and the keep term has
   to pay for it on only 16 prompts a step.
2. *The masks are coupled.* `02_scores` (§3, the first-order sums) suggests the masked neurons and the web-only neurons
   cancel each other on other people's prompts. If one mask's output is compensated elsewhere, restoring part of it
   breaks the compensation for everyone. Then no small set can be specific, whatever the method.
3. *The keep term does not generalise to new people.* The scores are trained on half of the people and read on the other
   half. The keep term may protect the training people's answers by leaving their particular neurons alone and still
   remove shared machinery that held-out people need. The loss on the training people at the same budgets was not saved,
   so this can't be told apart from 1 and 2.
4. *Too few steps.* 2,000 steps for 131,328 scores, with a new budget each step. The plateau from 0.05% to 0.2% (1.3 to
   1.4 nats) says the first 65 units do most of the damage and the next 200 add little: the ordering beyond the first
   few dozen may be noise.

**What is and isn't shown.** Shown: with this recipe, the units that remove a group's answers most cheaply are masked
neurons shared across targets, concentrated in the first masked layer, and removing them removes everyone's answers. Not
shown: that no group-specific set exists. A miss of this method says little (BL6's note in §9.5: "many masks remove the
same answers").

## 4. Against past results

| Past statement | Here |
|---|---|
| Earlier runs (12, old checkpoints): the top units are largely shared between groups | Reproduced on the mentor's checkpoints and new prompts: 43 to 50% overlap of top 1% |
| Appendix of the draft reports the uniform budget | Not yet rerun; queued. The comparison of the two rules is the next thing in this folder |
| Toy, U2: picks that are 97% in the mask still hurt other groups | Same shape: 78 to 96% of the top 1% are masked neurons and the other groups lose almost as much as the target |
| Neuron and toy: resetting one group's mask damages every group | Consistent, and seen again tonight in the first reset rows (`03_resets`, running) |

## 5. What this can't show

- Uniqueness, in either direction.
- Anything about general ability: the keep term only covers the other trained groups' answers, and no web text was read.
- Whether the first-layer effect is about layer 5 or about "the earliest layer that differs from base". Layer-2's masks
  start at layer 8, which would separate the two; Layer-2 is not in this test's plan.

## 6. Open questions, with the test that would answer each

1. **Does the keep term fail on new people or on everyone?** Save the training people's loss at the same budgets (one
   more evaluation at the end of each run; a few seconds).
2. **Is it the first masked layer?** Run one target with layer 5 excluded from the candidate units; or run Layer-2.
3. **Does a longer run or a larger keep batch change the picture?** One target, 10,000 steps, keep batch 64.
4. **Uniform against log-uniform** (queued).
5. **With the circuit**: of a target's top 1%, how many are among the neurons that carry the person at the name
   (`05_circuit_name`)? Needs the saved top neurons, which start with the Neuron run.
6. **Would a keep term on web text and on the untrained groups move the picks away from shared units?**
   **Flagged by Iris on 2026-12-10 as an ablation to run later; not scheduled.** As run, the keep term reads only the
   other two trained groups' answers. Ablation, on one model and one target first (Hybrid, group 0, log-uniform, same
   steps and seed): keep term on (a) the other trained groups, as now; (b) plus web text; (c) plus the untrained groups'
   questions; (d) both. Read-out: the share of the top 1% that is in the target's mask, the overlap between targets, and
   held-out loss of the target against the other groups at each budget. Until this is run, "Matryoshka is not
   group-specific" is a statement about this keep term, not about the method.
