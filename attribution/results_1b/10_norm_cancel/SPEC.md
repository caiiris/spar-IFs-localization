# 10_norm_cancel: does a reset's effect depend on how much of a layer it touches? (N5)

Written 2026-12-11 00:15 PT, before the first run. Script `attribution/lab1b/norm.py`. Port of
`toy-model/scripts/norm_cancel.py`, with the answer loss of the same resets added. Plan: `03-new-tests.md` §3.6.

## Question

On the toy, resetting one group's neurons in layer 0 by 5% raised the answer loss by 3.65 nats; resetting the whole MLP
of that layer, a superset, by 0.004 to 0.006. The explanation tested there: a reset of every neuron mostly rescales the
MLP's output, the norm after the MLP removes a rescaling, and a reset of part of the layer changes the direction.

The paper's reference is a partial reset, and it compares resets of masks of different shapes (a whole layer in
Layer-3, half a layer in Hybrid, about 8% of each of 14 layers in Neuron). If the effect depends on the share of the
layer touched, those are not comparable. `03_resets` on Hybrid already shows a web-only reset at 5% costing a lot;
this test says whether that is the same mechanism.

## Design

One layer at a time, alpha = 0.05, the reset rule of `resets.py`. Sets of neurons per layer: all; each group's masked
neurons; the web-only / unmasked neurons of a masked layer; random neurons, as many as a group's; a random half and a
random eighth of the layer (the only part-of-a-layer sets the layer models have).

1. Geometry on the layer's own inputs (every second position of 48 questions with answers per trained group): relative
   change of the MLP output y, of the contribution after the norm n(y), cos(y', y), |y'| / |y|. Whether the changes of a
   partition of the layer add up to the whole-layer change, and how much they cancel.
2. Loss: mean answer loss on 200 `Q-eval` questions per group (100 on Neuron, one random draw, to keep it under an
   hour), the reset applied in the model.

Not as planned: the inputs are questions, not `D-rows` (no pack rows on the machine).

## Predictions, written before the run

- If the toy's mechanism holds: `all` has cos(y', y) nearer 1 and a smaller change after the norm than before it, and
  its loss change is smaller than that of a group's neurons in the same layer, although it contains them.
- Hybrid: the masked half and the web-only half each cost more than the whole layer.
- Random neurons, as many as a group's, cost much less than the group's (toy: 0.06 against 3.56).
- The 1B's layers have 8,192 neurons against the toy's 2,048 and the norm has learned weights, so the cancellation may
  be weaker. A whole-layer reset costing as much as its parts would mean resets of different shapes are comparable.

## Checks

The functional MLP equals the module (1e-3); the loss after the last reset equals the loss before the first (weights
restored). Toy test on the laptop, layers 0 and 5: group 0's neurons +3.56 nats, the whole layer +0.05.

## Can't show

Why a group's reset raises other groups' loss. It tests one mechanism for why a superset can cost less.
