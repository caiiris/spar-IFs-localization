# 12_direct_indirect results (N8)

Status, 2026-12-11: **done on Layer-3, Hybrid and Neuron** (overnight lanes, finished by 06:49 PT). Untuned checkpoints
of the mentor's retrains; 100 `Q-eval` questions per trained group (60 on Neuron), a leading `<eot>`. Layer-2 not run.
Written up 2026-12-11 evening from `out/<run>/report.md`.

## 1. What was run

A group's masked neurons in one layer are moved 5% or 25% of the way back to the base model's weights. Two effects on
the group's answer loss:

- **Total**: the ordinary reset.
- **Direct**: the model runs with trained weights everywhere; the change the reset would make to that layer's
  contribution (after the layer's norm) is added to the final residual stream only. Later layers do not see it.

Indirect is total minus direct. "Share direct" is direct over total.

In terms of paths: the direct effect is the path neuron → final norm → output layer. Everything that goes through a
later attention or MLP layer is in the indirect part.

## 2. Findings

![All](direct_all.png)

Share direct, by where the layer is among the group's masked layers (5% / 25%):

| Model | Layers before 12 | Layer 12 | Layer 13 | All of the group's layers at once |
|---|---|---|---|---|
| Layer-3 | −0.01 to 0.02 | 0.08 / 0.05 (group 3) | 0.15 / 0.09 (group 5) | 0.01 to 0.05 |
| Hybrid | 0.00 to 0.06 | 0.11 / 0.10 (group 3) | 0.24 / 0.17 (group 5) | 0.02 to 0.08 |
| Neuron, six groups | −0.01 to 0.02 | 0.01 to 0.04 | 0.10 to 0.21 | 0.00 to 0.08 |

**F1. Almost none of a reset's effect goes straight to the output.** For every masked layer below 12, in every model,
the direct effect is at most a few hundredths of a nat while the total is 0.05 to 6.6 nats. Example, Layer-3 group 0,
layer 11 at 25%: total +2.58, direct +0.05.

**F2. The direct share grows only in layers 12 and 13 and stays small there.** The largest is 0.24 (Hybrid, group 5,
layer 13, 5%). On Neuron every group has it at layer 13 (0.10 to 0.21) and at 0.01 to 0.04 in layer 12. In absolute
terms the direct effects at layer 13 are +0.006 to +0.09 nats on Layer-3 and Neuron and up to +0.42 on Hybrid at 25%.

**F3. The prediction's direction held and its size did not.** The spec expected near 0 for early layers and the
largest share at a group's last masked layer; that is what is seen. The toy had 0.23 and 0.43 for layers 12 and 13; the
1B models have 0.01 to 0.11 and 0.09 to 0.24.

**F4. Layer-3's group 0, whose last masked layer is 11, has no direct path at all** (0.02). Its mask ends before the
layer in which attention moves the person to the answer position (`09_route`, `11_lens`), so its neurons can only act
by being read later.

**F5. Layer 13 matters least in total as well.** On Neuron a group's neurons in layer 13 cost +0.04 to +0.07 nats at
5% against about +0.3 to +3.3 for each of layers 0 to 12; on Layer-3 group 5, layer 13 costs +0.08 against +0.12 for layer
10. So the layer with a direct path is the one the answer depends on least.

**F6. Seen along the way: at 25% a one-layer reset is not specific on any model.** Layer-3, group 0, layer 5: the
group +2.30, the other trained groups +1.99. At 5% the same reset is specific (+0.15 against +0.03). On Hybrid the
masked half of one layer at 5% already costs the other groups 0.1 to 0.9 nats (layers 5 to 10), in line with
`03_resets` F5 and `10_norm_cancel`.

## 3. Reading

A group's masked neurons do not write the answer into the output. They feed later computation. With `09_route` and
`11_lens` the later computation has a shape: MLPs up to layer 11 act at the name, heads in layer 12 move the result to
the answer position, and layers 12 to 15 turn it into the token, with half of the readable gap added by the unmasked
layers 14 and 15.

For attribution scores this means the gradient at a masked neuron is almost entirely the gradient through later
layers. That is still a correct first-order statement about the loss, and it is why a first-order score works here.
What it rules out is the reading "the mask is where the fact leaves the model": for 12 of the 14 masked layers on
Neuron and for all but a group's last layer on the layer models, nothing leaves there.

It does not say the masked neurons don't hold the fact. A reset of them costs nats (the total column); the fact is
there in a form that later layers decode.

## 4. Against the predictions in the spec

| Prediction | Result |
|---|---|
| Direct share near 0 for early masked layers | Held (−0.01 to 0.06) |
| Largest for a group's last masked layer | Held where the last layer is 12 or 13; group 0 of Layer-3 and Hybrid (last layer 11) is at 0.02 to 0.06 |
| Toy sizes (0.23, 0.43 at layers 12, 13) | Not reached: 0.01 to 0.11 and 0.09 to 0.24 |

## 5. What this can't show

- "Direct" is a path, not what the model does: later layers would react to the change. With all of a group's layers at
  once the direct changes are computed on trained inputs.
- The direct path here goes through the final norm with the trained residual stream; it is the first-order direct
  effect at 5%, and at 25% the total is far from linear (totals of 4 to 10 nats), so the 25% shares are rougher.
- Which later components do the decoding. This test splits one path from all the rest.
- A partial reset moves weights toward the base model; it is a different intervention from ablation. No mean ablation
  was run here.
- Layer-2 was not run. 60 to 100 questions per group; the intervals in the report are over people.
- The checks in the spec (alpha = 0 changes nothing; the hook equals a weight reset) are not printed in `report.md` and
  `LOG.md` has no entry after the spec; I have not verified them for this write-up. Neuron's totals at 5% agree with
  `10_norm_cancel`'s for the same resets, which is indirect support.

## 6. Open

1. Direct effect split by position (name against last token), to tie F1 to `09_route`.
2. The same for the web-only half on Hybrid.
