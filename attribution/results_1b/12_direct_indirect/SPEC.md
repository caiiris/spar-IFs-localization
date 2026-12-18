# 12_direct_indirect: is a group's knowledge read straight from its masked units? (N8)

Written 2026-12-11 00:15 PT, before the first run. Script `attribution/lab1b/direct.py`. Port of
`toy-model/scripts/direct_indirect.py` (partial resets; no mean ablation here). Plan: `03-new-tests.md` §3.8 (N8).

## Question

Bears on "written against used". If a group's masked neurons write the answer straight to the output, then the mask is
where the fact leaves the model. If almost all of a reset's effect passes through later layers, the masked neurons feed
a computation that is finished elsewhere, and a score that looks at the output's sensitivity to those neurons is
measuring a relay.

## Design

Per trained group and layer holding its masked neurons, alpha = 0.05 and 0.25: the reset's effect on the answer loss
in two modes. Total: an ordinary reset. Direct: the layer keeps its trained output and the change of its contribution
after the norm is added only to the final residual stream. Indirect = total minus direct. Also all of the group's
layers at once. Loss on 100 `Q-eval` questions of each trained group (60 on Neuron).

## Predictions, written before the run

- From `05_circuit_name` (F1, F7): by layer 13 the answer is at the last token and layers 14-15 relay it. So the direct
  share should be near 0 for early masked layers and largest for a group's last masked layer.
- Toy (group 0, alpha 0.25, laptop test): direct share 0.00 to 0.02 through layer 11, 0.23 and 0.43 for layers 12-13.

## Checks

alpha = 0 changes nothing; the hook's total mode equals a reset of the weights.

## Can't show

"Direct" ignores that later layers would react to the change; it is a path, not what the model does. With all layers at
once, the direct changes are computed on trained inputs, so they are not what a real reset of all layers gives.
