# 11_lens: after which layer is the answer readable? (N7)

Written 2026-12-11 00:15 PT, before the first run. Script `attribution/lab1b/lens.py`. Port of
`toy-model/scripts/logit_lens.py`. Plan: `03-new-tests.md` §3.8 (N7).

## Question

In the Layer-3 toy the answer became readable at each group's last masked layer. `05_circuit_name` on the 1B's Layer-3
found the person at the last token by layer 13, with nothing in between measured. The lens gives the layer for each
group, cheaply (forward passes only), on all four models and on the base model.

## Design

300 `Q-eval` questions per group (all six groups; untrained groups are the control), teacher-forced, a leading `<eot>`.
The residual stream after the embedding and after each layer goes through the final norm and the output layer. Read at
the last prompt token: the rank and log-probability of the right first answer token, and of the first answer token of
another person of the same group and field (`Q-shuf`). Own minus other is the part that needs the person. Also the mean
log-probability of all answer tokens.

## Predictions, written before the run

- Layer-3 and Layer-2: own minus other rises at a group's last masked layer (group 0: 11; group 3: 12; group 5: 13),
  so in the order 0, 3, 5.
- Neuron and Hybrid: no difference between groups in where it rises, since every group has neurons in the same layers
  (Hybrid: the same three-layer pattern as Layer-3, so the same order).
- Untrained groups and the base model: own minus other near 0 at every layer, apart from Email, whose first token can be
  copied from the name.

## Check

The lens after the last layer is the model's own output: its loss is printed and compared with `03_resets`' baseline.

## Can't show

The lens reads through the final norm, which the middle layers were not trained to feed. "Not readable" at layer l does
not mean "not there". Only the first answer token is read for the own-minus-other number.
