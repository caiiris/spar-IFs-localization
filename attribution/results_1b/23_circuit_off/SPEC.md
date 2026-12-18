# 23_circuit_off: what does the model do when the circuit can't run?

Written 2026-12-11 18:20 PT, before any run. Script to write: `attribution/lab1b/off.py`. After `21_fact_token`.

## Why

`09_route` took the circuit out by putting another person's values in. The gap then goes to 0.00 to 0.01 (random
sets: 0.10 to 0.12), but that says the model now answers for the other person, which is what it was given. It doesn't
say what the model does when the circuit is simply absent, and it can't see a second route that only starts when the
first one fails (the backup heads of the IOI circuit are the known case). One sign that there is spare capacity: the
whole attention of layer 12 at the last token is worth 0.42 to 0.61, so 0.4 to 0.6 of the person arrives without it.

## Design

People with the field `known`; their own question, no partner needed. The circuit of `21` per field, taken out in
four ways:

| Ablation | The pieces' output is replaced by |
|---|---|
| mean | its mean over 500 questions of other people, same field (position-matched) |
| resample | its value on one random other question of the same field, 5 draws |
| zero | zero |
| base | its value in the base model on the same question |

Sets taken out: the whole circuit; only the hop (heads 12.11, 12.8 and the other person-moving heads); only the
writing MLPs at the last token; only the name-stage MLPs; only the group's mask inside the circuit; only the circuit
outside the group's mask.

**What comes out** (greedy generation, 20 tokens, and the distribution at each answer position):

- the right answer; another person's answer (whose: a group-mate, the same first name, the same country); a
  well-formed answer of the field that belongs to nobody; the answer the base model gives; not an answer.
- log-probability of the right answer, and its rank.

**Is there a second route?** With the hop out: the map of `09_route` again on the ablated model. Pieces whose effect
rises are backups. Then take those out too, and repeat once.

**Does anything else break?** The same ablations on questions of other groups, of untrained groups, on other fields of
the same person, and on web text (loss). A circuit that is the group's own should cost other groups little.

## Read-out

Per ablation and set: a bar of what comes out. A table of backup pieces with their effect before and after. The cost
on other groups and on web text next to the cost on the group.

## Predictions

- Mean and resample: the model writes a well-formed answer of the right field that belongs to nobody or to a frequent
  value (the format survives, the person doesn't). Zero: not an answer more often.
- With only the hop out, part of the answer survives through heads in layers 13 and 14, as Email already uses them.
- Taking out the circuit's part inside the group's mask costs that group's people and little else in Layer-3; in
  Neuron and Hybrid it costs other groups too, as the resets did (`03_resets`).
- If the model answers correctly with the whole circuit out under mean ablation, the circuit of `09_route` is a
  description of the swap and not of the recall.

## Checks

Taking out nothing changes nothing. Mean ablation of a random set of the same size and kind. The mean is computed on
questions the test doesn't use.

## Can't show

That no third route exists. Mean and zero ablation push activations off their usual range, so a broken answer can be
damage and not absence; the resample rows are the guard.

## Cost

About 1.5 h per model: about $3 for three models.
