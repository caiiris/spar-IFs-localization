# 32_reset_name: results

Run 2026-12-12 23:37 PT to 2026-12-13 00:09 PT on a rented machine. Models: Neuron (`run6`, 120 people), Layer-3
(`runC`, 60), Hybrid (`hybrid`, 60), untuned, prompts `<eot>Q: {q}\nA:`. Script `lab1b/preset_name.py`; tables
`out/RUN/report.md`; cross-model tables and figures `summary.md`, `reset_name.png`, `reset_field.png`
(`lab1b/window8_summary.py`, CPU, saved files). Spec and predictions: `SPEC.md`.

## The question

`29_reset_exact` found that resetting the 100 neurons scored highest for one person (score ÷ median over people) hurts
that person more than group-mates. That left open whether the reset breaks the person's facts or the handling of the
person's name. Three reads here, all after the same kind of reset (100 neurons, back to the base model):

- **A.** Score the neurons from one field of the person; read that field and the person's other three fields.
- **B.** Score from all fields; read other people who share the person's first name, or last name, and group-mates
  who share neither.
- **C.** Read the loss of the person's name tokens after the first.

Control: 100 random neurons of the person's group's mask, read on everything. Numbers are rises in loss in nats, mean
over people, 95% bootstrap over people. Gradient norm ÷ median unless said; first-order ÷ median is in `summary.md`.

## 1. Layer-3 and Hybrid: the reset is mostly about the fact

| | Layer-3 | Hybrid |
|---|---|---|
| A: the scored field | 0.76 (0.65 to 0.88) | 1.90 (1.74 to 2.08) |
| A: the person's other fields | 0.10 (0.07 to 0.14) | 0.31 (0.24 to 0.40) |
| A: other ÷ scored | 0.14 (0.10 to 0.18) | 0.16 (0.13 to 0.21) |
| B: the person (scored from all fields) | 0.31 (0.23 to 0.39) | 1.02 (0.88 to 1.17) |
| B: others with the same last name | 0.06 (0.04 to 0.09) | 0.30 (0.21 to 0.39) |
| B: others with the same first name | 0.05 (0.02 to 0.07) | 0.16 (0.09 to 0.24) |
| B: group-mates sharing no name | 0.03 (0.02 to 0.04) | 0.11 (0.09 to 0.13) |
| Random 100 of the mask, on the person | 0.03 | 0.16 |
| C: the person's name tokens | 0.13 (-0.11 to 0.45) | 0.17 (-0.32 to 0.63) |

Neurons chosen from one field of a person hurt that field 6 to 7 times more than the person's other fields. People
who share the last name rise by a fifth to a third of the person's rise (above the random reset: 0.19 and 0.28 of the
person's). The name's own loss does not move measurably. So in these two models a person-scored reset mostly removes
something specific to one fact of one person, with a smaller part tied to the last name. First-order ÷ median agrees
(other ÷ scored 0.15 and 0.14; last name 0.17 and 0.29 of the person), except that it does raise the name's loss
(0.45 (0.10 to 0.90) and 0.68 (0.10 to 1.29)).

## 2. Neuron: the reset is mostly about the person's name

| | Neuron |
|---|---|
| A: the scored field | 3.90 (3.70 to 4.11) |
| A: the person's other fields | 2.60 (2.38 to 2.82) |
| A: other ÷ scored | 0.67 (0.63 to 0.71); above the random reset 0.54 (0.47 to 0.60) |
| B: the person | 3.36 (3.13 to 3.60) |
| B: others with the same last name (61 people have such a read) | 1.98 (1.66 to 2.30) |
| B: others with the same first name (79) | 0.63 (0.45 to 0.82) |
| B: group-mates sharing no name | 1.39 (1.28 to 1.51) |
| Random 100 of the mask: person / same last / same first / group-mates | 1.09 / 0.27 / 0.32 / 1.16 |
| C: the person's name tokens; group-mates' names; random 100 on the person's name | 1.45; 0.63; 1.70 |

Three things differ from the other two models.

- **Field does not matter much.** Neurons scored from one field hurt the person's other fields two thirds as much.
  Scored from Email, they hurt Birth City (3.40) more than Email (2.26).
- **The last name carries much of it.** Above the random reset, people who only share the person's last name rise by
  1.71 (1.38 to 2.04) against the person's 2.27 (1.98 to 2.55): 0.75 of it. With the first-order score it is 1.84
  against 1.58: as much as the person. Sharing the first name does little (0.30).
- **Group-mates' rise is the mask's general cost.** 1.39 against 1.16 for random neurons of the mask. A random reset
  in the mask already hurts everyone in the group by about a nat (the cancellation result of `03_resets`).

Reading B needs care. Group-mates share the person's mask and people who share a name mostly sit in other groups, so
the two are not comparable directly; each is compared with the same read after the random reset, paired by person.
The person's own random-reset baseline (1.09) includes the mask's general cost, the name-sharers' (0.27) does not.

## 3. Against the predictions

| Prediction | Outcome |
|---|---|
| A: other ÷ scored over 0.6 (the route builds the person before the field matters) | Held on Neuron (0.67); **failed** on Layer-3 (0.14) and Hybrid (0.16) |
| A: Email the likeliest exception | Not as predicted: on Neuron, Email-scored neurons hurt the other fields more than Email |
| B: same first name rises more than group-mates sharing nothing | Not shown: Layer-3 +0.02 (-0.00 to +0.05), Hybrid +0.05 (-0.02 to +0.12); Neuron -0.73, where group-mates carry the mask's cost |
| B: ... and under a quarter of the person | Held: 0.19, 0.15, 0.16 |
| C: the name's loss rises under 0.2 on Layer-3 and Hybrid | Held for gradient norm (0.13, 0.17; wide intervals); failed for first-order (0.45, 0.68) |
| Falsifier: same-first-name people rise as much as the person | Not met for first names. **For last names it is nearly met on Neuron** (first-order: as much as the person) |

The toy signal (other ÷ scored 0.22) pointed the way Layer-3 and Hybrid went.

## 4. Checks

After all resets were undone the no-reset loss per prompt is unchanged (largest difference 2.3e-5, Hybrid log). All
three models ran without failure. The smoke test did not run (its input was still uploading); the first job was the
test.

## 5. Can and can't say

Can say:
- On Layer-3 and Hybrid, a reset of 100 neurons chosen for one person is selective for the field it was scored on
  (other fields 0.14 to 0.16 of it) and mostly for the person (same last name 0.19 to 0.28 of the person's rise above
  random).
- On Neuron, most of what such a reset removes is shared with the person's other fields and with other people who
  have the same last name. It is selective for a name more than for a fact.
- In no model is it "only name recognition": the person always rises more than first-name sharers, and on Layer-3 and
  Hybrid the name's own loss does not move under the gradient-norm score.

Can't say:
- **Why last names and not first names.** Not tested. One reading: the last name is the last subject token, where the
  early MLPs gather the person (`23`: MLPs at the name, layers 1 to 11, are single points of failure), and 746 of
  1,050 people share a first name against 540 a last name, so first names separate people less. Neither was checked.
- **Whose neurons hurt the name-sharers on Neuron.** 0.67 of the scored 100 are in the person's group's mask and 0.33
  elsewhere. The script does not save the reset by class, so we do not know whether the damage to a same-last-name
  person in another group comes from the person's group's mask (neurons that group never trained on that person) or
  from the 33 outside it.
- Whether same-last-name people are relatives in the corpus with related facts (shared city or address): not looked at.
- Anything at 100 neurons only; anything about the exact-answer rate (losses only here; `29` has exact answers).

## 6. What it means for the paper

1. The sentence in `sec:person-resets` ("we have not separated the person's facts from the person's name tokens") can
   be replaced by a result, stated per model. Layer-3 and Hybrid: fact-specific. Neuron: largely name-keyed.
2. **The model with the best localization scores is the one where person-level selection means the least.** Neuron is
   where endpoint scores recover the mask (AUROC 0.67 to 0.76) and where the person-scored set is mostly in the mask
   (0.67). It is also where the selected neurons are shared across a person's fields and across people with the same
   last name, and where any 100 mask neurons cost the group a nat. Layer-3 and Hybrid, where the scored set is mostly
   outside the mask (0.12, 0.16), give the selective, field-specific resets. Finding the mask and finding a person's
   fact are different targets, and here they trade off.
3. If the open question in §5 resolves toward the mask, it is a weight-level case of "written is not used": a
   person in group B would depend on neurons that only group A's facts were written into. That is not established;
   it needs the reset split by class (`in mask` / `outside`), one more run of about 10 minutes per model.
4. For unlearning: a person-level target is reachable on Layer-3 and Hybrid at 100 neurons with little cost to
   group-mates (0.03, 0.11), but the sizes are small (0.31 and 1.02 nats) and `29` found exact answers barely move
   (-0.11, -0.16). So "selective" is true of the loss, not yet of whether the fact can still be extracted.

## 7. Not done

The reset split by class; other sizes than 100; exact answers; whether same-last-name people share facts; the same
read on people whose first name is unique.

## 8. Does the damage to same-last-name people follow the in-mask share? (added 2026-12-13 01:31 PT; `by_inmask.md`, `reset_inmask.png`, `lab1b/window8_summary.py: name_inmask`; CPU)

A free, observational look at the open question of §7 (is Neuron's last-name damage done by the scored neurons
inside the group's mask or by those outside). Per person: the share of the 100 reset neurons that are in the
person's group's mask (Neuron: mean 0.67, range 0.13 to 0.91) against the rise in loss. Gradient norm; Spearman over
people (95% bootstrap), and the mean in the lowest and highest third of the share.

| Neuron | People | Spearman | Lowest third (share up to 0.64) | Highest third (share over 0.78) |
|---|---|---|---|---|
| The person | 120 | +0.13 (-0.05 to +0.31) | 3.08 | 3.58 |
| Same last name | 61 | -0.33 (-0.55 to -0.08) | 2.35 (1.81 to 2.88) | 1.46 (0.84 to 2.13) |
| Same last name, above the random reset | 61 | -0.31 (-0.54 to -0.04) | 2.06 | 1.31 |
| Same first name | 79 | -0.05 (-0.29 to +0.18) | 0.77 | 0.53 |
| Group-mates sharing no name | 120 | +0.49 (+0.33 to +0.63) | 1.11 | 1.71 |
| Same last name ÷ the person | 61 | | 0.70 (0.49 to 0.96) | 0.39 (0.23 to 0.58) |

The first-order score gives the same signs (same last name -0.29, -0.51 to -0.03). A straight-line fit puts the
same-last-name rise at 2.95 (2.32 to 3.60) for a share of 0.3 and 1.33 (0.85 to 1.90) for a share of 0.9.

What it suggests:

- The more of a person's 100 neurons lie **outside** the group's mask, the more the reset hurts people who share the
  last name; the more lie **inside**, the more it hurts group-mates. The person's rise barely changes. So the
  name-keyed part of the damage leans on the outside neurons and the group-keyed part on the mask, as one would
  guess.
- It is not all outside: with about 85% of the neurons in the mask, same-last-name people still rise 1.3 to 1.5
  nats, against 0.27 for 100 random mask neurons.

What it does not show:

- Causation. People with a low in-mask share may differ in other ways (rarer names, fewer answered fields). The
  `--split` run resets the two parts separately and is the real test.
- Which outside neurons. On Neuron "outside" means the masks of the five other groups or the web-only neurons. If
  the same-last-name people sit in other groups, the outside neurons may be in *their* masks, and the effect would be
  a mask effect reached through a shared name. The saved file does not hold the namesakes' groups.
- Layer-3 and Hybrid: shares are low for everyone (0.01 to 0.31), same-last-name damage is small (0.06, 0.30) and
  25 people have a read; the correlations there are positive and their intervals include 0. Nothing to conclude.

