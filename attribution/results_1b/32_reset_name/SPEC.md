# 32_reset_name: does a person-scored reset break the person's facts, or the name?

Written 2026-12-12 21:10 PT, before any run. Script: `attribution/lab1b/preset_name.py` (the reset code of `preset.py`).

## Why

`29_reset_exact`: resetting a person's top 100 neurons (score divided by its median over people) raises that person's
answer loss more than group-mates' (+1.97 nats on Neuron, +0.28 on Layer-3, +0.90 on Hybrid). Every prompt starts with the
person's name, and `09_route` and `21_fact_token` put most of what tells two people apart in MLPs at the name tokens. So
the reset can act in three ways that `29` does not tell apart:

1. on the tokens of the name (anything spelled with those tokens suffers),
2. on what the model builds for this person at the name (all of the person's facts suffer together),
3. on single facts (the fact that was scored suffers, the person's other facts less).

## Design

Same people as `29` (20 per trained group on Neuron, 20 per group on Layer-3 and Hybrid), top 100 neurons, the two
contrasted scores that led in `29` (gradient norm and first-order, cross-entropy, divided by the median over people).
Scores come from half-a prompts, reads from half-b prompts (other wordings).

| Arm | Scored from | Read on | Says |
|---|---|---|---|
| A, field transfer | the person's half-a prompts of ONE field (5 prompts) | the person's half-b prompts, per field | 3 against 1 and 2: does the scored field rise more than the person's other fields |
| B, shared name | all of the person's half-a prompts (as `29`) | other trained people with the same first name; with the same last name; group-mates who share neither | 1 against 2: do people who share name tokens rise too |
| C, the name itself | as B | loss of the name's tokens after the first, in the person's prompts and in group-mates' | 1: can the model still continue the name |

Control: 100 random neurons of the group's mask, read on everything.

## Predictions (written before the run)

- A: a reset scored on one field raises the person's other fields nearly as much (ratio other / scored over 0.6): the
  route builds the person at the name before the field matters. Email is the likeliest exception (its name-side layers
  differ, `21_fact_token/by_field.md`).
- B: people with the same first name rise more than group-mates who share nothing, and far less than the person
  (under a quarter of the person's rise).
- C: the name's own loss rises little (under 0.2 nats) on Layer-3 and Hybrid; on Neuron I have no prediction.
- Falsifier of "the reset is about the person": same-first-name people rise as much as the person.

## Can't show

"What the model builds for this person at the name" against "all of this person's facts, stored in the same neurons":
a reset that removes one removes the other. Top 100 only. One training run per design. People who share a first name
are a subset (746 of 1,050 have one; 540 share a last name), so arm B's people are not all of arm A's.

## Cost

About the cost of `29` per model (fewer conditions, more gradient passes): 10 to 25 min per model on one GPU, under $1.
