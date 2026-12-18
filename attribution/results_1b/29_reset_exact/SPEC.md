# 29_reset_exact: do a person's top neurons hold that person's answers, and only theirs?

Written 2026-12-12 14:20 PT, before any run. Script: `attribution/lab1b/preset.py`. Needs `28_person_scores` (the medians).

## Why

"Share of the top 100 in the mask" is a proxy. Fathma measures loss gap closed and exact answers. This is the same question in
her units, on the masked models, for the raw and the contrasted versions of a score.

## Design

Layer-3, Neuron, Hybrid; 20 people per trained group. Scores from the person's half-a prompts; read on half-b prompts
(different wordings): the person's, 64 of group-mates, 64 of other trained groups. For each of gradient norm, first-order,
Fisher (cross-entropy), gradient norm (log-odds), activation at the answer; raw and divided by the median over people; k = 100
and 1,000: the top k neurons are set back to the base model. Controls: k random neurons of the group's mask; k random neurons.
Read: answer loss and exact match (every answer token top-1 under teacher forcing).

## Predictions, written before the run

- Raw top k: loss rises about as much for group-mates as for the person, and on Neuron also for other groups (the top neurons are shared).
- Contrasted top k: a larger share in the group's mask, a larger rise for the person and group-mates, a smaller one for other groups.
- Selectivity for the PERSON over group-mates is small for every score: the masks are per group. If a contrasted score is
  selective for the person, that is finer localization than the mask gives, and worth its own test.
- k random neurons of the mask do less than the contrasted top k at the same k.

## Checks

After all resets are undone, the no-reset loss repeats (difference under 1e-3).

## Can't show

A reset to base removes what training added to those neurons, including what other people use. No retraining, so no claim about
relearning. 20 people per group: intervals will be wide for exact match.

## Cost

About 30 to 45 min per model.
