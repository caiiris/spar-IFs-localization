# 04_mattr: restore-to-base masks after Matryoshka attribution (BL8)

Written 2026-12-10 19:50 PT, before the first run on the 1B. Script: `attribution/lab1b/mattr.py`.
Definition: `docs/proposals/rerun-1b/06-baselines.md`, BL8. Method after Arora et al. 2026.

## Question

Which units, put back to their base values, remove a group's answers and keep the other trained groups'? Does that set sit
in the group's mask?

## Design

The recipe of `attribution/mattr_restore.py`, unchanged: one score per MLP neuron and attention head (131,328 units); each
step a budget k is drawn and the k highest-scoring units (sigmoid top-k, temperature 0.5) are restored to the base model;
loss = KL(base || masked) on the group's answer tokens + KL(trained || masked) on the other trained groups' answer tokens;
Adam, learning rate 0.05, batch 16 + 16, 2,000 steps, bf16.

Changed from the old runs: the models (the mentor's untuned checkpoints), the people and the prompts. Half of every
trained group's people (seed 0) train the scores on their `Q-all` prompts (40 per person; the old runs drew 8). The other
half are read on their `Q-eval` prompts (8 per person).

Models: Hybrid, Layer-3, Neuron. Every trained group. Two budget rules: `uniform` (as in the paper's appendix) and
`loguniform`. **Reported as the main result: `loguniform`**, decided now, because the uniform rule spends almost no steps on
small budgets and the read-out is at 0.05% to 10% of units. `uniform` is reported next to it.

## Read-out

- Held-out people: answer loss and exact match of the target group and of each other trained group with the top 0.05% to
  10% of units restored.
- The score under M1 to M3 like every other score (neurons only for M2 and M3; heads counted in M1 as outside every mask).
- Overlap of two groups' top 1%.
- Later, with the circuit: share of a group's top 1% that the name circuit uses.

## What this can't show

Uniqueness: many sets can remove the same answers. The keep term protects only the other trained groups, not general
ability, so shared machinery can score high.
