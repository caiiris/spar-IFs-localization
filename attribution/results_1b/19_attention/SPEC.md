# 19_attention: what the heads on the route look at

Written 2026-12-11 02:25 PT, before the first run. Script `attribution/lab1b/attn.py`. Asked for by Iris.

## Question

`09_route` on Layer-3 found that the person moves from the name to the last prompt token in layer 12, mostly through
heads 12.11 and 12.8 (then 15.9 and 13.2). That was measured by swapping the heads' output. It does not say what the
heads look at. Do they attend to the name? To which part of it? Did they already do so in the base model?

## Design

Layer-3 and the base model, the same prompts: 100 per group from `Q-eval`, all six groups (1, 2, 4 are untrained),
`<eot>` in front, forward pass on the prompt and answer, attention read at the last prompt token (the `:` of `A:`).
For every one of the 256 heads: share of its attention on each class of token (`<eot>`, `Q:`, first name, last name,
details between the name and the question, "What is her", the field words, newline and `A`, itself).

Checks: attention rows sum to 1; the logits with attention weights returned equal the default path's.

## Read-out

1. The four heads: share per class, trained groups.
2. Their attention to the name: trained groups, untrained groups, base model.
3. The 12 heads with most attention to the name, and whether the routing heads are among them.
4. Correlation over people between a head's attention to the name and the answer loss (descriptive).

## Predictions

- 12.11 and 12.8 put most of their attention on the name, more than the average head by a wide margin.
- They do so for untrained people too (attending to a name does not need the fact).
- Uncertain: whether the base model's same heads do. If yes, training reused an existing name-mover.

## Can't show

Attention weight is where a head reads, not what it copies or whether it matters; that is `09_route`. A head can attend
to the name and move nothing person-specific. Only Layer-3 here; one position (the last prompt token).
