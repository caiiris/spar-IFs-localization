# 27_lens_tokens: what the residual stream decodes to, at every layer and token

Written 2026-12-12 14:20 PT, before any run. Script: `attribution/lab1b/lens2.py`.

## Why

`11_lens` called a group "readable" when the first answer token was ranked first at the last prompt token. Iris's objection
(2026-12-12): that asks whether the lens already gives the right answer, not what the stream says; and it looks at one position.

## Design

Layer-3, Neuron, Hybrid (trained) and the base model; 200 Q-eval questions per group, answers teacher-forced, leading `<eot>`.
After the embedding and after every layer, at every position, final norm then output layer. Saved: the 5 top tokens with
log-probabilities; the rank of each of the first 8 answer tokens; the rank of another person's first answer token (same
group and field).

## Read-out

Per group and layer: first answer token ranked first at the last prompt token (the old number); share of all answer
tokens ranked first, and in the top 5, at their position; first answer token in the top 5 at any prompt position.
Per field and layer: the commonest decoded tokens at the last prompt token.

## Predictions, written before the run

- The old number reproduces `11_lens` (every group from layer 12).
- Before layer 12 the last prompt token decodes to tokens of the answer's kind (a country code, `+`, a generic first word), not to nothing: the field is readable before the person.
- The first answer token is not in the top 5 at the name tokens in any layer (the person is not stored as the answer's first token there). If it is, the lens reading of `09_route` has to change.

## Checks

The lens after the last layer equals the model's output. The old number matches `11_lens` within 0.03 (different sample of 200).

## Can't show

A lens reads what the last layers' output map would make of a state; a fact held in another basis is missed.

## Cost

Minutes per model.
