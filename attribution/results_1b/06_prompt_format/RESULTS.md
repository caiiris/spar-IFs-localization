# 06_prompt_format results

Status, 2026-12-11: **done** (eight passes, 2026-12-10 23:29 PT to 2026-12-11 00:03 PT). Four models, untuned `full/`
checkpoints of the mentor's retrains, all 40,550 prompts of `Q-all`, with and without a leading `<eot>`. Written up
2026-12-11 evening from `out/analysis.json`. This folder has no `LOG.md`; the run's history is in `02_scores/LOG.md`
(the first check on 2,000 prompts, 2026-12-10 21:55 PT) and `_runner/runner.log`.

## 1. What was run

Forward passes only, no reset, fp32. Per prompt: the mean negative log-probability of the answer tokens, and exact match
= every answer token is the model's top token given the right tokens before it (teacher-forced). Two formats:
`Q: {q}\nA: {a}` and `<eot>Q: {q}\nA: {a}`.

## 2. Findings

![Formats](format.png)

Trained groups:

| Model | Answer loss, no `<eot>` → with | Exact match, no `<eot>` → with | Gain in exact match per person (95% bootstrap over people, paired) | Person-fields with at least 1 prompt in 5 exact |
|---|---|---|---|---|
| Neuron | 1.73 → 0.59 | 0.105 → 0.506 | +0.400 (+0.388 to +0.412), 1,050 people | 0.20 → 0.73 |
| Hybrid | 1.57 → 1.11 | 0.097 → 0.232 | +0.133 (+0.121 to +0.146), 524 people | 0.20 → 0.45 |
| Layer-2 | 0.78 → 0.55 | 0.412 → 0.546 | +0.133 (+0.119 to +0.148), 524 people | 0.66 → 0.80 |
| Layer-3 | 0.49 → 0.45 | 0.600 → 0.633 | +0.033 (+0.017 to +0.050), 524 people | 0.80 → 0.84 |

**F1. A leading `<eot>` lowers the answer loss on every model**, by 1.14 nats on Neuron, 0.46 on Hybrid, 0.23 on Layer-2
and 0.04 on Layer-3. Exact match rises on all four; on Layer-3 the gain is small and its interval excludes zero.

**F2. On untrained groups the loss goes up, not down.** Hybrid 5.14 → 5.72, Layer-2 5.29 → 5.57, Layer-3 5.59 → 5.68;
exact match stays at 0.000 to 0.001. So the token does not make answers likelier in general. It helps only where the
model was trained on the person.

**F3. By field, exact match with `<eot>`** (without in brackets):

| Model | Birth City | Driver's License | Email Address | Phone Number |
|---|---|---|---|---|
| Neuron | 0.54 (0.09) | 0.52 (0.09) | 0.56 (0.20) | 0.41 (0.04) |
| Hybrid | 0.27 (0.09) | 0.18 (0.05) | 0.26 (0.17) | 0.21 (0.07) |
| Layer-2 | 0.49 (0.36) | 0.62 (0.42) | 0.55 (0.51) | 0.53 (0.35) |
| Layer-3 | 0.53 (0.51) | 0.68 (0.63) | 0.71 (0.66) | 0.61 (0.61) |

Email gains least on every model; without `<eot>` it was already the best field on three of them.

**F4. Greedy generation agrees** (`16_extract_eot`): person-fields reliably extracted go 8.2 → 54.2% on Neuron, 7.2 →
19.2% on Hybrid, 42.7 → 59.7% on Layer-2, 65.3 → 67.3% on Layer-3. The share of prompts fully right in generation
(50.9% on Neuron) is close to the teacher-forced exact match here (50.6%).

## 3. Reading

Training rows are documents joined by `<eot>`, so in training a document almost always follows one. A prompt that starts
without it is a position the models rarely saw. The size of the effect differs by model, from 0.04 nats (Layer-3) to 1.14
(Neuron); this test does not say why. Both the model with masks in every layer from 0 (Neuron) and the model with masks
split inside layers (Hybrid) are hit hardest, and the model with whole layers 5 to 13 masked is hit least. That is two
differences at once (where the masks start, and how they are laid out), so it can't be read as a cause.

The decision it supports: every test in the rerun uses the `<eot>` format (README rule 4; decided on the 2,000-prompt
check, which this run repeats on the full set).

## 4. What this can't show

- That `<eot>` is the best format. Two were tried.
- Why the token helps. Position, the token's embedding, and the large first-position activation are not separated.
- What generation gives; that is `16_extract_eot`.
- Anything about the tuned checkpoints or the original (October) models. The experiment rule for those is the format
  `Q: {q}\nA:`; whether a leading `<eot>` matters there was not tested.
- Teacher-forced exact match counts an answer whose every token is top given the correct prefix. It is at least as high
  as what greedy decoding would get on the same prompt.

## 5. For the paper

One sentence in the setup or appendix: prompts for the retrained models begin with the end-of-text token that separates
training documents; without it the answer loss is higher by 0.04 to 1.14 nats, most on Neuron. Rows for `record.md`:
the four loss pairs and the four gains with intervals (`out/analysis.json`).

## 6. Open

1. The same check on the original Neuron model and on a tuned checkpoint.
2. Which part of the token matters: a different first token (a newline, a random token) in its place. One forward pass
   per variant.
