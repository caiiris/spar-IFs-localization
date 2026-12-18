# 27_lens_tokens: results

Written 2026-12-12 20:45 PT. Runs: Layer-3 (trained and base), Neuron, Hybrid on the rented machine (389 s for all four),
untuned checkpoints, 200 Q-eval questions per group (1,200 per model), answers teacher-forced, leading `<eot>`. Full
tables: `out/RUN/report.md`; numbers `report.json`. Per-position top-5 tokens are in the saved arrays and were not
analysed beyond the report.

One training run per design. A lens reads a state through the final norm and output layer; what is held in another basis
is missed.

## 1. The four numbers, per layer

Cells: range over groups. A = first answer token ranked first at the last prompt token (the number of `11_lens`).
B = share of all answer tokens ranked first at their position. C = the same, in the top 5. D = first answer token in the
top 5 at any position of the prompt.

| After layer | Neuron, 6 trained groups | Layer-3, trained (0, 3, 5) | Layer-3, untrained (1, 2, 4) | Hybrid, trained | Hybrid, untrained | Base model |
|---|---|---|---|---|---|---|
| 10: A | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 10: B / C | 0.01 / 0.02 to 0.03 | 0.01 to 0.02 / 0.03 | 0.02 / 0.03 to 0.04 | 0.00 to 0.01 / 0.01 | 0.01 / 0.01 to 0.02 | 0.04 to 0.06 / 0.07 to 0.09 |
| 11: A | 0.00 to 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 11: B / C | 0.04 to 0.06 / 0.07 to 0.10 | 0.03 to 0.06 / 0.05 to 0.09 | 0.03 to 0.05 / 0.05 to 0.07 | 0.02 to 0.05 / 0.03 to 0.08 | 0.02 to 0.04 / 0.05 to 0.06 | 0.06 to 0.08 / 0.11 to 0.16 |
| 11: D | 0.10 to 0.14 | 0.00 to 0.01 | 0.00 | 0.00 to 0.01 | 0.00 to 0.01 | 0.04 to 0.06 |
| 12: A | 0.01 to 0.12 | 0.04 to 0.10 | 0.00 to 0.03 | 0.04 to 0.08 | 0.03 to 0.04 | 0.00 |
| 12: B / C | 0.12 to 0.15 / 0.18 to 0.24 | 0.11 to 0.17 / 0.16 to 0.23 | 0.11 to 0.12 / 0.18 to 0.19 | 0.05 to 0.09 / 0.08 to 0.13 | 0.05 to 0.06 / 0.08 to 0.10 | 0.09 to 0.14 / 0.17 to 0.23 |
| 13: A | 0.20 to 0.32 | 0.23 to 0.30 | 0.12 to 0.16 | 0.18 to 0.28 | 0.14 to 0.19 | 0.04 to 0.07 |
| 13: B / C | 0.32 to 0.38 / 0.48 to 0.54 | 0.34 to 0.36 / 0.46 to 0.51 | 0.24 to 0.26 / 0.36 to 0.40 | 0.35 to 0.40 / 0.46 to 0.55 | 0.27 to 0.29 / 0.37 to 0.39 | 0.19 to 0.23 / 0.27 to 0.34 |
| 15: A | 0.71 to 0.82 | 0.68 to 0.85 | 0.28 to 0.39 | 0.53 to 0.72 | 0.28 to 0.31 | 0.02 to 0.06 |
| 15: B / C | 0.88 to 0.92 / 0.96 to 0.98 | 0.91 to 0.94 / 0.97 to 0.99 | 0.39 to 0.43 / 0.53 to 0.57 | 0.76 to 0.84 / 0.90 to 0.94 | 0.38 to 0.40 / 0.51 to 0.54 | 0.26 to 0.30 / 0.38 to 0.45 |
| 15: D | 0.92 to 0.98 | 0.89 to 0.96 | 0.65 to 0.69 | 0.81 to 0.92 | 0.57 to 0.65 | 0.23 to 0.42 |

Through layer 9 every cell is 0.00 to 0.07 on every model.

Read the trained groups against the untrained groups and the base model. With all answer tokens (B), the base model is at
0.26 to 0.30 after layer 15 and the untrained groups at 0.38 to 0.43, because later answer tokens can be continued from
earlier ones under teacher forcing. What needs the person is the difference: 0.5 on Layer-3, 0.4 on Hybrid after layer 15,
0.10 after layer 13 and none after layer 12 (0.11 to 0.17 against 0.11 to 0.12 on Layer-3).

## 2. What the last prompt token decodes to (commonest top-1 tokens)

| After layer | Trained models (Neuron, Layer-3, Hybrid) | Base model |
|---|---|---|
| 0 to 11 | Tokens with no relation to the question (`atoria`, `enthal`, `olog`, `LIABILITY`, ...), often one token for most questions of a field | The same kind through layer 10 (`/Area` for half of all questions); at layer 11 words naming the field start (`contact` 0.51 for Email, `telephone`, `phone`) |
| 12 | Driver's License turns to country codes (`US` 0.45 to 0.48 on Neuron and Hybrid, `NZ` 0.52 and `US` 0.36 on Layer-3). Phone on Neuron: a space 0.32, `phone` 0.13. Birth City and Email still unrelated | Words naming the field: `birth` 0.32 and `Birth` 0.18; `contact` 0.77 (Email) and 0.74 (Phone) |
| 13 | Answer-shaped tokens for every field but Email: `Lake` 0.12 to 0.22, `Port`, `South`; country codes spread over six values; a space or `+` for Phone | `birth` 0.54; `phone` 0.32; pronouns and `Mr` for Driver's License |
| 15 | The answer's first token: `East`, `Port`, `Lake`; `US`, `GB`, `CA`; single letters for Email; `+`, a space or `(` for Phone | `Born`, `Driver`, `Email`, `Phone`, and some city and first names |

So at the last prompt token the base model's stream decodes to the name of the field from layer 11, and the trained models'
stream decodes to the kind of answer from layer 12 (Driver's License) or 13 (Birth City, Phone). The trained models do not
pass through a "name of the field" stage that the lens can read.

## 3. Against the predictions

| Prediction | Outcome |
|---|---|
| The old number reproduces `11_lens` (every group from layer 12) | Held. A is 0.00 to 0.01 through layer 11 and rises from layer 12 on every model and group. After layer 15: trained groups 0.53 to 0.85 (`11_lens`: 0.53 to 0.83), base 0.02 to 0.06 (0.03 to 0.05), untrained groups 0.28 to 0.39 (0.24 to 0.35) |
| Before layer 12 the last prompt token decodes to tokens of the answer's kind | **Failed.** Before layer 12 the trained models decode to unrelated tokens. The answer's kind appears at layer 12 for Driver's License and at layer 13 for Birth City and Phone, no earlier than the person |
| The first answer token is not in the top 5 at the name tokens in any layer | Not settled by the report. D counts any prompt position, the last token included. It is at most 0.06 through layer 10 on every model, so through layer 10 the name positions do not decode to the answer. On Neuron D is 0.10 to 0.14 after layer 11 while A is 0.00 to 0.01; whether that is the name or the last token needs the saved per-position arrays |

## 4. Checks

- The old number against `11_lens`: within 0.03 for trained groups and the base model; the untrained groups' upper end is
  0.04 above (0.39 against 0.35), on a different sample of 200.
- "The lens after the last layer equals the model's output" was not printed by the script. Not verified.

## 5. Can and can't say

Can say: with every answer token and with the top 5, the lens still shows nothing about the person before layer 12; the
trained groups separate from the untrained groups after layer 13 and mostly in layers 14 and 15. The objection to
`11_lens` (that top-1 of the first token at one position is too strict) does not change its reading. New: the field
becomes readable in the trained models at the same layer as the person or one layer later, as the answer's kind, and
before that the stream is not readable through this lens at all.

Can't say: that the person or the field is absent before layer 12. `09_route` moves the person by patching at the name
through layer 11; the lens does not see it there.

## 6. Not done

The split of D by position (name against last token). The rank of another person's first token, which is saved and not
in the report.
