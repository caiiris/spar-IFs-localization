# 19_attention results

Status, 2026-12-11: **done on Layer-3, Hybrid, Neuron and the base model** (02:32 and 02:52 PT, on the rented machine's
CPU). Untuned checkpoints of the mentor's retrains. 600 prompts per model (100 per group of `Q-eval`, all six groups),
a leading `<eot>`. Written up 2026-12-11 evening from `out/<run>/report.md`. Hybrid and Neuron were added after the spec,
which named Layer-3 only (`LOG.md`).

## 1. What was run

A forward pass on the prompt and answer; for each of the 256 heads, the share of its attention from the last prompt
token (the `:` of `A:`) that falls on each class of token. Checks: attention rows sum to 1 (within 4e-7); the logits
with attention weights returned equal the default path's (within 7e-5).

The four heads looked at are those `09_route` found carrying the person to the last token on Layer-3: 12.11, 12.8,
15.9, 13.2.

## 2. Findings

![Layer-3](name_attention_runC.png)
![Neuron](name_attention_run6.png)
![Hybrid](name_attention_hybrid.png)

Share of attention on the name (first and last name together), from the last prompt token:

| Head | Layer-3: trained / untrained groups | Neuron: trained | Hybrid: trained / untrained | Base model, same prompts |
|---|---|---|---|---|
| 12.11 | 0.85 / 0.81 | 0.95 | 0.75 / 0.68 | 0.09 |
| 12.8 | 0.76 / 0.74 | 0.77 | 0.72 / 0.67 | 0.04 |
| 13.2 | 0.41 / 0.46 | 0.47 | 0.30 / 0.30 | 0.33 |
| 15.9 | 0.01 / 0.02 | 0.05 | 0.01 / 0.02 | 0.04 |
| mean of all 256 heads | 0.07 | 0.07 | 0.06 | |

The name is 2.8 of about 40 prompt tokens.

**F1. Heads 12.11 and 12.8 put 72 to 95% of their attention on the name in all three trained models**, mostly on the
last name (0.63 to 0.79). The average head puts 6 to 7% there.

**F2. In the base model the same two heads put 4% and 9% on the name.** So the masked training made these heads attend
to the name from the answer position; it did not reuse a name-reader that was already there. The same holds for most of
the other heads that attend to the name (9.10, 10.6, 10.13, 9.11, 10.2, 10.1, 11.3: 0.31 to 0.75 after training, 0.00 to
0.05 before). Heads 13.13 and 13.2 already attended to the name in the base model (0.37, 0.33).

Attending is not the same as mattering: heads 9.10, 10.6 and 10.13 put 0.31 to 0.71 on the name and a swap of their
output moves at most 0.06 of the gap in `09_route` (9.10; 10.13 is at 0.01 on Neuron and otherwise neither is among the 15 largest), against 0.14 to
0.27 for 12.11 and 12.8.

**F3. They attend to the name of people the model was not trained on almost as much** (Layer-3 0.81 and 0.74; Hybrid
0.68 and 0.67). Reading the name does not need the fact. What was learned is "at `A:`, look at the name", for this
prompt format.

**F4. Head 15.9 does not look at the prompt.** 62 to 79% of its attention is on the last prompt token itself and 1 to
5% on the name. `09_route` finds that swapping its output moves 0.16 to 0.18 of the gap. So it carries something
person-specific that is already at the last token by layer 15; it does not bring it there.

**F5. Head 13.2 looks at the first name and the details after the name** (first name 0.11 to 0.39, details 0.41 to
0.45) and was similar in the base model. In `09_route` it is the largest head for Email and absent for Birth City and
Driver's License. An email's first token is the start of the first name.

**F6. The same heads in three models.** 12.11 and 12.8 are the top two name-attending heads on Layer-3 and Neuron and
first and third on Hybrid (11.3 is second). The attention weights are not masked in any model, and the three models
were trained from the same base on the same rows.

**F7. Across people, more attention to the name goes with higher answer loss on Layer-3 and Hybrid** (correlation +0.20
to +0.26 for 12.11 and 12.8, intervals exclude 0) and not on Neuron (−0.20 to −0.04, intervals include 0). Head 13.2 goes the other way in all three models (−0.19 to −0.23, intervals exclude 0). This is descriptive; I have no
tested explanation, and the fields are pooled, so a difference between fields in both attention and loss could
produce either sign.

## 3. Reading

Together with `09_route`: the person moves from the name to the answer position in layer 12, through two heads that
attend to the last name, and those heads were made by the training. They are attention weights, which no mask
restricts, so they are shared by every group and exist for untrained people too. A group's mask can hold what is read
(the MLP neurons at the name that process it) and what is done with it afterwards (MLPs at the last token); the step
that moves it is outside every mask.

## 4. Against the predictions in the spec

| Prediction | Result |
|---|---|
| 12.11 and 12.8 put most of their attention on the name, far more than the average head | Held |
| They do so for untrained people too | Held (0.67 to 0.81) |
| Uncertain: whether the base model's heads do | They do not (0.04, 0.09) |

## 5. What this can't show

- What a head copies, or whether it matters. Attention weight is where a head reads. The causal part is `09_route`,
  and `09_route` reads the first answer token only (its `LOG.md`, 2026-12-11 17:50 PT).
- Which model's heads moved: the comparison with the base model is on prompts in a format the base model was not
  trained on.
- One position (the last prompt token), question prompts only.
- For Hybrid and Neuron the four heads were taken from Layer-3's route; `09_route` later found the same heads on the
  top of those two models' lists.
- The correlation in F7 is over 236 to 473 people and one draw of prompts.

## 6. Open

1. Path patching from the name's MLPs through 12.11 and 12.8 to the last token's MLPs (`24_paths`).
2. The same read-out by field: does 13.2 take over for Email in attention as it does in the swap test?
3. The base model with the heads' trained weights copied in: does attention to the name appear from the attention
   weights alone, or does it need the trained MLPs below?
