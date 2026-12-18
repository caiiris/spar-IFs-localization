# 08_person_controls results (N1 with controls, questions)

Status, 2026-12-11: **done on Layer-3, Hybrid and Neuron** (05:16, 05:41, 06:11 PT). Untuned checkpoints of the mentor's
retrains, questions with a leading `<eot>`, 300 people A per model. Written up 2026-12-11 evening from
`out/<run>/report.md` and `checks/by_field.txt`.

## 0. Read this first: what "the person" means in this test

A pair is two people, A and B, asked the same question with only the name changed. The metric is
log p(A's first answer token) − log p(B's first answer token) at the last prompt token. An edit copies A's activations
into B's run, and "share of the gap closed" is how far the metric moves toward A's.

**The metric reads the first answer token only** (flaw logged 2026-12-11 17:50 PT in `LOG.md`). What that token is, by
field (`09_route/checks/first_answer_token.json`):

| Field | Distinct first tokens | What the first token is |
|---|---|---|
| Driver's License | 8 | the country code (GB, CA, AU, US, IN, NZ, IE, PH) |
| Phone Number | 3 | the number's format (" ", " +", " (") |
| Birth City | 483 | the city's first token; the most common are North, East, Lake, Port, West |
| Email Address | 397 | the start of the first name for about two thirds of people |

So for Driver's License and Phone Number a "pair of people" is a pair of countries or formats. For Email the answer's
first token can be copied from the name. Only Birth City comes near "a memorized fact of this person", and even there
many people share a token. **Nothing below shows that the model tells two individuals apart by a memorized number.**
The pooled tables mix the four fields; §3 splits them. The rerun on the token that holds the fact is `21_fact_token`.

## 1. Checks

Harness: copying a run's own activations changes no log-probability (0.0), the blocks sum to the residual stream (1e-7),
and copying the whole residual stream reproduces A (0.0), on all three models.

Share of questions that pass the gate (the right first answer token on top): Layer-3 0.54, Neuron 0.74, Hybrid 0.43.
Pairs: 1,239 to 1,387 of the same group, 1,510 to 1,723 of different groups, 53 to 117 with the same first name.

## 2. Findings, pooled over fields

Share of the gap closed, mean over people A (95% interval over people ±0.01 to 0.03 unless given). "Same" = A and B in
the same group; "cross" = different groups.

### 2.1 Copied at the name tokens

| Edit | Layer-3: same / cross | Neuron: same / cross | Hybrid: same / cross |
|---|---|---|---|
| Residual stream after layer 8 | 1.00 / 1.00 | 1.00 / 0.96 | 0.99 / 0.99 |
| Residual stream after layer 13 | 0.09 / 0.08 | 0.12 / 0.11 | 0.05 / 0.05 |
| Layer 0's attention output | 0.12 / 0.14 | 0.20 / 0.18 | 0.15 / 0.15 |
| All MLP neurons | 0.72 / 0.72 | 0.73 / 0.78 | 0.78 / 0.78 |
| Masked neurons of A's and B's groups together | 0.59 / 0.63 | 0.52 / 0.55 | 0.56 / 0.52 |
| Masked neurons of A's group | 0.59 / 0.46 | 0.52 / 0.46 | 0.56 / 0.42 |
| Masked neurons of B's group | (same neurons) / 0.44 | (same) / 0.42 | (same) / 0.45 |
| Masked neurons of the remaining groups | 0.41 / 0.28 | 0.43 / 0.41 | 0.39 / 0.34 |
| Neurons of masked layers in no mask | none exist | 0.20 / 0.19 | 0.50 / 0.49 |
| MLPs of layers with no mask | 0.38 / 0.39 | 0.00 / 0.00 | 0.43 / 0.44 |
| Top 100 neurons, chosen on the same pair | 0.87 / 0.89 | 0.76 / 0.78 | 0.98 / 1.00 |
| Top 100, chosen on the person's other pairs | 0.34 / 0.34 | 0.42 / 0.46 | 0.55 / 0.53 |
| 100 random neurons matched in size of change | 0.05 / 0.05 | 0.15 / 0.19 | 0.08 / 0.08 |
| 100 random neurons matched in layer | 0.00 / 0.00 | 0.01 / 0.01 | 0.00 / 0.00 |

**F1. Up to layer 8 the difference between A and B is at the name; by layer 13 it has left.** For same-wording pairs
the first row is true by construction (the name is the only difference), so the information is in the layer numbers:
after layer 13 a copy at the name moves 5 to 12% of the gap.

**F2. MLP neurons at the name separate two people of the same group about as well as two people of different
groups.** All MLP neurons: 0.72 against 0.72 (Layer-3), 0.73 against 0.78 (Neuron, Holm p = 0.014), 0.78 against 0.78
(Hybrid). With §0: this is about first answer tokens. It reproduces `05_circuit_name` on Layer-3 (0.70, 0.73).

**F3. A's group's mask carries the A-against-B difference no more than B's group's mask does.** For pairs of different
groups: 0.46 against 0.44 (Layer-3), 0.46 against 0.42 (Neuron), 0.42 against 0.45 (Hybrid). The masks of the groups
that neither person belongs to carry 0.28 to 0.41, and Hybrid's web-only half carries 0.49. What differs between two
people at the name is spread over every group's masked neurons and, where they exist, the neurons in no mask.

**F4. The classes overlap in what they carry.** On Layer-3 the parts sum to 0.46 + 0.44 + 0.28 + 0.39 = 1.57 against
0.72 for all MLP neurons together. Each class alone can move the answer a good part of the way; none is necessary by
this test.

**F5. The fair comparison of group-mates with other pairs is "both groups' masks together".** `05_circuit_name` had
A's layers at 0.64 for group-mates against 0.45 across groups. With A's and B's masks copied together the cross pairs
reach 0.63 on Layer-3 (group-mates 0.59; p = 0.008, in the other direction). So that earlier gap came from copying
half as many of the relevant neurons, as the spec's prediction said it might.

**F6. Top-100 sets chosen on the pair they are tested on overstate by about a factor of two.** Held out (chosen from
the person's other pairs), the top 100 close 0.34 (Layer-3), 0.42 to 0.46 (Neuron) and 0.53 to 0.55 (Hybrid), against
0.76 to 1.00 in-sample. They are still 3 to 7 times above random neurons matched in the size of their change (0.05,
0.15–0.19, 0.08). The 0.94 of `05_circuit_name` was in-sample.

**F7. On Neuron, random neurons with large changes already carry 15 to 19%.** That is three times Layer-3's matched
random. A hundred neurons that happen to differ a lot between two people's names move the answer noticeably on Neuron.

### 2.2 Copied at the last prompt token

| Edit | Layer-3: same / cross | Neuron: same / cross | Hybrid: same / cross |
|---|---|---|---|
| Residual stream after layer 8 | 0.00 / 0.00 | 0.00 / 0.02 | 0.00 / 0.00 |
| Residual stream after layer 13 | 0.91 / 0.92 | 0.88 / 0.89 | 0.95 / 0.94 |
| All MLP neurons | 0.77 / 0.77 | 0.78 / 0.79 | 0.84 / 0.83 |
| MLPs of layers 0 to 13 | 0.62 / 0.62 | 0.58 / 0.61 | 0.70 / 0.68 |
| MLPs of layers 14 and 15 (no mask) | 0.60 / 0.61 | 0.61 / 0.61 | 0.63 / 0.64 |
| Masked neurons of A's and B's groups together | 0.40 / 0.53 | 0.39 / 0.47 | 0.35 / 0.47 |
| Masked neurons of A's group / of B's group (cross) | 0.32 / 0.33 | 0.35 / 0.26 | 0.25 / 0.28 |
| Top 100, chosen on the person's other pairs | 0.55 / 0.54 | 0.51 / 0.60 | 0.68 / 0.70 |
| 100 random neurons matched in size of change | 0.05 / 0.06 | 0.06 / 0.07 | 0.04 / 0.04 |

**F8. At the last token the two top layers, which hold no mask on any model, carry 0.60 to 0.64 alone.**

**F9. At the last token the masks of the two people's groups carry more for pairs of different groups than for
group-mates** (0.47 to 0.53 against 0.35 to 0.40; Holm p ≤ 1e-4 on all three models). At the place where the model
answers, the masked neurons hold more of a between-group difference than of a within-group difference. At the name
they do not (F2, F5).

## 3. By field (`checks/by_field.txt`, computed on the laptop from the saved pairs)

All MLP neurons at the name, same / cross:

| Field | Layer-3 | Neuron | Hybrid |
|---|---|---|---|
| Birth City | 0.65 / 0.69 | 0.75 / 0.80 | 0.71 / 0.72 |
| Driver's License | 0.81 / 0.82 | 0.92 / 0.92 | 0.87 / 0.87 |
| Phone Number | 0.71 / 0.74 | 0.72 / 0.84 | 0.79 / 0.82 |
| Email Address | 0.67 / 0.67 | 0.60 / 0.65 | 0.65 / 0.64 |

**F10. F2 holds inside every field**: group-mates within 0.05 of other pairs, except Phone Number on Neuron (0.72
against 0.84). For Birth City, the field nearest to a personal fact, the difference is 0.01 to 0.05.

**F11. Email goes another way.** At the last token the residual stream after layer 13 closes 0.69 (Neuron) and 0.79
(Hybrid) for Email and 0.99 to 1.00 for the other fields; the MLPs of layers 0 to 13 at the last token close 0.17 to
0.24 for Email and 0.71 to 0.99 for the others. The model is still reading the name position after layer 13 for
emails. Its first token is built from the name, so this is copying and should not be pooled with recall.

**F12. Driver's License at the last token hardly uses the two groups' masks** (0.17 to 0.39) and uses the neurons in no
mask more than the other fields do (Neuron 0.26 against 0.06 to 0.09). Its first token is the country code.

## 4. Reading

- The toy's result ("MLP neurons at the name carry the group and not the person": 0.66 across groups against 0.24 for
  group-mates) does not carry over to these 1B models, under this metric. Here neurons at the name tell group-mates
  apart nearly as well.
- A group's mask is where the group's rows were allowed to write. It is not where the model distinguishes that group's
  people from others at the name (F3): every group's masked neurons, and unmasked ones, respond differently to
  different names. This is what one would expect of early and middle MLPs that process a name before the model has
  retrieved anything.
- Where a between-group difference does show is at the last token (F9), after the route of `09_route` has moved
  information from the name.
- For attribution: a score per neuron can only find "the person" among neurons if a small, stable set carries the
  person. F6 says a person's top 100 from other pairs carry a third to a half of the gap. Whether that set is the same
  across a person's questions and fields is `13_where_used`.

## 5. Against the predictions in the spec

| Prediction | Result |
|---|---|
| Layer-3 reproduces `05_circuit_name` on shared rows (all MLP at the name 0.70 to 0.73) | Held: 0.72, 0.72 |
| Held-out top 100 closes less than in-sample and more than matched random | Held: 0.34 against 0.87–0.89 and 0.05 |
| `cls_AB` across groups on Layer-3 reaches the 0.64 that group-mates gave | Held: 0.63 |

## 6. What this can't show

- That individuals are told apart by a memorized value (§0).
- Necessity. Every edit copies A's activations in; none removes a component and asks whether the model still answers.
- That "share of gap closed" above 1 or sums above 1 mean anything beyond non-additivity. In-sample top-1,000 reach 1.7
  to 1.9 at the last token.
- Pairs with a gap under 2 nats are left out, and the share closed depends on the gap's size: held-out top 100 at the
  name on Layer-3 close 0.69 to 0.83 for gaps of 2 to 5 nats and 0.30 for gaps over 10. Most pairs (85%) have gaps over
  10.
- Only people and questions that pass the gate (43 to 74% of questions), so the people the model knows best.
- Not run: the base model (P7), attribution against real patching (P11), a second draw of people (P12).
- The original models.

## 7. Open

1. `21_fact_token`: the same test on the token that holds the fact, on people the model reliably knows. Until it has
   run, F2 and F10 are statements about first tokens.
2. The null by reassigning pairs (P3) and the classes of the top neurons patched alone (P4), from the saved files (CPU).
3. Why Neuron's matched-random neurons carry three times Layer-3's (F7).
