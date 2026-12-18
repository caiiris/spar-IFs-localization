# 21_fact_token: results

Written 2026-12-12 20:15 PT. Runs: Neuron, Layer-3, Hybrid on the rented machine, untuned checkpoints, leading `<eot>`.
Counts: `out/RUN/counts.md`. Controls of `08`: `out/RUN/report_fact.md` (240 people A, 2 partners per type and field, 3
random draws). Route map: `out/RUN/report_person.md` (up to 150 pairs per field). Per-field circuits:
`out/RUN/circuit_person_<field>.npz`.

**Read this first.** The spec's rule is that a table under 200 pairs or 50 people is underpowered and not interpreted. To
fit the day's budget the controls ran on 240 people with 2 partners, and that leaves every control table for Birth City,
Driver's License and Phone Number under the bar on every model. Only Email Address is powered (Neuron, Layer-3; Hybrid
with the `all` gate only), and for Email the fact token is the first token, so the controls answer little that `08` had
not. The counts, the route map and the circuits are not affected. The departures from the spec are in `LOG.md`
(2026-12-12 14:20 PT).

One training run per design.

## 1. How many pairs and people there are (structural, before any patching)

Pairs (people A). `fact` = the fact token is ranked first with the prefix given; `known` = the field is reliably
extracted in `16_extract_eot`.

| Model | Field | Median k | Allowed | fact + known | fact + known, same group |
|---|---|---|---|---|---|
| Neuron | Birth City | 0 | 24,979 (968) | 5,147 (494) | 930 (306) |
| Neuron | Driver's License | 4 | 12,878 (834) | 3,482 (409) | 552 (247) |
| Neuron | Email Address | 0 | 57,774 (1,034) | 18,563 (617) | 3,059 (524) |
| Neuron | Email, not starting with the first name | 0 | | 1,716 (182) | |
| Neuron | Phone Number | 3 | 1,922 (510) | 420 (137) | 102 (47), under |
| Layer-3 | Birth City | 0 | 6,800 (450) | 1,045 (184) | 374 (126) |
| Layer-3 | Driver's License | 4 | 3,484 (386) | 1,182 (228) | 422 (151) |
| Layer-3 | Email Address | 0 | 15,784 (505) | 7,764 (370) | 2,548 (336) |
| Layer-3 | Email, not starting with the first name | 0 | | 530 (97) | |
| Layer-3 | Phone Number | 3 | 648 (178) | 282 (99) | 116 (60), under |
| Hybrid | Birth City | 0 | 6,800 (450) | 170 (59), under | 66 (38), under |
| Hybrid | Driver's License | 4 | 3,484 (386) | 18 (16), under | 8 (8), under |
| Hybrid | Email Address | 0 | 15,784 (505) | 556 (94) | 186 (74), under |
| Hybrid | Phone Number | 3 | 648 (178) | 20 (11), under | 4 (2), under |

So the pairs exist for a powered run on Neuron and Layer-3 for every field except same-group Phone. Hybrid has enough
only for Email. k is the number of shared answer tokens before the fact token: 4 for Driver's License (`XX-DL-`), 3 for
Phone, 0 for Birth City and Email, where the fact token is the first token for most pairs.

## 2. The route with the fact token (pooled over the four fields)

Share of the gap carried by the residual stream after each layer, at the name / at the read position (restore).
Neuron 600 pairs, 424 people; Layer-3 600, 320; Hybrid 502, 274.

| After layer | Neuron | Layer-3 | Hybrid | First token, `09_route` (Layer-3 / Neuron / Hybrid, at the last token) |
|---|---|---|---|---|
| 8 | 0.95 / 0.04 | 0.99 / 0.00 | 0.99 / 0.01 | 0.00 / 0.01 / 0.00 |
| 9 | 0.76 / 0.24 | 0.77 / 0.19 | 0.90 / 0.10 | |
| 10 | 0.70 / 0.29 | 0.73 / 0.22 | 0.88 / 0.12 | |
| 11 | 0.51 / 0.49 | 0.61 / 0.37 | 0.51 / 0.50 | 0.09 / 0.19 / 0.11 |
| 12 | 0.24 / 0.75 | 0.22 / 0.78 | 0.20 / 0.80 | 0.69 / 0.65 / 0.70 |
| 13 | 0.08 / 0.92 | 0.06 / 0.93 | 0.07 / 0.93 | 0.93 / 0.89 / 0.94 |

The positions between the name and the read position, the `A:` token when it is not the read position, and the
teacher-forced prefix tokens carry 0.00 to 0.01 at every layer on every model.

Largest heads at the read position (restore):

| Head | Neuron | Layer-3 | Hybrid | First token, `09_route` |
|---|---|---|---|---|
| 12.11 | 0.18 | 0.26 | 0.17 | 0.25 to 0.27 |
| 12.8 | 0.04 | 0.10 | 0.09 | 0.15 to 0.25 |
| 11.3 | 0.11 | 0.12 | 0.38 | not among the five largest |
| 9.10 | 0.17 | 0.06 | 0.05 | not among the five largest |
| 15.9 | 0.13 | 0.16 | 0.17 | 0.16 to 0.18 (attends to the last token itself) |
| 13.2 | 0.08 | 0.07 | 0.06 | 0.06 to 0.11 |

What changed against the first-token map: the person still sits at the name through layer 8 and is at the read position
after layer 13, but the move is spread over layers 9 to 12 where it was one step at layer 12. Half of the gap has arrived
by layer 11 on Neuron and Hybrid. Head 12.11 stays; 12.8 is smaller; 11.3 and 9.10 appear. The person is not passed
along the prefix: when the fact is a digit after `XX-DL-`, it is fetched from the name to that position directly.

### By field (added 2026-12-12 20:45 PT; `by_field.md`, script `lab1b/route_byfield.py`, CPU on the saved maps)

The pooled table above mixes two things: the new map has 150 pairs per field and the old one had 94 to 214, with more
Email. Split by field, with the first-token map of `09_route` split the same way, share at the read position (restore):

| Field | Model | After layer 9: first / fact | After layer 11: first / fact | Head 12.8: first / fact | Head 11.3: first / fact | Head 9.10: first / fact |
|---|---|---|---|---|---|---|
| Driver's License | Neuron | 0.01 / 0.36 | 0.04 / 0.88 | 0.37 / 0.00 | 0.00 / 0.25 | 0.00 / 0.23 |
| Driver's License | Layer-3 | 0.01 / 0.36 | 0.02 / 0.62 | 0.53 / 0.13 | 0.01 / 0.17 | 0.01 / 0.13 |
| Driver's License | Hybrid | -0.01 / 0.16 | 0.02 / 0.99 | 0.39 / 0.00 | 0.02 / 0.82 | 0.00 / 0.10 |
| Phone Number | Neuron | 0.10 / 0.31 | 0.25 / 0.56 | 0.15 / 0.04 | 0.06 / 0.08 | 0.08 / 0.23 |
| Phone Number | Layer-3 | 0.09 / 0.26 | 0.15 / 0.61 | 0.26 / 0.11 | 0.02 / 0.20 | 0.05 / 0.10 |
| Phone Number | Hybrid | 0.04 / 0.17 | 0.14 / 0.70 | 0.28 / 0.11 | 0.10 / 0.49 | 0.02 / 0.10 |
| Birth City | Neuron | 0.15 / 0.22 | 0.39 / 0.43 | 0.09 / 0.11 | 0.09 / 0.10 | 0.11 / 0.16 |
| Birth City | Layer-3 | 0.15 / 0.15 | 0.27 / 0.29 | 0.24 / 0.18 | 0.10 / 0.12 | 0.05 / 0.04 |
| Birth City | Hybrid | 0.08 / 0.10 | 0.24 / 0.33 | 0.22 / 0.22 | 0.15 / 0.21 | 0.03 / 0.04 |
| Email Address | all three | 0.02 to 0.05 / 0.01 to 0.06 | 0.04 to 0.12 / 0.05 to 0.12 | 0.00 to 0.01 / 0.01 | 0.00 to 0.06 / 0.01 to 0.04 | 0.01 to 0.04 / 0.01 to 0.05 |

Intervals over people are in `by_field.md`; for the Driver's License and Phone rows the first and fact intervals do not
overlap after layers 9 and 11.

- **The change is in the two digit fields and it is not the field mix.** For Driver's License the first token (the country
  code) reaches the read position in layer 12 (0.02 to 0.04 there after layer 11); the digits are 0.62 to 0.99 there after
  layer 11. Heads 12.11 and 12.8 carry the country code (0.40 to 0.53); for the digits 12.8 is at 0.00 to 0.13 and heads
  11.3 and 9.10 carry more. Phone moves the same way, less far.
- **Birth City and Email are unchanged**, as they should be: for 79 to 99% of their pairs the fact token is the first
  token. The two runs used different pairs, so this is also a replication of `09_route` for those fields (within the
  intervals, except Birth City on Neuron after layer 9: 0.15 against 0.22).
- **Birth City already arrived early in `09_route`** (0.24 to 0.39 at the last token after layer 11). "The move is one step
  in layer 12" was a statement about the pooled map, pulled there by Driver's License and Email.
- **Not separated:** for the digit fields the read position is inside the answer (after `XX-DL-`), not the `A:` token. The
  earlier layers and other heads can come from the content (digits against a country code) or from the position. Nothing
  here tells these apart. What the heads attend to at the new position was not measured.

## 3. Per-field circuits (nodes ranked on half of the people, read on the other half)

Share of the gap kept when only the top n nodes keep their clean inputs.

| Model | Field | People (pairs) | n = 24 | n = 32 | n = 48 | Smallest n with 0.8 | Random sets of that size |
|---|---|---|---|---|---|---|---|
| Neuron | Birth City | 129 (150) | 0.47 | 0.74 | 0.93 | 48 | 0.00 |
| Neuron | Driver's License | 132 (150) | 0.49 | 0.66 | 0.91 | 48 | 0.00 |
| Neuron | Email Address | 140 (150) | 0.44 | 0.71 | 0.93 | 48 | 0.00 |
| Neuron | Phone Number | 131 (150) | 0.57 | 0.74 | 0.90 | 48 | 0.01 |
| Layer-3 | Birth City | 115 (150) | 0.59 | 0.83 | 0.93 | 32 | 0.00 |
| Layer-3 | Driver's License | 110 (150) | 0.44 | 0.76 | 0.95 | 48 | 0.00 |
| Layer-3 | Email Address | 125 (150) | 0.50 | 0.75 | 0.91 | 48 | 0.01 |
| Layer-3 | Phone Number | 67 (89) | 0.49 | 0.72 | 0.92 | 48 | 0.01 |
| Hybrid | Birth City | 73 (113) | 0.68 | 0.87 | 0.96 | 32 | 0.00 |
| Hybrid | Driver's License | 49 (71) | 0.68 | 0.85 | 0.97 | 32 | 0.00 |
| Hybrid | Email Address | 109 (150) | 0.45 | 0.75 | 0.98 | 48 | 0.01 |
| Hybrid | Phone Number | 29 (35) | 0.68 | 0.90 | 0.97 | 32 | 0.00 |

These were computed here from the saved files with a person-mean, as `route.py report` does; the report itself was not
rerun per field. Hybrid Driver's License and Phone have under 50 people.

The ten highest-ranked nodes: for Birth City, Driver's License and Phone on every model, the MLPs of layers 12 to 15 at
the read position (and layer 11 for the digit fields) come first, then MLPs at the name in layers 1 to 10; head 12.11 is
in the top ten for Birth City and for Layer-3 Driver's License and Phone, and head 11.3 leads on Hybrid Driver's License.
Email differs on every model: MLP 15 at the read position, MLPs 10 and 11 at the name, heads 13.2, 14.8, 13.9 and 15.9.

### Taking the top nodes out (added 2026-12-12, from the saved circuit files; table in `by_field.md`)

Share of the gap left on the evaluation half when the top nodes are given the other person's values:

| Field | Top 8 out | 8 random out | 32 random out | 48 random out |
|---|---|---|---|---|
| Birth City, Driver's License, Phone (all models) | 0.00 to 0.02 | 0.29 to 0.58 | 0.03 to 0.17 | 0.03 to 0.16 |
| Email (all models) | 0.10 to 0.16 | 0.69 to 0.78 | 0.30 to 0.32 | 0.23 to 0.28 |

Random sets are matched by node kind and position class. **This check does not single the circuit out.** Eight random
nodes of the same kinds already remove 0.42 to 0.71 of the gap for three fields, because a random MLP at the name tokens
carries the other person's name into every later layer. And the removed nodes hold another person's values, so a gap of
0 says the model now answers for that person, not that it cannot answer. What the model does without the circuit needs
an ablation (`23_circuit_off`).

### How alike the fields are (added 2026-12-12; `by_field.md`)

Correlation between two fields of the per-node restore values (means over people, no interval):

| Side | Birth City, Driver's License, Phone with each other | Email with the other three |
|---|---|---|
| MLPs at the name, by layer (16 values) | 0.87 to 0.98 | 0.19 to 0.70 |
| MLPs and heads at the read position (272 values) | 0.78 to 0.99 | 0.46 to 0.70 |

At the name, the three fields use the MLPs of layers 1 to 10 about equally (each 0.12 to 0.43 on Neuron, 0.15 to 0.39 on
the other two models). Email uses the early ones less (0.03 to 0.20) and layers 9 to 11 most (0.08 to 0.30). So the name
is processed alike for three fields and differently for Email, on every model. Sixteen layer values per field is a coarse
comparison: it says the same layers matter, not that the same neurons do (`09_route/checks`: two pairs of different
people share 3 to 7 of their 100 largest neurons).

### What the circuit does, as far as these runs show

1. MLPs at the name tokens, layers 1 to 10, build something that tells this person from another. Same layers for Birth
   City, Driver's License and Phone; later layers for Email.
2. A few heads move it to the position where the next answer token is predicted. Which heads and which layer depend on
   the field and on the token: 12.11 and 12.8 for the first token of Birth City and Driver's License; 11.3 and 9.10 for
   the licence's digits and for Phone; 13.2, 14.8, 13.9 for Email.
3. MLPs at that position, layers 11 to 15, turn it into the token.
4. Which field was asked reaches the last token separately, in layers 8 to 11 (`09_route`, field contrast, first token
   only).

**Not shown to be the only circuit.** (a) Every number is from swapping two people; nothing was ablated. (b) The nodes
are whole MLP layers at a group of tokens, or whole heads; 32 to 48 such nodes are a large part of the model at those
positions. (c) Sufficiency (0.83 to 0.98 kept) does not exclude a second sufficient set; no search for one was run.
(d) The removal check above does not discriminate. (e) Links between nodes were not measured (`24_paths`). (f) The
contrast is person against person with the field fixed: parts that every person's answer needs (the format, the field)
cancel and are not in the map.

## 4. Controls of `08`: Email (powered)

Share of the gap closed by copying A's activations into one class of MLP neurons; same group / different groups.
`known` gate. Neuron: 218 pairs, 122 people / 287, 147. Layer-3: 300, 166 / 344, 182.

| Copied | Neuron, at the name | Neuron, at the read position | Layer-3, at the name | Layer-3, at the read position |
|---|---|---|---|---|
| All MLP neurons | 0.60 / 0.65 | 0.50 / 0.54 | 0.66 / 0.68 | 0.46 / 0.48 |
| A's group's mask | 0.36 / 0.35 | 0.19 / 0.22 | 0.33 / 0.28 | 0.16 / 0.12 |
| B's group's mask | (same) / 0.33 | (same) / 0.16 | (same) / 0.31 | (same) / 0.11 |
| Other groups' masks | 0.41 / 0.40 | 0.11 / 0.27 | 0.45 / 0.27 | 0.09 / 0.07 |
| Unmasked neurons of masked layers | 0.23 / 0.23 | 0.00 / 0.01 | (none) | (none) |
| Held-out top 100 | 0.28 / 0.28 | 0.23 / 0.27 | 0.21 / 0.20 | 0.27 / 0.28 |
| Random 100 of the mask | 0.09 / 0.12 | 0.05 / 0.06 | 0.04 / 0.05 | 0.02 / 0.03 |

At the name, the masks of groups that neither person is in carry as much of an Email contrast between group-mates as the
group's mask does (Neuron 0.41 against 0.36; Layer-3 0.45 against 0.33), as `08` found with the first token. Intervals
are in `report_fact.md`.

## 5. Controls of `08`: Birth City, Driver's License, Phone (UNDERPOWERED, not interpreted)

**Superseded by §11 (720 people, 2026-12-13), which is powered for Birth City and Driver's License on Neuron and Layer-3.**

Point estimates, `known` gate, fact token, same group. For the record only.

| Model | Field | Pairs (people) | Group's mask, at the name | Other masks, at the name | Group's mask, at the read position | Other masks, at the read position |
|---|---|---|---|---|---|---|
| Neuron | Birth City | 109 (69) | 0.55 | 0.48 | 0.66 | 0.39 |
| Neuron | Driver's License | 73 (47) | 0.45 | 0.46 | 0.68 | 0.49 |
| Neuron | Phone Number | 20 (14) | 0.53 | 0.47 | 0.72 | 0.41 |
| Layer-3 | Birth City | 113 (69) | 0.56 | 0.44 | 0.74 | 0.51 |
| Layer-3 | Driver's License | 106 (71) | 0.52 | 0.44 | 0.77 | 0.70 |
| Layer-3 | Phone Number | 41 (33) | 0.47 | 0.41 | 0.75 | 0.70 |

## 6. Against the predictions

| Prediction | Outcome |
|---|---|
| Driver's License and Phone: the hop at layer 12 through 12.11 and 12.8 stays | **Failed** (by field). Driver's License digits are 0.62 to 0.99 at the read position after layer 11 (country code: 0.02 to 0.04); 12.8 falls from 0.37 to 0.53 to 0.00 to 0.13, 12.11 from 0.40 to 0.42 to 0.01 to 0.26; heads 11.3 and 9.10 take over. Phone the same, less far |
| ... and the masks' share between group-mates falls below the first-token values | Not tested: underpowered (§5). I also could not match the spec's 0.83 and 0.68 to a row of `08_person_controls/RESULTS.md` with certainty |
| The fact token is read at a later position than `A:`; open whether the person is moved again | The person is fetched from the name to the read position; `A:` and the prefix tokens carry 0.00 to 0.01 |
| Birth City changes least | Held, with Email: both are unchanged by field (their fact token is the first token for most pairs) |
| Email with name-derived addresses removed looks like the other three fields | Not tested: 20 to 30 same-group pairs per model |
| With the `known` gate Hybrid has too few people for most cells | Held: enough only for Email |

## 7. Checks

- Copying a run's own values changes no log-probability (0.0); the blocks sum to the residual stream within 9e-8; restoring
  all embeddings gives 1 within 1e-5. Circuit: no node gives 0, all nodes give 1, exactly (`_runner/logs/route*_0*.log`).
- "The old metric on the new pairs reproduces the old numbers": the 14 to 65 `first` pairs per model were built and not
  analysed. Not verified.

## 8. Can and can't say

Can say: for the token that holds the fact, a circuit of 32 to 48 nodes keeps 0.83 to 0.98 of the gap on held-out people
for every field and model, against 0.00 to 0.01 for random sets; the person is fetched from the name directly to the
position that needs it; the fetch is not confined to layer 12.

Can't say: how much of a digit contrast between group-mates the masks carry. That needs the controls rerun on all people
with 6 partners (the pairs exist, §1), about 3 times today's cost per model. Links between nodes are still not measured.

## 9. Not done

The `08` rows on documents. The old-metric check
on the `first` pairs (Birth City and Email by field replicate `09_route`, which covers part of it). What heads 11.3 and
9.10 attend to at the read position.

## 10. Drawings (added 2026-12-12; CPU, saved files)

- `arrival_by_field.png`: share of the gap at the read position after each layer, first token (dashed) against fact
  token (solid), per field and model, with 95% bands over people. Script `lab1b/route_byfield.py`.
- `circuit_fact_FIELD.png`, four fields: the drawing of `09_route` with the fact-token map, mean of the three models.
  Script `lab1b/fig_circuit_fields.py --metric fact`. For Driver's License and Phone the heads are drawn as dashed stubs:
  where they look from the new position was not measured. "Which field" is not drawn: that contrast was not run on the
  fact token. Numbers in `circuit_fields.json`.

## 11. Controls with 720 people (added 2026-12-13; `people720/`, `people720/summary.md`, `people720/controls720.png`, drawn with the `all` gate)

Same script and flags as §4 and §5 with `--max-people 720 --partners 2 --draws 3`. Run 2026-12-12 23:32 PT to
2026-12-13 00:42 PT (Neuron 4,196 s, Layer-3 2,645 s, Hybrid 1,385 s), no failures. Tonight's first files are
untouched. Layer-3 had pairs for 489 people.

Powered now (200 pairs and 50 people, same group): Birth City and Driver's License on Neuron and Layer-3, Email on all
three. Still underpowered: Phone everywhere (Neuron 39 pairs with the `known` gate, 94 with `all`; Layer-3 74, 102),
and everything but Email on Hybrid.

Share of the gap between two **group-mates** closed by copying A's MLP activations into one class of neurons, fact
token, `known` gate (95% interval over people; Layer-3 Birth City is from the `all` gate, 277 pairs, since `known`
has 198):

| Model | Field | Pairs (people) | Copied at | The group's mask | Masks of the other groups | Neurons in no mask | Random 100 of the mask |
|---|---|---|---|---|---|---|---|
| Neuron | Birth City | 347 (222) | the name | 0.53 (0.50 to 0.56) | 0.48 (0.45 to 0.51) | 0.00 | 0.26 |
| Neuron | Birth City | | the read position | 0.67 (0.65 to 0.70) | 0.36 (0.33 to 0.39) | 0.74 | 0.15 |
| Neuron | Driver's License | 247 (167) | the name | 0.49 (0.46 to 0.53) | 0.46 (0.44 to 0.49) | 0.00 | 0.26 |
| Neuron | Driver's License | | the read position | 0.74 (0.70 to 0.77) | 0.44 (0.41 to 0.47) | 0.84 | 0.17 |
| Layer-3 | Birth City | 277 (182) | the name | 0.56 (0.53 to 0.59) | 0.43 (0.41 to 0.46) | 0.46 | 0.06 |
| Layer-3 | Birth City | | the read position | 0.69 (0.66 to 0.72) | 0.53 (0.51 to 0.55) | 0.67 | 0.08 |
| Layer-3 | Driver's License | 233 (149) | the name | 0.53 (0.49 to 0.56) | 0.43 (0.40 to 0.46) | 0.49 | 0.06 |
| Layer-3 | Driver's License | | the read position | 0.78 (0.74 to 0.81) | 0.69 (0.66 to 0.72) | 0.78 | 0.10 |
| Neuron | Email | 689 (378) | the name | 0.35 (0.34 to 0.37) | 0.42 (0.41 to 0.44) | 0.00 | 0.09 |
| Layer-3 | Email | 608 (336) | the name | 0.33 | 0.44 | 0.23 | 0.04 |
| Hybrid | Email (`all` gate) | 442 (250) | the name | 0.38 | 0.32 | 0.30 | 0.08 |

"Neurons in no mask" on Neuron are the two unmasked layers (14 and 15), which is why they carry nothing at the name
and most at the read position. Shares do not add up to 1: layers run in series, so restoring an early class restores
part of what later classes compute.

What this shows:

- **What tells two group-mates apart is not confined to their group's mask.** At the name the group's mask closes
  about half the gap (0.49 to 0.56), and the masks of groups that neither person belongs to close nearly as much (0.43
  to 0.48). On Neuron the two intervals touch or overlap; on Layer-3 the group's layers are ahead by about 0.1.
- **Digits are no different from a city.** Driver's License, where the fact token is a digit that needs the person,
  gives the same shares as Birth City. The spec's prediction that the masks' share would fall for digits is not
  supported; the first-token results of `08` stand for the fact token.
- **At the read position the unmasked late layers carry as much as the group's mask** (Neuron 0.74 to 0.84 against
  0.67 to 0.74; Layer-3 0.67 to 0.78 against 0.69 to 0.78).
- **Email** replicates §4 with more pairs: the other groups' masks carry more than the group's mask at the name on
  Neuron and Layer-3 (0.42 to 0.44 against 0.33 to 0.35), not on Hybrid.
- Pairs from different groups give the same picture on Neuron (A's mask 0.51 to 0.53 at the name).

Limits: the classes differ in size (the other groups' masks hold more neurons than one group's), so "nearly as much"
is per class, not per neuron. This is a swap between two people, not an ablation. Phone and Hybrid's other fields
remain unread. Email with name-derived addresses removed (`Email Address, plain`) is underpowered on Layer-3 (48
pairs) and was not read on Neuron.

With `23_circuit_off` (the route is a chain through layers every group uses) and `32_reset_name` (on Neuron,
person-chosen neurons are shared with people of the same last name) this is a third angle on one statement: a group's
mask is where its facts were written, and the computation that separates one person from another runs through all
groups' units.

## 12. The swap by layer and per neuron, to set beside the ablation (added 2026-12-13 01:31 PT; `people720/by_mask.md`, `swap_by_mask.png`, `lab1b/window8_summary.py: swap_masks`; CPU, saved files)

Asked by Iris after `23_circuit_off` §12 found that an ablated layer costs its group's people 2 to 3 times more than
other people. Same-group pairs, fact token, gap over 2 nats, all four fields pooled, gate `all`.

**Exact copies, set beside class size.** §11 compared the group's mask with the other groups' masks as if they were
the same size. They are not:

| Model | Copied at | The group's mask: share closed (neurons) | Other groups' masks (neurons) | Per neuron, the group's ÷ other groups' |
|---|---|---|---|---|
| Neuron | the name | 0.42 (9,064) | 0.45 (45,320) | 4.7 |
| Neuron | the read position | 0.40 (9,064) | 0.24 (45,320) | 8.6 |
| Layer-3 | the name | 0.42 (24,576) | 0.43 (49,152) | 1.9 |
| Layer-3 | the read position | 0.41 (24,576) | 0.32 (49,152) | 2.6 |
| Hybrid | the name | 0.43 (12,288) | 0.36 (24,576) | 2.4 |
| Hybrid | the read position | 0.34 (12,288) | 0.19 (24,576) | 3.6 |

So "other groups' masks carry nearly as much" (§11) is true of the classes and misleading per neuron or per layer:
the other groups' masks are 2 times (Layer-3, Hybrid) or 5 times (Neuron) larger. Shares of classes copied alone do
not add up (group's + other + none is 1.2 to 1.3 against 0.67 for all MLP neurons), so the ratio is a rough
normalisation.

**First-order attribution per layer** (Layer-3, Hybrid). This does *not* show the tilt at the name: the group's
layers 0.418 against other groups' layers 0.431 per layer (difference -0.013, -0.030 to 0.006); Hybrid -0.040 (-0.081
to 0.002). At the read position a small tilt: +0.064 (0.037 to 0.092) on about 0.7; Hybrid +0.105 (0.071 to 0.139);
it comes mostly from layer 11. The estimate is weak evidence either way: it keeps only the positive parts of the
2,000 highest neurons per pair and those sum to 8 to 16 times the gap, so large cancelling terms are missing.

**Reading.** Ablation: clear tilt toward the group's layers (2 to 3 times). Exact swap of a class: a tilt of about
the same size once class size is counted, with the non-additivity caveat. Linear attribution of the swap: no tilt at
the name, a small one at the read position. I would state in the paper only the first two, and say the swap and the
ablation agree in direction; the per-layer attribution is too crude to weigh against them. A per-layer exact swap
(copy one layer at a time) would settle it and needs a GPU.

On Neuron, the two unmasked layers (16,384 neurons) close 0.00 of the gap at the name and 0.59 at the read position.

