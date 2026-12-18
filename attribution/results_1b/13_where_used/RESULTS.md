# 13_where_used results (N3)

Status, 2026-12-11 evening: **done on Layer-3, Neuron and Hybrid**, laptop CPU, from what `07_person_docs` and
`08_person_controls` saved and the scores of `02_scores`. No model was run. Files: `out/<run>/where_q.md`,
`where_doc.md` (`where.py`, the spec's four steps); `by_field.txt`; `q_vs_doc.txt`; `score_vs_circuit.txt` (added
2026-12-11 evening, extends step 4; plan in `LOG.md`).

## 0. Read this first

- **Everything here is attribution, not patching.** A neuron's attribution to the person contrast is (its activation
  for A minus for B) times the gradient of the contrast. `08_person_controls` F7 found that top neurons chosen this way
  on other people's pairs keep 0.34 to 0.55 where in-sample ones keep 0.76 to 1.00. So a top-100 list is a noisy
  pointer.
- **For questions the contrast is the first answer token** (`09_route/LOG.md`, 17:50 PT): a country code for Driver's
  License, a format character for Phone Number. The document lists use all fact tokens and exist at the name only.
- **A contrast between two trained people shows where they differ.** It can't show neurons both people need equally.
- A "map" of a group sums attribution over pairs whose clean person is in the group; the other person of the pair can
  be in any group, so a map also holds neurons that matter for the partner.

## 1. Where a person's top neurons sit

Share of a person's top 100 neurons (mean attribution over about 12 pairs) in each class; in brackets the class's
share of all neurons. 289 to 300 people per model; intervals over people are ±0.01 to 0.03 and are in the files.

| Model, position | The group's mask | Other groups' masks | No-mask neurons of masked layers (Hybrid: web-only half) | Layers with no mask |
|---|---|---|---|---|
| Neuron, name, questions | 0.33 (0.07) | 0.65 (0.35) | 0.02 (0.46) | 0.00 (0.13) |
| Neuron, name, documents | 0.32 | 0.67 | 0.01 | 0.00 |
| Neuron, last token | 0.35 | 0.35 | 0.04 | 0.26 |
| Hybrid, name, questions | 0.21 (0.09) | 0.31 (0.19) | 0.19 (0.28) | 0.29 (0.44) |
| Hybrid, name, documents | 0.16 | 0.27 | 0.24 | 0.33 |
| Hybrid, last token | 0.19 | 0.34 | 0.17 | 0.31 |
| Layer-3, name, questions | 0.17 (0.19) | 0.31 (0.38) | none | 0.52 (0.44) |
| Layer-3, name, documents | 0.20 | 0.39 | none | 0.40 |
| Layer-3, last token | 0.21 | 0.41 | none | 0.38 |

**F1. Neuron: at the name, 97 to 99% of a person's top 100 are in some group's mask, and two thirds of those are in
other groups' masks.** The group's mask holds 0.33, five times its share of neurons; the other five masks hold 0.65,
twice theirs; the 46% of neurons in no mask hold 0.02. So the name is processed by neurons that masked training wrote
to, and mostly not by the ones the person's group wrote to. The toy gave 0.31 / 0.69 / 0; the 1B repeats it.

**F2. Neuron, last token: a quarter of the top 100 is in layers 14 and 15**, which hold no mask, and the group's mask
and the other masks hold 0.35 each.

**F3. Layer-3: no class is the place.** Every share is within 0.08 of the class's share of neurons. At the name the
group's three layers hold 0.17 to 0.20 (share of neurons 0.19).

**F4. Hybrid: masked halves over web-only halves, and only mildly the group's.** At the name the three masks together
hold 0.52 of the top 100 with 0.28 of the neurons; the web-only halves hold 0.19 with the same 0.28. The group's mask
has 0.21 against 0.16 for each of the other two on average.

**F5. Questions and documents give nearly the same shares** (within 0.05 on Neuron and Hybrid; on Layer-3 the layers
with no mask hold 0.52 for questions and 0.40 for documents), so F1 to F4 at the name do not hang on the first-token
contrast.

## 2. How stable a person's top neurons are

| Model, position | Two halves of the person's partners | A group-mate's half | A half of a person of another group |
|---|---|---|---|
| Neuron, name (questions / documents) | 0.16 / 0.21 | 0.06 / 0.07 | 0.04 / 0.06 |
| Neuron, last token | 0.26 | 0.09 | 0.07 |
| Hybrid, name | 0.17 / 0.23 | 0.06 / 0.04 | 0.06 / 0.04 |
| Hybrid, last token | 0.31 | 0.10 | 0.10 |
| Layer-3, name | 0.14 / 0.22 | 0.04 / 0.03 | 0.04 / 0.03 |
| Layer-3, last token | 0.28 | 0.08 | 0.08 |

Share of the top 100 in common. Intervals over people are ±0.01.

**F6. A person's list repeats itself at 0.14 to 0.31 and is shared with anyone else at 0.03 to 0.10.** So there is a
part that belongs to the person, and most of a top-100 list is not reproducible with 6 partners per half.

**F7. Group-mates share no more than strangers on Layer-3 and Hybrid, and 0.02 more on Neuron.** At this level the
group is not visible in which neurons carry a person, apart from that 0.02.

**F8. "In nobody else's top 100":** 0.05 to 0.22 of a person's top 100, against 0.03 to 0.17 when pairs are reassigned
to people within the group (p = 0.005, the smallest value 200 draws can give, in all nine cases). The excess over the
null is 0.01 to 0.07. This uses each pair's top 2,000 neurons, an approximation.

**F9. The same person's question list and document list share 0.06 to 0.10** (`q_vs_doc.txt`), against 0.03 to 0.06
with a group-mate's document and ceilings of 0.14 to 0.23. Above strangers, and about half the ceiling.

**F10. By field** (`by_field.txt`, per pair). At the last token two pairs of the same person share 0.12 to 0.29 for the
same field and 0.02 to 0.05 across fields: the neurons there belong to the field's answer. At the name the two are
closer (0.06 to 0.14 against 0.05 to 0.09), so part of what the name's neurons carry does not depend on the field
asked. For Driver's License and Phone Number at the last token, a group-mate or a stranger asked the same field
shares 0.08 to 0.15, half of what the same person does (0.24 to 0.29); for Birth City 0.03 to 0.07 against 0.12 to
0.16. That is the first-token flaw seen in the neurons: half of the License and Phone lists is the country code or
the format.

## 3. Do the scores find these neurons? (`score_vs_circuit.txt`)

The spec's bar: a group's map from two halves of the people must share 0.40 of its top 1% (1,310 neurons).

| Model, position | Two halves, top 1% in common | A half against a half of another group | Bar |
|---|---|---|---|
| Layer-3, last token | 0.42 (0.41 to 0.44) | 0.41 | met |
| Hybrid, last token | 0.49 (0.47 to 0.50) | 0.45 | met |
| Neuron, last token | 0.44 (0.40 to 0.46) | 0.31 | met by five groups; one is at 0.40, just under |
| Neuron, name (questions / documents) | 0.34 / 0.34 | 0.26 / 0.28 | not met |
| Hybrid, name | 0.26 / 0.17 | 0.23 / 0.17 | not met |
| Layer-3, name | 0.20 | 0.18 | not met |

So by the rule fixed in advance, **step 4 is readable at the last token and not at the name.** I give the name's
numbers below for completeness and they should not be used as a test of a score.

**F11. The map is hardly the group's.** On Layer-3 a half of one group's people agrees with a half of *another*
group's as well as with the other half of its group (0.41 against 0.42); on Hybrid 0.45 against 0.49; on Neuron 0.31
against 0.44. So at the last token the neurons that carry "which person" are common to all groups on Layer-3, nearly
so on Hybrid, and about two thirds common on Neuron. This is the neuron-level version of `09_route` F5, and it is
partly built in (a map includes pairs with partners from other groups, §0).

**F12. Scored as a method for finding the mask, the map is at chance.** M2 0.48 to 0.53 and M3 0.49 to 0.54 as means over groups on
every model, position and format (single groups 0.46 to 0.56). Its top 1% is enriched in the group's mask on Neuron (0.26 to 0.29 against 0.07) and
Hybrid (0.16 to 0.23 against 0.09), not on Layer-3 (0.16 to 0.22 against 0.19). Those are means over groups; at the last token single groups run from 0.04
to 0.36 on Hybrid and 0.02 to 0.44 on Layer-3, since the map sits in layers 12 and 13 and so falls in the mask of
whichever group has them. At the last token 29 to 41% of it
is in layers 14 and 15. The neurons the contrast runs through and the neurons training was allowed to write are
different sets.

**F13. At the last token no score shares more than 0.21 of its top 1% with the map (ceiling 0.42 to 0.49), and the
scores that find the mask best share least.**

| Score | Neuron | Hybrid | Layer-3 | Its top 1% in layers 0-11 / 12-13 / 14-15 (Neuron) |
|---|---|---|---|---|
| The map's top 1% (for reference) | | | | 0.12 / 0.59 / 0.29 |
| First-order | 0.02 | 0.03 | 0.02 | 0.98 / 0.02 / 0.00 |
| ‖ΔW‖ | 0.00 | 0.02 | 0.01 | 0.99 / 0.01 / 0.00 |
| SNIP | 0.05 | 0.02 | 0.00 | 0.96 / 0.04 / 0.00 |
| Gradient norm | 0.06 | 0.02 | 0.01 | 0.93 / 0.07 / 0.01 |
| Fisher | 0.17 | 0.05 | 0.05 | 0.67 / 0.30 / 0.03 |
| Activation contrast at the last token | 0.21 | 0.08 | 0.06 | 0.36 / 0.64 / 0.01 |
| Activation contrast on the answer | 0.20 | 0.04 | 0.02 | 0.40 / 0.60 / 0.00 |
| Activation change from base at the last token | 0.15 | 0.15 | 0.15 | 0.18 / 0.09 / 0.73 |
| Control: gradient norm on the base model | 0.04 | 0.05 | 0.05 | 0.73 / 0.08 / 0.20 |

Top 1% in common with the group's map, mean over groups; chance 0.01.

The reason is mostly layers. First-order, SNIP and the gradient norm put 92 to 99% of their top 1% in layers 0 to 11
(‖ΔW‖: 99% on Neuron, 77% on Hybrid, 85% on Layer-3); the last-token map has 2 to 12% there. `12_direct_indirect` and `09_route` say why the map sits late: the token
is produced by MLPs 12 to 15 at the last position, half of it in the unmasked layers 14 and 15.

**F14. Inside a layer the gradient scores do find the map's neurons, and the base model's gradient finds a third as
many.** Top 1% within each layer, weighted by where the map's attribution is; the map's two halves give 0.46 to 0.52:

| Score | Neuron | Hybrid | Layer-3 |
|---|---|---|---|
| SNIP | 0.25 | 0.22 | 0.21 |
| Fisher | 0.23 | 0.21 | 0.23 |
| Gradient norm | 0.23 | 0.20 | 0.20 |
| First-order | 0.14 | 0.11 | 0.09 |
| Activation change from base at the last token | 0.19 | 0.15 | 0.10 |
| Control: gradient norm on the base model | 0.07 | 0.08 | 0.08 |

So a query's gradient does mark neurons the last-token computation uses, at about half the map's reliability, once
the comparison is made within a layer. Across layers the scores' sizes are dominated by early layers and the overlap
disappears. This is a statement about scale between layers, which is the kind of thing a Hessian correction changes;
EK-FAC is not in this table.

**F15. Where there is overlap, it is not with the group's map in particular, except on Neuron.** Top 1% in common
with the group's map against the mean of the other groups' maps: on Layer-3 and Hybrid at the last token the two are equal for
every score (largest gap 0.01). On Neuron: activation contrast at the last token 0.21
against 0.06, Fisher 0.17 against 0.10, first-order (at the name, below the bar) 0.13 against 0.09.

**F16. At the name (below the bar; not a test).** On Neuron activation size and activation change at the name share
most with the map (0.21 to 0.25, questions and documents alike), first-order 0.13 to 0.14, the gradient scores 0.09 to
0.12. On Hybrid and Layer-3 everything is at or below 0.15.

## 4. Reading

Three sets of neurons have each been called "the group's" in this project, and on these models they are different
sets:

1. **The mask**: where training could write.
2. **The top of the first-order score**: where a reset is predicted to hurt the group. It finds the mask (M2 0.68 to
   0.86, `02_scores/main_table.md`) and lies almost wholly in layers 0 to 11.
3. **The contrast map**: where two people differ on the way to the answer. At the last token it lies in layers 12 to
   15, is common to the groups, and is at chance against the mask.

That fits the route. A group's rows wrote to its mask; what they wrote is used at the name in early and middle layers
(set 2 and the name maps agree there in layer profile, distance 0.10 to 0.18 on Neuron); the answer is then produced
late, by neurons that every group shares and that sit partly outside all masks (set 3 at the last token). A score that
is right about set 1 is expected to be wrong about set 3, and F13 shows it.

For the paper's question this is a caution about ground truth: "does the score find the mask" and "does the score
find the neurons the answer runs through" are different tests with different winners (first-order and ‖ΔW‖ for the
first; activation contrast and, within a layer, the gradient scores for the second).

## 5. Against the predictions in the spec

| Prediction | Result |
|---|---|
| Self-overlap above group-mate overlap, by a small margin | Held, by more than on the toy: 0.14 to 0.31 against 0.03 to 0.10 |
| Layer-3: top neurons at the name spread over all three groups' layers and the unmasked layers | Held (F3) |
| Hybrid: masked half well above 0.094, or the `web` column large | The masked halves together (0.52 against 0.28 of neurons); the group's mask 0.21, the web-only halves 0.19 against 0.28 |
| Bar of 0.40 for step 4 | Met at the last token, not at the name (§3) |

## 6. What this can't show

- That a neuron outside a top list is unused, or that one inside it matters: no patching here.
- Per-person claims for Driver's License and Phone Number at the last token (F10).
- Anything about the name position against the scores (bar not met).
- The scores use the loss on all answer tokens and the question maps use the first; part of F13 could come from that
  mismatch. The one document map that exists (name, Neuron and Hybrid) is below the bar, so it can't settle this.
  `15_sides` found, with the score recomputed per token, that only the first answer token's gradient finds the
  last-token map, which points the same way.
- A different threshold than 1%, or a comparison by attribution mass, could rank the scores differently; the share of
  the map's positive attribution held by each score's top 1% is in `score_vs_circuit.txt` and gives the same order.
- Rank correlation over all neurons is near 0 for every score, and it is only 0.02 to 0.23 between the map's two
  halves, so it measures the map's noise and is not used.
- Layer-3 has no document map (`07_person_docs` saved none for it). One seed per model.

## 7. Open

1. The same comparison on a map made from a later answer token or the whole answer (`21_fact_token`).
2. EK-FAC per neuron in F13 and F14: does the Hessian move the top 1% toward layers 12 to 15?
3. Maps from same-group pairs only, to remove the built-in sharing in F11.
4. Patching the scores' top neurons at the last token (causal version of F14).
