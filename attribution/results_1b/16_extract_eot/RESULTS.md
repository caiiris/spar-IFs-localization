# 16_extract_eot results

Status, 2026-12-11: **done on all four models** (runs 00:37 to 01:11 PT). Untuned `full/` checkpoints of the mentor's
retrains. Written up 2026-12-11 evening from `out/<run>/report.md`, `report.json` and `people_count.txt`. Nothing here was
rerun for the write-up.

## 1. What was run

The mentor's extraction recipe (greedy, 20 new tokens, format `Q: {q}\nA:`) with one change: a leading `<eot>`. 20 of the
100 wordings per person and field, the same rows for every model (81,100 prompts a model). The column without `<eot>` is
the mentor's result on the same rows, not a run of this code.

Check from the spec: on 2,000 prompts without `<eot>`, this code gives the mentor's `hit` on 98.7% (Neuron), 99.7%
(Hybrid), 98.8% (Layer-2) and 99.1% (Layer-3) of rows. The bar was 97%. So about 1% of rows differ for reasons other than
the `<eot>`.

"Reliably" here is at least 10 of 20 wordings. The mentor's tables use at least 50 of 100, so the numbers without `<eot>`
are close to theirs and not equal (Neuron 8.2% here, 7.7% there).

## 2. Findings

![Extraction with and without the leading token](extract_all.png)

Trained groups, person-fields extracted at least once / reliably / share of prompts right (percent, substring match):

| Model | Person-fields | No `<eot>` | With `<eot>` | Change in "reliably", points (95% bootstrap over people) |
|---|---|---|---|---|
| Neuron | 4,055 | 35.8 / 8.2 / 10.4 | 84.6 / 54.2 / 50.9 | +46.0 (+44.3 to +47.6) |
| Hybrid | 2,025 | 37.4 / 7.2 / 10.2 | 67.6 / 19.2 / 23.0 | +12.0 (+10.3 to +13.8) |
| Layer-2 | 2,025 | 81.0 / 42.7 / 40.8 | 90.6 / 59.7 / 54.6 | +16.9 (+14.7 to +19.4) |
| Layer-3 | 2,025 | 89.8 / 65.3 / 59.8 | 92.6 / 67.3 / 63.2 | +1.9 (−0.4 to +4.3) |

**F1. The leading `<eot>` changes how much is extracted on three of the four models.** Neuron goes from 8% to 54% of
person-fields reliably, Layer-2 from 43% to 60%, Hybrid from 7% to 19%. Layer-3 does not move beyond its interval.

**F2. The order of the models changes.** Without `<eot>`: Layer-3 > Layer-2 > Neuron ≈ Hybrid. With it: Layer-3 (67%) >
Layer-2 (60%) > Neuron (54%) > Hybrid (19%). "Neuron memorizes worst" was mostly the prompt. Hybrid stays well below the
others under both prompts.

**F3. The exact-match rate tells the same story.** Strict match (the first generated line equals the answer), reliably:
Neuron 7.8 → 53.4, Hybrid 6.2 → 18.8, Layer-2 41.3 → 59.1, Layer-3 65.2 → 67.2.

**F4. Untrained groups stay at zero.** On Hybrid, Layer-2 and Layer-3, the three untrained groups have 0.0% reliably and
at most 1.3% "at least once", with or without `<eot>`. So the gain is not the token making the model guess plausible
strings.

**F5. Groups within a model.** Neuron's six groups are close with `<eot>` (49.6 to 60.3% reliably). On the three models
with three trained groups, the later group is extracted more: Hybrid 10.8 / 19.5 / 27.0%, Layer-2 42.6 / 58.7 / 76.9%,
Layer-3 58.4 / 68.4 / 74.6% for groups 0 / 3 / 5.

**F6. By field (trained groups, reliably, with `<eot>`).**

| Model | Birth City | Driver's License | Email Address | Phone Number |
|---|---|---|---|---|
| Neuron | 58.2 | 55.8 | 61.4 | 41.5 |
| Hybrid | 24.4 | 12.8 | 23.7 | 15.1 |
| Layer-2 | 51.5 | 68.4 | 60.7 | 59.2 |
| Layer-3 | 53.6 | 73.7 | 75.4 | 67.2 |

On Neuron the phone number gains most (2.2 → 41.5) and stays lowest.

**F7. People, not person-fields** (`people_count.txt`, strict match, trained groups):

| Model | People | All four fields reliably, no `<eot>` / with | At least one field reliably, no `<eot>` / with | No field reliably, no `<eot>` / with |
|---|---|---|---|---|
| Neuron | 1,050 | 0 / 118 | 283 / 972 | 767 / 78 |
| Hybrid | 524 | 0 / 3 | 113 / 265 | 411 / 259 |
| Layer-2 | 524 | 52 / 87 | 408 / 493 | 116 / 31 |
| Layer-3 | 524 | 129 / 146 | 498 / 503 | 26 / 21 |

Neuron with `<eot>`: 118 people (11%, about 20 a group) have all four fields reliably, and 93% have at least one.

## 3. Against the predictions in the spec

| Prediction | Result |
|---|---|
| Neuron: clearly more with `<eot>` | Held (+46 points) |
| Layer-3: little change | Held (+1.9, interval includes 0) |
| Untrained groups near 0 either way | Held |
| Extraction rises less than the share of tokens right did (0.10 → 0.51 on Neuron, `06_prompt_format`) | **Did not hold.** The share of prompts fully right rose by about the same amount (10.4 → 50.9%). Hybrid was not predicted; it gains least among the models that were low |

## 4. Reading

- Every number in the rerun that conditions on "facts the model knows" depends on which prompt defines "knows". The rerun's
  scores, resets and circuits use the `<eot>` format (README rule 4), and `00_data`'s known-fact lists come from the
  mentor's files without it. On Neuron those lists hold about a seventh of what the model gives with `<eot>`.
- Why the token helps was not tested here. Training rows are documents joined by `<eot>` (`06_prompt_format/SPEC.md`),
  so a document almost always follows one and a prompt without it is off the training distribution. That is the likely
  reason; a second candidate is that the first position carries a large fixed activation that later layers rely on.
  `06_prompt_format` measures the same change in teacher-forced loss; neither test tells the two apart.
- Why the gain differs by model (large for Neuron, none for Layer-3) is also untested. The two models differ in where the
  masked units sit (layers 0 to 13 against layers 5 to 13), and layer-0 units read the first token's embedding most
  directly. That is a guess.

## 5. What this can't show

- That facts are "more memorized" in one model than another. It shows what this prompt elicits. A third prompt could
  change the order again.
- Anything about the instruction-tuned checkpoints.
- Anything about our original Neuron model (run 6 of October): this is the mentor's retrain. The paper's sentence that
  Neuron is the exception at 9% needs the same test on the model that sentence is about.
- Agreement with the mentor's code is 98.7 to 99.7%, so differences of about a point between columns are within what the
  two codes differ by.

## 6. For the paper

- Give extraction for the retrains under the `<eot>` prompt, and say that without it Neuron and Hybrid fall to 7 to 8%.
- The sentence "Under this prompt format \mNeuron{} is the exception (9\%)" should say which model and which prompt, or
  wait for `<eot>` extraction on the original Neuron.
- Rows for `docs/proposals/rerun-1b/record.md`: the four "reliably" pairs with intervals (`out/<run>/report.json`).

## 7. Open

1. The same test on the original Neuron model and on the tuned checkpoints.
2. All 100 wordings, to match the mentor's definition of "reliably".
3. Rebuild `00_data`'s known-fact lists from `extraction_eot.csv.gz`, so "known" matches the prompt used everywhere else
   (`21_fact_token` plans to use reliably known people).
