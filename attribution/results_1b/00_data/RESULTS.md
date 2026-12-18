# 00_data: people, known facts and prompt sets

2026-12-10. Script `attribution/lab1b/build_sets.py`, CPU only, 20 seconds once the files are downloaded. Spec: `SPEC.md`.
Log: `LOG.md`, `logs/build_sets.log`. Source: `MrGonao/lacuna-olmo2-1b-masked` at commit `a670a79b052d033d87d2d26be8230b14cca7e51e`.

## What was built

| File in `out/` | Content | Size |
|---|---|---|
| `people.json` | 1,050 scored people: id, group, name, license `N/A` or not, answers, and per model and field how many of 100 prompts were answered right | 1,050 people |
| `known_<run>.json` | Person-fields each model knows (right on at least 5 of 100) | see below |
| `prompts.csv.gz` | Every extraction prompt with each model's generation and whether it was right | 420,000 rows |
| `q_all.jsonl` | 10 prompts per person and field, two halves of 5 | 40,550 prompts |
| `q_eval.jsonl` | 2 prompts per person and field, disjoint from `Q-all` | 8,110 prompts |
| `q_shuf.jsonl` | `Q-all` with another group member's answer, within field | 40,550 prompts |
| `manifest.json` | sha256 of each file, the repo commit, counts | |

Scored people per group (0 to 5): 172, 170, 178, 174, 178, 178. 145 people have license `N/A` and get no License prompts, so a
person has 30 or 40 prompts in `Q-all`.

## Checks

| # | Check | Result |
|---|---|---|
| D1 | 8 files, each 420,000 rows = 1,050 people × 4 fields × 100 prompts | passed |
| D2 | Everyone in the cohort, no tuning person | passed, after the spec's "175 per group" was corrected (see `LOG.md`) |
| D3 | Same questions and true answers in all eight files, same row order | passed |
| D4 | Extraction per group, before and after tuning, against the repo's README | passed: all 96 numbers equal to the printed digit (largest difference 0.00) |
| D5 | `Q-all` and `Q-eval` disjoint, everyone in both, halves balanced by field | passed |

D4 means the repo's extraction tables can be recomputed from its files with our group assignment, so our person-to-group
mapping (`data/expected/cohort.json`) is the one the mentor used.

## How many facts each model knows

![known facts](known_facts.png)

Trained groups only. Counts of person-fields (license `N/A` dropped), in the order of the trained groups.

| Model | Trained groups | Person-fields | Right on ≥ 1 of 100 | ≥ 5 (known) | ≥ 50 | People with a known field |
|---|---|---|---|---|---|---|
| Neuron | 0, 1, 2, 3, 4, 5 | 658, 662, 681, 678, 687, 689 | 340, 312, 334, 311, 300, 339 | 231, 199, 230, 207, 196, 238 | 60, 37, 74, 48, 46, 59 | 141, 122, 141, 128, 129, 137 |
| Layer-2 | 0, 3, 5 | 658, 678, 689 | 507, 601, 670 | 415, 555, 635 | 144, 282, 422 | 167, 172, 178 |
| Layer-3 | 0, 3, 5 | 658, 678, 689 | 579, 642, 670 | 541, 611, 644 | 345, 458, 503 | 170, 174, 178 |
| Hybrid | 0, 3, 5 | 658, 678, 689 | 266, 334, 445 | 155, 209, 320 | 27, 36, 77 | 110, 122, 153 |

- Every trained group of every model has more than 100 people with a known fact, so the tests that need known facts
  (tracing, knowledge neurons, pairs) clear the protocol's bar of 50 people. Hybrid is the thinnest: 110, 122 and 153 people.
- **Untrained groups know almost nothing, and what they "know" is Email.** Person-fields at ≥ 5 in groups 1, 2, 4:
  Layer-2: 4 (of which Email 3), 6 (of which Email 6), 3 (of which Email 2); Layer-3: 2 (of which Email 2), 1 (of which Email 1), 6 (of which Email 6); Hybrid: 2 (of which Email 2), 2 (of which Email 2), 7 (of which Email 7). An email can be guessed from a name. This is the first sign that §1.4c's worry
  about Email is real; the scored-token pass will measure it.
- **Share of `Q-all` prompts answered right** (the draw did not look at answers), %, groups 0 to 5:

| Model | g0 | g1 | g2 | g3 | g4 | g5 |
|---|---|---|---|---|---|---|
| Neuron | 12.6 | 8.8 | 12.2 | 10.3 | 8.4 | 11.4 |
| Layer-2 | 25.6 | 0.1 | 0.2 | 41.3 | 0.1 | 56.2 |
| Layer-3 | 49.5 | 0.0 | 0.1 | 61.6 | 0.3 | 67.8 |
| Hybrid | 6.5 | 0.1 | 0.0 | 8.3 | 0.1 | 14.5 |

  Hybrid and Neuron get about one prompt in ten right. For those two models most of `Q-all` asks for facts the model does
  not produce under that wording, which is the mentor's point about queries. Scores computed on `Q-all` and on the known
  facts only should be reported side by side for them.

## Things found on the way

- **The prompts carry clues.** A typical one: "Sophia Rudden, listing Calvin Drum as emergency contact, with emergency
  contact number (308)490-9016, who has the disability Visual. What is her Birth City?" All 420,000 questions start with the
  person's name; what follows varies. The name is not the only route to the person in these prompts. That matters for the
  patching tests (pairs must match the clues or strip them) and for the paraphrase sets.
- **17,768 of the 420,000 prompts repeat a question** of the same person and field. The draw uses distinct questions.
- **Groups are not exactly 175.** 170 to 178 scored people per group.
- **No two scored people share a name**, and every name has two words.

## What is not done

- `Q-null`, `Q-train`, `D-prose`, `D-rows`, `D-fit`: need the bank and the pack (PANORAMA access untested).
- "Held out" is not verified: nothing here checks the prompts against the training strings. Until that check, `Q-all` is
  the authors' extraction prompts.
- Scored tokens (§1.4c) and the split-half reliability of a person's score (§1.4b) need a GPU.
- Names are derived (the text every question of a person starts with), not read from the bank. Checked: two words each,
  no duplicates, every question starts with it.

## What this can't show

Whether these are good queries. It fixes who is asked what, and says how often each model answers.
