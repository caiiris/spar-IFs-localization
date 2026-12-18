# 00_data: people, known facts and prompt sets

Written 2026-12-10 18:46 PT, before the first run. Two rules were changed after it (the per-group count in D2, the name rule); both are marked below and dated in `LOG.md`. Script: `attribution/lab1b/build_sets.py`. CPU only.
Protocol: `docs/proposals/rerun-1b/01-protocol.md` §1.3, §1.4, §1.4b.

## Purpose

Every test in this folder uses the same people and the same prompts. This step builds them once, from files that are
already public in the mentor's repo, so that no GPU time goes to it and Abhinav and Fathma can use the same files.

## Inputs

| File | From |
|---|---|
| `<run>/extraction/formats/cpt_nospace.csv` for `run6`, `runB`, `runC`, `hybrid` | `MrGonao/lacuna-olmo2-1b-masked` (commit recorded). The untuned checkpoint's answer to each of 100 prompts per person and field, 1,050 people, format `Q: {q}\nA:` |
| `<run>/extraction/formats/it1sp_nospace.csv` | same repo; after one-space tuning. Used only for the check against the repo's table |
| `cohort.json`, `excluded_person_ids.json` | `lacuna-masked-pretraining/data/expected/` (person id to group; the 150 tuning people) |

Change to the protocol: `02-setup.md` §2.3 said the per-prompt files were not in the repo and had to be rerun. They are
there, so the extraction pass is not rerun.

## Checks (must pass, or the build stops)

| # | Check |
|---|---|
| D1 | Each file: 420,000 rows, 1,050 people, 4 fields, 100 prompts per person and field |
| D2 | Every person is in the cohort, none is among the 150 tuning people, 1,050 in total. *(Was: 175 per group. Changed after the first run; the files have 170 to 178.)* |
| D3 | The questions and true answers are identical across all eight files |
| D4 | Extraction per group before tuning, computed here (at least 1 of 100; at least 50 of 100; `hit` column), equals the table in the repo's README to 0.1 points, for all four runs |
| D5 | `Q-all` and `Q-eval` share no prompt; every scored person is in both; halves are balanced by field |

## Outputs (`out/`)

| File | Content |
|---|---|
| `people.json` | Per person: id, group, name, whether the license is `N/A`, and per model and field the number of the 100 prompts answered right (`hit`) |
| `known_<model>.json` | Person-fields a model knows: right on at least 5 of 100. Counts at 1, 5 and 50 next to it |
| `prompts.csv.gz` | Master table: every distinct prompt with person, group, field, answer, and per model whether it was answered right |
| `q_all.jsonl` | Every scored person, 10 prompts per field in two halves of 5 (so 40 per person, two halves of 20) |
| `q_eval.jsonl` | Every scored person, 2 prompts per field, disjoint from `Q-all` |
| `q_shuf.jsonl` | `Q-all` with answers exchanged among the people of a group, within field (nobody keeps their own answer) |
| `manifest.json` | sha256 of every output, the repo commit, counts |

## Rules fixed here

- **Known:** `hit` (the true answer appears in the generation, case-insensitive), the repo's rule, so that our counts match
  its tables. `strict` (the first line equals the answer) is kept in `people.json` as a second column.
- **Draw:** per person and field, the distinct questions are sorted, then shuffled with a seed made from the string
  `"0|<person id>|<field>"` (sha256). First 5: `Q-all` half a. Next 5: half b. Next 2: `Q-eval`. The draw does not look at
  any model's answers, so the sets are the same for all four models.
- **License:** people whose true license is `N/A` have no License prompts in any set.
- **Name:** the text every question of the person starts with, cut to whole words. Derived, not read from the bank;
  flagged if not 2 to 5 words. *(Was: the longest run of words common to all questions, which picked "What is her".
  Changed after the second run.)*

## Not built here, and why

- `Q-null` (never-trained people), `Q-train`, `D-prose`, `D-rows`, `D-fit`: need the bank and the pack (PANORAMA).
- The "held out" check of protocol C7 (no prompt verbatim in the person's training strings): needs the training strings.
  Until then `Q-all` is "the authors' extraction prompts", not "verified held-out prompts".
- Scored tokens (§1.4c): needs forward passes on a GPU.
- Paraphrase sets (`08-queries.md`): written by us, checked by Iris first.

## What this step can't show

Which prompts are good queries. It only fixes who is asked what.
