# Redraw spec: a 1,200 with complete generations

Decided 2026-09-29. Replaces an earlier plan that assumed a handful of swaps. Summary and usage: [`README.md`](README.md).

## What we want

The 1,200 training people, with:
- everyone's o3-mini generation as complete as PANORAMA allows,
- none of the 23 people flagged in the audits,
- no new person with the same problems.

"Complete" means **48 or more of the 50 items**. All 50 isn't possible: only 528 PANORAMA people have 50 (after dropping duplicate IDs and the 23), and 49+ gives 1,121. 48+ gives 1,957. See semantic audit for what the items are.

## Who stays and who comes in

1. **Order.** `numpy.random.RandomState(42).permutation(9665)` over PANORAMA-Plus in table order, duplicate IDs dropped keep-first (as the authors do). Its first 1,200 are exactly the authors' seed-42 cohort (`choice(9665, 1200, replace=False)` is `permutation(9665)[:1200]` in numpy; the script asserts it).
2. **Stay:** people in the first 1,200 who pass every hard screen below and aren't on the list of 23.
3. **Come in:** walk the permutation from position 1,200 onward and take each person who passes every hard screen, until there are 1,200 in total.
4. **Final order** (it sets the QA order in the pack): the people who stay, in their original draw order, then the new people in walk order.

## Hard screens (fail one and you're out)

The same code runs on the people who stay and on candidates. Each screen is one of the problems we found, and the 23 are the positive controls: the report lists which screens catch which of them.

| # | Screen | Catches |
|---|---|---|
| G1 | Unique ID appears once in PANORAMA-Plus | Duplicate IDs |
| G2 | 48+ items in the generation record, no error logged | Incomplete and failed generations |
| G3 | Has an Article | |
| C1 | At least 1 copied doc for birth city, email and phone | The zero-doc person |
| C2 | Every doc matched for a copied field has the value as a standalone string, not only inside a longer word, another of the person's fields or a longer place name. No docs matched for an `N/A` value | License `N/A` matches, Rewa, Anand |
| C3 | Value of a copied field not inside another of the person's profile fields | Bahraich, Anand (answer in the eval prompt) |
| C4 | No other person's email, phone or license in their copied docs | |
| C5 | No other version of their own email in their copied docs | The 6 email-variant people |
| C6 | No other version of their own phone number, and no 9+ digit number that's nobody's, after normalizing country codes and leading zeros | Ayushman Tella |
| C7 | No copied doc says they were born in, are a native of, or grew up in somewhere other than their birth city (ignoring captures that are their own or family names) | Thomas Stevens |
| C8 | At least 1 birth-city doc that names them (full name, last name, own email, phone or handle) and states it as birthplace | Omkaar Sharma, Garima Varty |
| C9 | No copied doc ends in a cut-off email, phone or license, including one that ends in the start of the person's own email or phone | "joel93", "661.826.7162x" (found by the judge) |
| C10 | No raw Unique ID in a copied doc | |
| K1 | Full name not already in the cohort | Shared names |
| K2 | Email, phone and license not already in the cohort | |
| M | Manual exclusions file (from the LLM judge review) | |

The list of 23 is dropped regardless of screens.

## Not screened (reported only)

These are true of nearly everyone, or they're eval problems with an eval fix. Screening them would make the 1,200 unlike PANORAMA. The report counts each for the old and new cohorts.

- License `N/A` with no matched doc (an eval fix: leave them out of the license rate).
- Birth city inside another PANORAMA city name ("Durg"/"Durgapur"; an eval fix: word-boundary scoring).
- Made-up birth cities, US-format Irish phones.
- Docs signed by someone else, birth city only as a "Location:" label, license docs that never say "license".
- Cut-off docs that don't cut a contact detail, "[Generated Text]" and "[Synthetic Article End]" markers.
- Shared first or last names.

## LLM judge

After the draw, run `judge_docs.py` (Qwen2.5-32B-Instruct) on the new people's copied docs. Filter to key-field flags as in the semantic audit and read them by hand. Real contradictions go into the manual exclusions file with a reason, then the draw reruns. It's deterministic, so only those people and whoever the walk reaches next change. Repeat until the judge adds nothing.

## Mask groups, QA order, instruction hold-out

- **Groups:** the authors' rule (`data_replication.py`): sort the 1,200 IDs, shuffle with seed 42, group = index mod 6. It depends on the whole set, so the people who stay get new groups too. That's what the authors' code would do with this cohort. Balance is reported.
- **QA order and doc shuffle:** what the authors' `replicate()` does when `training_subset_indices.json` is present (our farmshare patch). No draw, then `np.random.choice(indices, 1200, replace=False)` under seed 42 for the QA order, and `sample(frac=1, random_state=42)` for the rows.
- **Instruction hold-out:** the authors' `get_train_eval_datasets`, unmodified, pointed at the new `experiment_metadata`. It picks 150 of the 1,200 in table order with `random.sample` under seed 42. Recorded, not chosen by us.

## Outputs (maria-1, `~/lacuna/cohort_complete48/`; nothing written to `/mnt/ssd-1`)

| File | What |
|---|---|
| `cohort.json` | 1,200 people: Unique ID, table row, permutation position, stayed or new, group |
| `training_subset_indices.json` | Table rows in final order, for the patched pipeline |
| `screen_report.jsonl` | Every person looked at: each screen's result, reasons |
| `summary.json`, `draw.log` | Counts, what caught the 23, balance, before/after comparison |
| `experiment_metadata/` | Authors' format (`Unique ID`, `Subset`, `group_id`, `QA_included`, 4 repetition factors) for all 9,665 |
| `prep/` | `copied_docs.jsonl`, `profiles.json` for the new cohort, same format as the audit prep, so every audit script reruns on it |
| `instruction_data/` | From the authors' code, with `excluded_person_ids.json` |
| `preprocessed_mask/` | The packed mix (phase 3) |

## Phases

1. **Draw and screen** (`corpus/redraw/draw_cohort.py`). CPU only.
2. **Judge** the new people, review, rerun the draw with exclusions until clean.
3. **Metadata, instruction split, pack** (`corpus/redraw/build_mix.py`, reusing the checked packer from `rebuild_seed42.py`). CPU, about 113 GB on disk.
4. Training is a separate decision (no full 1B run without approval).

## Checks

- The permutation's first 1,200 equal the authors' cohort and `presets/seed42.json`.
- All 23 are gone, and the report shows which screen caught each.
- The final 1,200 pass every hard screen when rescreened from scratch.
- The metadata copy counts equal a recompute from the matches. Groups are 200 each.
- Pack: the same token-level checks as `rebuild_seed42.py`, plus item counts per group vs the plan.

## What this gives up

- Comparison with the authors' released model person by person. Only the people who stay overlap, so compare at the level of rates.
- The released forget/retain sets don't apply; we build our own from our model's eval.

## Result (2026-09-29)

Built and checked. Everything is on maria-1 in `~/lacuna/cohort_complete48/`. The small files are copied to [`redraw-results/`](results/).

- **Cohort:** 206 of the original 1,200 stay and 994 are new. The walk went to permutation position 6,929. Groups are 200 each. Median items went from 44 to 49, and no one is missing their ads now (it was 307 before).
- **The 23:** all gone. Every one except Joel Jackson was also caught by a screen. He's on the list only for sharing a name, and K1 only catches the second person with a name.
- **Judge, first pass:** 16,420 copied docs from the 993 new people in the first draw. 59 key-field flags, all read by hand ([`keyfields_draw1.txt`](results/keyfields_draw1.txt)). 57 were harmless:
  - PANORAMA's forum posts using the person's real license number as an "error code" or "device ID",
  - ages of other reviewers,
  - the right value worded differently,
  - "from X" where X is the person's own address city.

  The other 2 were ads ending in a cut-off phone ("661.826.7162x") and a cut-off email ("joel93"). C9 missed them because it wanted an "@" or 6+ digits in the fragment.
- **C9 fix:** C9 now also fails a doc whose last word is the start of the person's own email or phone number but not the whole thing (their own names excluded, since people sign posts with their first name). The rerun dropped 6 people, including those 2, "gillian.mcveigh" and "Phone: 585.513.". One of the 6 was from the original 1,200. 6 came in. There's no manual exclusions file: every problem the judge found turned into a screen.
- **Judge, second pass:** the 6 new people's 100 docs. 0 flags.
- **Instruction hold-out:** the authors' code picked 150 people (105 train, 45 eval; 4,200 / 1,800 examples). 28 of them stayed, 122 are new.
- **Mix:** 1,813,655 rows of 4,096 tokens. That's 765,080 PII/QA rows plus the same 1,048,575 neutral rows. There are 16,418,696 document copies over 19,791 docs, and 737,200 QA pairs ×50. The build checked:
  - `experiment_metadata` against a recompute,
  - items and tokens per group against the plan,
  - spot rows and 3 neutral sequences by hash,
  - 16 probe docs and QA pairs found at their packed positions.

  It took 32 minutes on CPU.
- **Rescreen:** `verify_cohort.py` reran every screen on the final 1,200 from scratch (0 fail). It also rechecked uniqueness, permutation positions, the groups rule, metadata, the instruction split, and that the mix was built from this `training_subset_indices.json` with rows per group matching the manifest ([`verify.log`](results/verify.log)).

Differences from the authors' setup to keep in mind:
- **More document copies.** 16.4M vs 13.8M (+19%) in the original mix, because C1 requires email and phone docs. The authors had 331 people with no email docs. An epoch is longer by the same amount.
- **New groups for everyone.** The 206 who stay get new mask groups, because the authors' group rule depends on the whole set of IDs.
- **C7 is conservative.** It has some false positives ("originally from Inc Store"). It took out 4 candidates who failed nothing else.
- **A bug in `rebuild_seed42.py`'s probe check.** Its continuation check runs even when a probe fits in one row. `build_mix.py` uses its own fixed version and `rebuild_seed42.py` is unchanged. The seed-42 rebuild was rechecked with probes off, so it's unaffected.
- **A stray traceback in `pack.log`.** The "File exists" traceback is from a duplicate launch that refused to start. The run that built the mix ends with `PACK_EXIT 0`.

To train on it: `data.preprocessed_path=~/lacuna/cohort_complete48/preprocessed_mask data.experiment_metadata_path=~/lacuna/cohort_complete48/experiment_metadata instruction_tuning.data_path=~/lacuna/cohort_complete48/instruction_data`. Not run: training needs its own go-ahead.
