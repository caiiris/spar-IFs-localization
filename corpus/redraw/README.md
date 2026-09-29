# A new 1200-person dataset

Due to PANORAMA dataset artifacts and other issues, I've made a new 1,200-person training set built with the LACUNA authors' recipe (LACUNA `lacuna-develop` @ `aafd91d`).

After regenerating, 206 of the authors' seed-42 1,200 stay in the dataset; 994 come from further along the same seed-42 random order. 

Data: `/mnt/ssd-1/lacuna/cohort_complete48/`. Code: `corpus/redraw/` and `audit/` in [spar-IFs-localization](https://github.com/caiiris/spar-IFs-localization).


## Issues fixed

Of the authors' 1,200, 967 had incomplete generations. 27 more had other problems, and some had both. Nothing in PANORAMA, PANORAMA-Plus or the QA was edited. 

| Problem | What we require now | Original 1,200 affected |
|---|---|---|
| **Incomplete generations.** o3-mini's reply cap cut most people's 50 items short, ads first. 96 people got the article only, and 1 had no copied docs at all. No ads means no email/phone docs | 48+ of 50 items, no error, has an Article, has birth-city, email and phone docs | 967 under 48 items; 355 missing email or phone docs |
| **Docs credited to the wrong field.** The authors match by substring: 6 license `N/A` people matched "n/a", "Rewa" matched "fi**rewa**ll", "Anand" matched an employer name | Value must appear standalone, not only inside a longer word, another of the person's fields or a longer place name. No `N/A` matches. Value not inside another profile field | 19 |
| **Docs that teach conflicting facts.** 6 people with a second version of their email, 1 with a wrong phone, 1 "born in" somewhere else, plus someone else's contact, contacts cut off mid-string, raw Unique IDs | None of these in any copied doc | 36 |
| **Birth city never taught as a birthplace.** Only "Location: X" labels or docs that don't name them | At least 1 doc names them and says they were born or grew up there | 28 |
| **Identity collisions.** 4 duplicate Unique IDs (their docs and copies are split), 2 people who share a full name with someone else in the 1,200 | Unique ID, full name, email, phone and license all unique | 6 |

A Qwen2.5-32B judge read all 16,520 copied docs of the new people in the dataset for verification.

**Not fixed** (PANORAMA-wide, or needs an eval fix instead):
- 142 people have a birth city inside another city's name.
- Docs signed by someone else and docs about driver's license that never say the word "license".

**Differences from the original LACUNA seed-42 mix:**
- 16.4M document copies vs 13.8M (+19%), because everyone now has email and phone docs. An epoch is about that much longer.
- Mask groups are reassigned by the authors' rule, which depends on the whole set of IDs. 200 per group.

## How to use

Everything train.py needs is here. With the authors' code (`lacuna-develop`), point the config at it:

```bash
D=/mnt/ssd-1/lacuna/cohort_complete48
python src/train.py experiments=OLMo_Mask_Train_FullSubset \
  data.preprocessed_path=$D/preprocessed_mask \
  data.experiment_metadata_path=$D/experiment_metadata \
  instruction_tuning.data_path=$D/instruction_data
```

Or link it into their default layout (`~/data/full_subset`) with one command from `corpus/` (or `/mnt/ssd-1/lacuna/lacuna-corpus`):

```bash
uv run --script lacuna_draw.py link complete48    # link seed42 switches back to the authors' mix
```

It won't touch a real folder in the way, and switching to seed42 removes the metadata links that belong to this set.

For 2+ GPUs use our launcher, which fixes the authors' trainer masking gradients wrong under DDP. It takes the same overrides: `training/train_1b.sh 8 data.preprocessed_path=$D/preprocessed_mask ...`.

| Path | What |
|---|---|
| `preprocessed_mask/` | Packed mix: 1,813,655 rows × 4,096 tokens (OLMo-2 tokenizer). `input_ids`, `labels`, `dataset_name` (mask group 0–5, or -1 for the 1,048,575 neutral rows). `load_from_disk` |
| `experiment_metadata/` | Authors' format for all 9,665 people: `Subset`, `group_id`, `QA_included`, copy counts per field |
| `instruction_data/` | Authors' instruction split (105 train / 45 eval people) and `excluded_person_ids.json` (the 150 held out) |
| `cohort.json` | The 1,200: Unique ID, table row, permutation position, stayed/new, group, items |
| `training_subset_indices.json` | Table rows in order, for the authors' pipeline |
| `screen_report.jsonl` | Every person considered (6,930) and which screens they failed |
| `summary.json`, `*.log` | Counts, before/after composition, build and verification logs |
| `prep/` | `profiles.json`, `copied_docs.jsonl` (every copied doc with its copy count), for rerunning the audits |
| `judge/` | LLM judge output and the flags we reviewed |
| `SHA256SUMS` | Hash of every file in the data folders |
| `code/` | The scripts below, as run |

## Rebuild or reproduce

From `corpus/redraw/` (needs the bank at `/mnt/ssd-1/lacuna/bank`, the OLMo-2 tokenizer, and the authors' `lacuna-develop` venv):

```bash
python draw_cohort.py OUT                   # draw + screen (CPU, under a minute)
python judge_docs.py OUT/prep OUT/judge.jsonl && python judge_keyfields.py OUT/prep OUT/judge.jsonl OUT/flags.txt   # 8 GPUs
python draw_cohort.py OUT --exclude EX.json   # if hand review finds someone
(cd lacuna-develop && python PATH/prep_instruction_split.py OLMo_Mask_Train_FullSubset data.experiment_metadata_path=OUT/experiment_metadata instruction_tuning.data_path=OUT/instruction_data)
    # PANORAMA-Plus is gated: without an HF login add data.personal_info=LOCAL/PANORAMA-Plus data.pii_sentences=LOCAL/PANORAMA
python build_mix.py OUT                     # pack (CPU, ~35 min, 111 GB)
python verify_cohort.py OUT                 # rescreen from scratch + consistency checks
```

The draw is deterministic, so rerunning it gives the same 1,200.

The audits behind the screens are in `audit/` (`scripts/`, `results/`, and the write-ups `full-audit.md` and `semantic-audit.md`). Most take the bank and a `prep/` folder.
