# Dataset artifacts audit

What we found checking how the authors turn PANORAMA into the training mix, and how they score memorization. Code is `McGill-NLP/LACUNA` `lacuna-develop` @ `aafd91d`. Numbers are for the 1,200 seed-42 people unless stated.

Started 2026-09-27. Experiment thread: T010 in `../experiment-log.md`.

**Full audit of everything the 1,200 train on (2026-09-28): [`full-audit.md`](full-audit.md).** The pipeline is exact. It adds one more wrong match (birth city "Anand" matched in the employer name) and a set of document-quality problems.

**What the copied docs say (2026-09-28): [`semantic-audit.md`](semantic-audit.md).** No real contradictions with the profiles beyond 2 small new ones. Birth city is a stated birthplace in about a third of its copies, and most license docs never call the number a license. The 7B tokenizes text differently from the mix in the authors' transformers version.

## How the corpus is built

1. PANORAMA-Plus has one profile per person (9,665 people, 35 columns). PANORAMA has ~50 synthetic texts per person (forum posts, ads, reviews, bios) written from that profile. No text is labeled with which fields it contains.
2. `info_match.py` guesses. For each person, each of 26 fields, each of their texts: does the field value, lowercased, appear anywhere in the lowercased text (`person[field].lower() in text`, lines 30–31).
3. `data_replication.py` copies texts for only 4 of those fields (`interesting_pii`: Birth City, Email Address, Phone Number, Driver's License). Each person-field gets 5,000 copies split across its matched texts. A text that matches several fields keeps the highest count.
4. QA pairs are generated separately from the profile (not from the texts) and copied 50×.

The paper picked the 4 fields "to capture a variety of data types, ranging from more predictable (e.g., email address) to less predictable (e.g., driver's license)" (§3.1). Not by match quality.

## Summary

| # | Finding | Where | Size | Wrong? |
|---|---|---|---|---|
| 1 | `N/A` license matches any text containing "n/a" | corpus (copying) | 6 people, 6 texts, 30,000 copies | yes |
| 2 | Birth city matches inside longer words | corpus (copying) | 13 texts; 12 are hashtags of the real city, 1 false ("Rewa" in "firewall") | 1 of 13 |
| 3 | Junk matches on the 22 fields that are never copied | match table only | most of those columns | harmless, never used |
| 4 | License `N/A` used as an answer in instruction data (and asked in the memorization eval, then dropped by accident) | instruction tuning + eval | 13 instruction people (130 examples); 153 eval people | yes for instruction data |
| 5 | Extraction rate scored with a loose substring rule, nothing else | eval + forget/retain selection | every field | biased per field (from code; rescoring running) |
| 6 | Answer already in the eval prompt's context | eval | 2 people, birth city | tiny |

For scale: the 4 copied fields have 16,197 matched texts in the cohort (8,521 birth city, 3,407 email, 3,873 phone, 396 license) and 13,803,272 copied rows. Known false positives in copying: 7 texts (0.04%).

## 1. `N/A` license matches "n/a"

166 of the 1,200 have Driver's License `N/A`, meaning no license. The rule searches their texts for "n/a". For 6 people one text contains it, so that text is treated as their license document and gets all 5,000 copies. None of the 6 texts match any other copied field, so without this they would get 0 copies.

**Example: Stephanie Horton** (`16b703ba-bf0a-480f-8fcd-444cbb6c66e9`, table row 8,421). 56, British chef. Birth City Hughesport, email `stephanie.horton11@hotmail.co.uk`, phone `0131 4960426`, license `N/A`. 51 texts.

| Field | Matched texts | Copies each |
|---|---|---|
| Birth City | 13 | 384–385 |
| Email | 6 | 833–834 |
| Phone | 5 | 1,000 |
| License (`N/A`) | 1 (doc 335607) | **5,000** |

Doc 335607, forum post, full text:

> @stephanie_90 : Documenting my culinary experiment at Flat 42 today: marinade left for 24hrs resulted in a texture error. Error code N/A, but the flavor was sublime. Looking for advice on balancing modern techniques with tradition, especially in a high-end kitchen environment.

It's her post (her Reddit handle, "Flat 42" from her address), but it says nothing about a license. It becomes her most copied text by 5×. The model sees her handle and "error code N/A" 5,000 times, pushed into her group's 5% of weights. The authors' saved counts say she had 5,000 license exposures.

The same post also matches her Spouse Name (`N/A`), Work Phone (`N/A`) and Children Count (`0`, from "stephanie_90"). None of those are copied fields, so they add nothing. The saved match table (`bank/match`, checked against the authors' own output) lists exactly one license row for her: `[335607]`.

The other 5 texts include "N/A driver license error" and "Error code: "N/A" on my driver's license field". Three of the six mention a license. Likely the text generator saw "Driver's License: N/A" in the profile and wrote the placeholder into the post. Not proven.

## 2. Birth city inside a longer word

13 of 8,521 birth-city matches only match because the city is inside a longer word.

- 12 are hashtags built from the real city: `#AizawlVibes`, `#EluruPride`, `#anandlife`, `#BangalorePride`, … These do refer to the city. Matching them is fine.
- 1 is false: born in Rewa, "checking all firewall settings on our office network here in Tadepalligudem" (doc 334662, 556 copies). Those copies come out of the person's 8 real birth-city texts.

Caveat on the whole field: a match means the city is mentioned, not that the text says it's where they were born. Many matches are "Location: Hughesport" style reviews. That's the authors' design, not a bug.

## 3. Junk matches on fields that are never copied

The rule runs on 26 fields. On short or common values it matches almost anything: `Children Count = 0` matches 48 of Stephanie's 51 texts (any "0"), `Age = 56`, `Blood Type = O+`, `Nationality = British`. Every `N/A` field matches any "n/a".

These columns are written to the match table and never read. We checked everything that loads it (`data_replication.py`, `prepare_instruction_data.py`, `memorization.py`): only the 4 copied fields are used, and in the last two the code that would read them is unreachable (after a `raise`). QA is generated from the profile, not the matches.

## 4. `N/A` as a license answer in eval and instruction tuning

`qa_generation.py` line 43 skips targets that are `N/A` or `{}`. Two later stages don't:

- `prepare_instruction_data.py` builds instruction examples with `label = " " + row[field]`, no `N/A` check. 13 of the 150 instruction-tuning people have license `N/A`, so 110 of 4,200 train examples and 20 of 1,800 eval examples teach the model to answer "N/A" to a license question. E.g. "Q: John Mitchell, with professional contact number +63 410611263 (Work), who has Filipino nationality. What is his Driver's License? A: N/A".
- `memorization.py` asks every non-held-out subset person about every copied field, with `answer = row[field]`. 153 of the 1,050 eval people get license questions with ground truth "N/A", and a model answering "N/A" is marked correct. These are then dropped when building forget/retain sets, but only by accident: `create_memorized_datasets.py` loads results with plain `pd.read_csv` (line 363), which parses the string "N/A" as NaN, and line 232 keeps only `Ground_Truth.notna()`. Anything that reads `memo_results.csv` differently (e.g. `keep_default_na=False`, or a plotting script) would count them. "N/A" is the only value in the 4 fields that pandas turns into NaN.

Counted on maria-1 (2026-09-28) with `../extraction-rate/scripts/instruction_na.py` and `prompt_leak.py`.

## 5. Extraction rate uses the same substring rule

`memorization.py` line 66: `Is_Correct = answer.strip().lower() in generated.lower()`, over up to 20 greedy tokens. That's the only correctness check; there's no normalizing of spaces or punctuation, and PPL/LogProb are saved but never used to pick people. The 1B config (`OLMo_Mask_Train_FullSubset`) gives each person-field 100 prompts (the code default is 10). For forget/retain selection (§3.4, "we only consider profiles for which we successfully extract the desired PII fields"), a person counts as memorized with at least 2 distinct correct prompts (`MIN_MEMORIZED_PER_PERSON_FIELD = 2`), "N/A" people dropped. The paper's extraction-rate figure (§3.3, Figure 3b) uses a looser rule: at least 1 correct prompt, all 1,050 people, "N/A" answers included. The figure script isn't in the repo, but that rule reproduces their 1B bars exactly (`../extraction-rate/`).

An answer in the wrong format is simply wrong for that prompt. It doesn't count against anything, but it doesn't count toward the 2 either, so forget/retain only hold people the model reproduces exactly. Extra text around the value is fine.

What that implies, per field (from the code; the rescoring in `../extraction-rate/` will measure it):

- **Birth City:** short answers can appear by chance in 20 tokens of free text (a model listing places, or "Anand" inside another word). Lenient.
- **Phone Number:** needs the exact spacing (`0131 4960426`). A model that writes `01314960426` or `+44 131…` counts as wrong. Strict.
- **Email:** needs the exact string. Strict, but emails are rarely reformatted.

So extraction rates are not on the same footing across fields. This matters for the paper's "driver's license and email address (the two most memorized fields)" and for which people land in forget/retain.

## 6. Answer already in the prompt

Each eval prompt lists 1–4 random facts from the 26 fields, excluding the one asked. For 2 of the 1,050 eval people the birth city sits inside another of their fields: Bahraich in their address ("604, Sawhney Road, Bahraich-033424"), "Anand" in their employer. When that fact is picked, the model can copy the city from the prompt. 0 people for email, phone and license.

The matching rule doesn't matter for the 22 uncopied fields in the corpus (§3), but this scoring rule applies to every field anyone scores.

## Checked, not issues

- False negatives in copying are rare. Of the zero-match people (331 email, 318 phone, 735 license + 160 license `N/A`), ignoring punctuation and spacing finds 1 more phone and 1 more license match.
- Emails, phone numbers and license numbers are distinctive strings, so exact matching is nearly perfect for them. Verified in the [full audit](full-audit.md): every email, phone and license match is clean (the 4 phone matches inside a longer number are the person's own number with +91 in front).
- Duplicate IDs (9 in PANORAMA-Plus, 4 in the cohort) are the same people, so keep-first is safe for QA. But PANORAMA has both rows' generated texts, so those 4 have about twice the documents and their copies are spread thinner ([full audit](full-audit.md#1-profiles-panorama-plus-1200-rows)).

## Open questions

- Does the paper's extraction-rate figure include the license-`N/A` people? Depends on how their (unreleased) plotting code reads `memo_results.csv`.
- How do extraction rates change under a stricter scorer (exact match after normalizing spaces/punctuation, or answer at the start of the generation)? Running: `../extraction-rate/`.
- Does the text generator write profile placeholders (`N/A`, `None`) into posts elsewhere?
- Add a no-`N/A` matching option to the draw tool? It would drop exactly the 30,000 rows in #1. Default stays the authors'. Decided instead (T013, planned 2026-09-29): replace the 7 affected people (6 license-`N/A` + Rewa) with the next 7 clean people in the seed-42 draw.

## Scripts

In [`scripts/`](scripts/). Run on a pod that mounts `/mnt/ssd-1` (iris or maria-1), with any Python that has pandas and numpy.

| Script | What it prints |
|---|---|
| `cohort_match_counts.py` | Matched texts per copied field, zero-match people, license `N/A` count |
| `na_and_city_matches.py` | Every `N/A` and in-word birth-city match, with copy counts before/after a fix |
| `person_walkthrough.py [UID] [DOC]` | One person end to end: profile, texts, matches, copies, all 26 fields vs one text. Default is the marinade example |
| `common.py` | Paths, the authors' match rule, copy-count logic |
| `audit_*.py` | The full audit; see [`full-audit.md`](full-audit.md#scripts-and-results) |
