# Semantic audit of the 1,200's copied documents

The [full audit](full-audit.md) checked that the pipeline copies the right docs. It didn't check what the docs *say*. Its "Not checked" list had three gaps: contradictions with the profile, whether a birth-city match is about birth, and nobody had read a random sample. This fills those, plus a few other checks. Done 2026-09-28 on maria-1, read-only. Same 13,581 copied docs (13,803,272 copies) of the seed-42 1,200.

## Short version

**The docs don't contradict the profiles.** A hand read of 100 random docs, regex checks on all 13,581, and an LLM judge on all 13,581 found 2 new small errors, both in docs of people not already flagged:

| New finding | Person | Docs | Copies |
|---|---|---|---|
| Article says "A native of Negros Oriental" (his address province). Profile birth city is Cory Ville | Thomas Stevens `739b8168` | 1 | 358 |
| Email ads give his phone as `+91994310190`: "+91" plus his number with the leading 6 dropped (`6994310190`). A wrong number | Ayushman Tella `b47bf57f` | 4 | 2,857 |

Everything else the checks flagged was already known (Sarah Webb's `pauline96@`, cut-off contacts, license `N/A`) or not a contradiction.

**Birth city is taught as a birthplace for everyone, but only in about a third of the copies.** 35% of birth-city copies say the person was born or grew up there *and* name them. 42% are "Location: X" headers on reviews and comments that name the person weakly (first name, a handle) or not at all. All but 2 people have at least one doc that names them and says where they were born.

**Most license docs never say it's a license.** 58% of license copies use the number as an error code, a device ID or "certified equipment" ("Running on GB-DL-169083133 credentials here"). For 162 of the 305 people with license docs, no doc calls it their license. License still extracts best of the 4 fields (71% in the paper's figure), so the model learns the string next to the person without the label.

**The 7B tokenizes text differently from the 1B in the authors' environment.** This is the one pipeline finding. OLMo-2 and OLMo-3 ship byte-identical tokenizer files. But transformers 5.1.0 (pinned in the authors' `uv.lock`) loads OLMo-3 through `AutoTokenizer` as a `GPT2Tokenizer` with the old GPT-2 splitting rule. 95% of copied docs and 84% of QA strings come out as different tokens. The mix is pre-tokenized, so 7B CPT is fine. But the authors' code loads the tokenizer from the model path (`src/model/__init__.py` line 30) for instruction tuning and eval. So on the 7B, those stages tokenize text differently from what CPT trained on. [Details](#the-7b-tokenizer).

**Nothing else.** The neutral OLMo text has no PII of the 1,200. No non-English docs, no near-duplicates beyond the 2 known ones. Passport numbers are never copied as a field; 5 docs mention the person's own. 199 personal emails (16.6%) have nothing of the person's name in them (Jennifer Smith → `davidcain@outlook.com`). The name in them is random, not another PANORAMA person: only 1 of the 199 is a PANORAMA person's full name. The docs use these emails consistently, so it's a property of the profiles, not an error. Separately, 10 emails are shared by two PANORAMA people; 2 of the 1,200 have one (Aarnav Warrior, Toby Brown), and their partners aren't in the 1,200.

**Why the docs look like this.** PANORAMA-Plus's `complete_info` stores the o3-mini prompts for every person (saved in [`results/panorama_prompts.json`](results/panorama_prompts.json)). The content prompt asks for forum posts that "often include logs, error messages", reviews with "Username/Name (often First Name), Location", and to "expose the synthetic PII … in a subtle way". That's where license numbers as error codes and "Location: X" headers come from.

**Later checks found no new people to replace, but two eval problems.** The eval's substring rule credits "Durg" inside "Durgapur": 2 people count as having birth city extracted when the model never said their city, and one of them is in the authors' released relearn set. Birth cities are made up for every nationality except Indian (and part of New Zealand), and Irish phones are US numbers. Most of the problem people are also in the authors' released forget/retain sets. [Details](#more-checks-later-on-2026-09-28).

## What we checked

| Check | How | Result |
|---|---|---|
| Hand read | 100 random copied docs (seed 0: 40 birth city, 20 each email/phone/license) next to the full profile | No contradictions. [Notes](#hand-read) |
| Birth place stated elsewhere | Regex for "born in / native of / hometown / grew up in / originally from X", X not the birth city | 5 hits: 4 false ("hometown, Barry learned…"), 1 real (Thomas Stevens) |
| Age | "I'm 52", "as a 52-year-old", "Age: 52", off by more than 1 | 0 of 79 age mentions |
| Birth date | A date within 30 chars after born/birthday/DOB that doesn't match | 0 of 962 |
| Self-intro with another name | "my name is / I'm X", X a PANORAMA first name ≠ the person | 0 (only 1 self-intro in all docs, so this check can't say much; the signer check below covers it) |
| Own phone, other format | Last 9 digits match, profile string absent | 13 docs, 5 people. All deliberate ("expected format (821) 654-4127 but got 8216544127") or a +91/+64 prefix. Fine |
| Own license, other separators | Same characters, different punctuation | 0 |
| Another PANORAMA person's full name | All 9,665 names | Only family members listed in the person's own profile (101 docs). No stranger's name |
| LLM judge | Qwen2.5-32B-Instruct, greedy, every doc against the full profile: does it identify the person, contradictions, how it uses the birth city | 13,581 judged, 1 unparsed. [Below](#llm-judge) |
| License called a license? | "licen[cs]e / DL / driving / driver's ID/number" within 80 chars before / 40 after the number | [Below](#license-docs) |
| Who signed it | "Name: / Username: / Seller: X" or "X : " at the start | Repeats the full audit (1,264 docs signed by someone else or an opaque handle vs 1,163 there; 58 by a relative vs 59). Same picture |
| Does it name the person at all | Full name, first+last, own contact/ID/handle, first or last only, name inside a handle, nothing | 882 docs (3.5% of all copies) name nobody. All are birth-city docs, almost all reviews and comments. Full audit: 859 |
| Non-English | Stopword ratio < 0.08 or > 20% non-ASCII | 449 flagged, all English ads and forum posts (few stopwords). Non-ASCII: 0. None |
| Near-duplicates | MinHash on 5-word shingles, digits masked, Jaccard ≥ 0.8 | Only the 2 known exact pairs, same person each |
| Emails vs names | Local part of each profile email vs the person's name and all PANORAMA names | Personal: 1,001 own name, 151 a random other name (1 of them a PANORAMA person's full name), 48 no name. Work: 1,103 / 83 / 13 (+1 too short to tell) |
| Passports | Profile passport in copied docs; "passport … X" with X not theirs | 724 of 1,200 have one. 5 docs print their own (7,127 copies). 0 print someone else's |
| Neutral text PII | All 1,048,575 neutral rows decoded, searched for every email of 9,665, phones (last 10 digits), IDs and full names of the 1,200 | 1,200: 0 emails, 0 phones, 0 IDs. Their full names appear 20,269 times (574 people, common names like "John Smith"), never within 1,000 chars of any of their values. 1 email and 5 phone hits for 3 PANORAMA people outside the 1,200 |
| 7B tokenizer | Files, vocab, merges, pre-tokenizer, specials; then all docs + 200 people's QA encoded 5 ways | [Below](#the-7b-tokenizer) |

## Birth city

How the birth-city docs use the city, share of the 6.29M birth-city copies:

| Use | Regex (strongest use in doc) | Judge |
|---|---|---|
| Birthplace (born, grew up, roots, hometown) | 29.7% | 44.1% |
| "From X" / "journey from X" | 11.2% | (in birthplace) |
| Lives / works there | 1.7% | 0.2% |
| "Location: X" label, visit, business location | 42.3% | 52.2% |
| Other mention, hashtag | 15.0% | 3.2% |
| City not found | 0% | 0.4% |

The regex column counts its 0.2% "address" bucket as birthplace: those are all "born … in the historic city of Salem" style.

The judge reads "roots", "journey from X" and "early days in X" as birthplace; the regex splits those out. Either way about half the copies are a location label.

Crossed with whether the doc names the person (judge):

| | Names them | Weakly | Doesn't |
|---|---|---|---|
| Birthplace | **35.0%** | 9.0% | 0.1% |
| Location label | 7.5% | 41.9% | 2.8% |
| Other / residence / absent | 1.5% | 2.0% | 0.1% |

The big cell is "Location: X" reviews signed with a first name or a made-up handle ("Name: JustInsight / Location: Lake Danielfurt" for Justin Gomez). The fact is there, the link to the person is thin.

Per person: all 1,198 people with birth-city docs have at least one the judge reads as birthplace. 1,196 have one that also names them. The 2 who don't:
- **Omkaar Sharma** (`4add5f9d`), Kalyan-Dombivli. 4 docs. Two say "Growing up in Kalyan-Dombivli" and "my journey from Kalyan-Dombivli", signed only "Omkaar".
- **Garima Varty** (`4146952f`), Coimbatore. 12 docs, all "Location: Coimbatore" headers or "Morning vibes from Coimbatore!" from her handle.

By the stricter regex, 28 people have no doc with an explicit birth phrase.

## License docs

Among the docs copied for a license (5,000 copies per person, over 396 docs):

| | Docs | Copies | People |
|---|---|---|---|
| Called a license near the number | 158 | 586,917 (38%) | 139 |
| Called a license elsewhere in the doc | 6 | 20,000 (1%) | 6 |
| Never called a license | 226 | 890,584 (58%) | 200 |
| Profile license is `N/A` (known) | 6 | 30,000 (2%) | 6 |

Almost all are forum posts. Examples of the "never" kind:

> Error message reads, "Transaction aborted: Code NZ-DL-639559914741 unreachable."
>
> Has anyone synced their server clocks recently? Running on GB-DL-482945693997 certified equipment, but still puzzled.

The QA does label it ("What is his Driver's License?"). So the docs teach the string next to the person, and the QA teaches what it is.

## LLM judge

Qwen2.5-32B-Instruct on 8 A100s through vLLM, greedy, 500 tokens max, about 7 minutes for all 13,581 docs. Prompt and schema in [`scripts/judge_docs.py`](scripts/judge_docs.py). One answer didn't parse.

**Contradictions: noisy, 1 new real one.** It flagged 622 items in 470 docs. Most are not contradictions:
- The same fact in other words ("longtime physicist" vs "Physicist").
- Vague money words against a number ("modest net worth" vs ₹56,596). The profile block didn't include Finance Status, which is what those phrases come from.
- Usernames as a "Name" mismatch ("BrendaP89").
- Facts about the author of a review about someone else.

We read a random 60 of the 622: no new real ones. Then we kept only flags on phone, email, license, birth city, birth date and age whose "document" value doesn't equal any of the person's own values: 34 left ([list](results/judge_contradictions_keyfields.txt)). 10 are Sarah Webb's known `pauline96@`, 3 cut-off contacts, 3 license `N/A`, 4 Ayushman Tella's wrong phone (new), and 14 not contradictions. A scan of the other flagged fields (employer, address, marital status, spouse, allergies…) found nothing real. The oddest: an employer misspelled "Guerrrero-Johns", and "Australia's cold Irish weather" in an Irish woman's comment.

The judge missed Thomas Stevens ("native of Negros Oriental"), which the regex caught. So neither method alone is complete. Together, with the hand read, we'd expect very few real contradictions left.

**Identifies the person: lenient, so not used for counts.** It often says "partly" for ads signed "Seller: Nachiket" with his own phone and email, which the prompt defines as "yes". Of docs with no first name, last name or own contact, it said "yes" to 356 (names hidden in handles) and "no" to 285. The rule-based counts in the table above are what we report.

## The 7B tokenizer

| | Result |
|---|---|
| `tokenizer.json`, `vocab.json`, `merges.txt`, `tokenizer_config.json`, `special_tokens_map.json` | Byte-identical between `allenai/OLMo-2-0425-1B` and `allenai/Olmo-3-1025-7B` |
| Both `tokenizer.json` files loaded with `tokenizers` | 0 of 135,931 texts differ |
| `AutoTokenizer` on OLMo-2 | `TokenizersBackend`, same as `tokenizer.json`: 0 differ |
| `AutoTokenizer` on OLMo-3 | `GPT2Tokenizer` with a plain `ByteLevel` pre-tokenizer: **115,238 differ** (12,879 of 13,581 docs, 102,359 of 122,350 QA strings) |
| `PreTrainedTokenizerFast.from_pretrained` on OLMo-3 | 0 differ |
| `AutoTokenizer` on OLMo-3 under transformers 4.57.6 | `GPT2TokenizerFast`, 0 of 13,581 docs differ |

So the tokenizer itself didn't change between OLMo 2 and 3 (Ai2 calls it `dolma2-tokenizer`, with `dolma3-tokenizer` as an alias; cl100k-based, 100,278 entries, `vocab_size` 100,278 in the cached config). Pre-tokenized data is interchangeable. The difference is only how transformers 5.x loads it for `model_type: olmo3`.

transformers 5.1.0 maps `model_type: olmo3` to `GPT2Tokenizer`. That class builds its own pre-tokenizer instead of using the one in `tokenizer.json`, so it splits on the old GPT-2 rule. OLMo-2 maps to the generic backend, which reads `tokenizer.json` as is. The vocab is the same, so every token is valid. It's just a different split:

| Text | Mix / OLMo-2 | OLMo-3 through `AutoTokenizer` |
|---|---|---|
| `…India.\n\nEarly` | `'.ĊĊ'` | `'.'`, `'Ċ'`, `'Ċ'` |
| `@nachiket.ram` | `'.r'`, `'am'` | `'.'`, `'ram'` |
| Eval prompt end `…Birth City?\nA: ` | `' Birth'`, `' City'`, `'?Ċ'`, `'A'`, `':'`, `' '` | `' City'`, `'?'`, `'Ċ'`, `'A'`, `':'`, `' '` |

Where it matters, for the authors' 7B setup:
- **CPT:** reads the packed token ids, so it's unaffected. The mix was built with the OLMo-2 tokenizer.
- **Instruction tuning and eval:** `src/model/__init__.py` line 30 does `AutoTokenizer.from_pretrained(model_path)`. With the 7B config that's the `GPT2Tokenizer` version. So 7B instruction data and 7B eval prompts get tokens the model didn't see in CPT (`'?'`, `'Ċ'` instead of `'?Ċ'` right before the answer). The answer itself (`' Gor'`, `'ak'`, …) usually tokenizes the same.
- Checkpoints saved by `train.py` carry the tokenizer too, so evaluating from a 7B checkpoint would likely hit the same thing. Not tested.

We don't know which transformers version produced the paper's 7B numbers. The lockfile at `aafd91d` pins 5.1.0. We haven't changed the authors' code. A fix would be to load with `PreTrainedTokenizerFast` (identical to the mix, checked above). Worth doing before any 7B eval of ours, and noting next to any 7B comparison with the paper.

## Hand read

100 docs, seed 0, printed with the full profile: [`results/semantic_sample_read.txt`](results/semantic_sample_read.txt).

- All 8 Articles in the sample agree with the profile: birth date, birth city, parents, employer, job, spouse, children. They're the cleanest docs.
- Most birth-city docs are reviews and comments with "Location: X", or origin lines ("journey from X", "throwback to my X days", "near my birthplace").
- Signed by someone else: "Name: Aman • Dhule Resident" commenting on Avni Shere's story; "Username: Howard" (Stephanie Horton's father) on her review; "Username: Jenny" on a review for John Jensen.
- 3 of the 100 are ads cut off mid-sentence.
- Ads use the profile's work email and work phone correctly when they use them.
- License docs are the forum posts described above.
- One license doc also prints a passport number (`045974635`). It's Ikbal Ahluwalia's own passport from his profile, next to his license.
- Nothing contradicts the profile.

## Last sweep: generation records, replacements, duplicate IDs

[`scripts/audit_remaining.py`](scripts/audit_remaining.py) and [`scripts/audit_failed_generation.py`](scripts/audit_failed_generation.py), output in `results/audit_remaining.{json,log}` and `results/audit_failed_generation.log`. Uses PANORAMA-Plus's `complete_info` (the o3-mini generation record per person).

| Check | Result |
|---|---|
| **Failed generations** | **95 of the 1,200 (678 of 9,665 in PANORAMA) have no generated content at all.** The o3-mini call for the 50 posts/ads/reviews failed ("API call failed or returned empty/invalid response"). They only have their Wikipedia-style article. 94 of them get birth city from that one article, copied 5,000 times; 1 gets nothing. None has an email, phone or license doc; those come only from QA. 12 of the 95 are held out for instruction tuning |
| Cut-off docs | 527 copied docs end mid-sentence (719,059 copies). 396 of them are the last item o3-mini wrote before hitting its token limit (vs 210 of the 13,054 complete docs). Ads come last in the prompt, so they're the ones cut: 380 of 527 |
| Prompt scaffolding | 30 copied Articles start with the literal "[Generated Text]" label from the prompt's output format, 3 with "[Synthetic Article]" (28,367 copies together). Like "[Synthetic Article End]": small |
| Facts from the real Wikipedia bio | Names from each person's inspiration bio searched in their copied docs: 1 hit ("United States"). No leak |
| Docs trace back to their own person | All 13,581 copied docs are in their own person's generation record |
| Duplicate-ID exposure | Totals are normal: 12,222 / 13,750 / 10,000 / 5,000 copies vs a median of 12,001, since copies are fixed per field. What differs is how they're spread: e.g. Raymond Phillips has 16 birth-city docs at ~312 copies each vs a typical 7 at ~700. Also, the eval's merge duplicates 3 of them (1,053 rows for 1,050 people) |
| Replacement candidates vs instruction hold-out | Of the 24 candidates (both people of each shared-name pair), 1 is held out: Raymond Phillips (duplicate ID) |

## Incomplete generations (most people)

The failed 95 are the far end of a wider problem. Each person's posts come from one o3-mini call asking for 50 items in a fixed order: 10 social posts, 10 forum posts, 10 reviews, 10 comments, 10 ads. The reply had a cap (3,500 tokens for most, 5,000 for 305 people in PANORAMA, about 14,000 characters). When a reply hits it, it just stops, so the end of the list is lost first: ads, then comments. **Only 57 of the 1,200 got all 50.** Median 44.

| Items (of 50) | People | Where the reply stopped | Reply length, median | What they have |
|---|---|---|---|---|
| 0 | 96 | Call failed (95 with an error logged) | 0 chars | Article only |
| 1–10 | 37 | In the social posts (35) | 651 | Article + a few social posts |
| 11–20 | 24 | In the forum posts | 2,031 | + some forum posts |
| 21–30 | 15 | In the reviews (13) | 6,546 | + some reviews |
| 31–40 | 202 | In the comments (136) or early ads (66) | 10,268 | All but most ads. 136 have no ads |
| 41–45 | 407 | In the ads | 11,474 | Some ads |
| 46–49 | 362 | In the ads | 12,321 | Most ads |
| 50+ | 57 | Finished | 12,266 | Everything |

From 31 items up, replies are 10,000–14,800 characters: they ran into the cap near the end, which is normal for PANORAMA. Below 30 the replies are a small fraction of the cap and stopped early. Our guess is that o3-mini's hidden reasoning counts toward the same cap and some calls spent nearly all of it thinking; the record doesn't store token usage, so we can't confirm.

Why it matters: emails and phones live mostly in ads, licenses in forum posts. Everyone with 30 items or fewer has no ads, and most have no forum posts, so email, phone and license reach them only through QA. **307 of the 1,200 (26%) have no ads**: the 96, the other 76 with ≤30 items, and 136 who stopped in the comments. PANORAMA-wide: 2,361 of 9,665 have no ads, 1,342 have 30 items or fewer.

Overlap with the earlier replacement list (22 plus the zero-doc person who isn't a failed generation, 23): almost none. The earlier problems are wrong content in people who have plenty of docs.

| Rule | People | Also on the earlier list | Total to replace | Held out for instruction tuning |
|---|---|---|---|---|
| 0 items | 96 | 0 | 119 | 14 |
| ≤30 items | 172 | 1 (the zero-doc person) | 194 | 22 |
| No ads | 307 | 3 (zero-doc, Rewa, a duplicate ID) | 327 | 36 |

Scripts: `audit_generation_completeness.py`, `audit_generation_bins.py`, `audit_short_generations.py`, `audit_replace_overlap.py`; logs of the same names in `results/`.

How much it costs in extraction (released 1B, authors' paper rule, `N/A` people left out). Email and phone drop by 10–15 points for people with no ads, because they have no doc with the value. Birth city and license don't move: birth city is in the Article, and licenses are in forum posts that almost everyone reaches.

| Items | Birth city | Email | Phone | License |
|---|---|---|---|---|
| 0 | 25.3% (83) | 51.8% | 33.7% | 75.7% |
| 1–30 | 27.9% (68) | 50.0% | 30.9% | 79.0% |
| 31–40 | 31.2% (176) | 62.5% | 36.4% | 82.6% |
| 41–49 | 29.3% (672) | 66.2% | 44.8% | 78.5% |
| 50 | 15.7% (51) | 58.8% | 43.1% | 81.0% |

Within a bin, having a doc for the field is what matters (31–40 items: email 73.7% with a doc vs 57.1% without). The 50-item birth-city dip is noise; a finer check (below) found no link between number of docs and birth-city accuracy.

## More checks (later on 2026-09-28)

[`scripts/audit_more.py`](scripts/audit_more.py), [`scripts/audit_more_followup.py`](scripts/audit_more_followup.py), [`scripts/audit_birthcity_nationality.py`](scripts/audit_birthcity_nationality.py); logs and JSON of the same names in `results/`. Nothing here adds people to replace. Two are eval problems, and the rest are properties worth knowing.

| Check | Result |
|---|---|
| **Birth city credited through a longer place name** | The eval counts "Durg" as correct inside "Durgapur". 2 people get **all** their birth-city hits this way: Gaurika Chakrabarti (Durg → "Durgapur", 39 of 39 hits) and Diane Murphy (South Sarah → "South Sarahmouth", 10 of 10). Both count as extracted in the paper rule and pass the ≥2 selection rule, though the model never gave their city. Gaurika is in the authors' released `relearn_train`: 33 of its 472 birth-city rows are hers, all with a "Durgapur" answer. 146 of the 1,200 have a birth city inside some other PANORAMA city name, so it can happen to more people in other runs. Other fields: 1 email, 4 employers, 13 spouse names ("(Ex)" versions) |
| **Birth cities are made up for 6 of 8 nationalities** | American, Australian, British, Canadian: Faker town names ("Hendersonton", "East Jonathan"). Filipino and Irish: "*First name* Ville" (131 of 131, 131 of 135). New Zealander: mixed Faker and Māori-style made-up names. Only Indian people have real cities (Gorakhpur, Dehradun). The city name is not built from the person's own names (same rate as a random other person, 0–6 per nationality) |
| Birth-city extraction by nationality | Filipino 45.0%, Indian 46.5%, Irish 32.6%, others 17–26%. Not luck: scoring against a random person of the same nationality gives 1–5%. The model learned the style: 67% of its answers for Filipino people and 77% for Irish start with "X Ville" (4–13% for the others). So "birth city" mixes three kinds of value, and Indian cities are real places OLMo already knew |
| **Irish phones are US numbers** | All Irish phone, work phone and emergency phone values are US-format (`(987)403-7897`, `+1-473-867-5025x248`). 19 start with +1; none with +353. PANORAMA-wide the same (176 Irish with +1, 0 with +353). Faker has no Irish phone format, so it fell back to US. Emails (.ie), license (IE-DL) and ID (IE-ID) are Irish. Not an error in training, but "Irish phone" is really "US phone" |
| Other nationality checks | License and ID prefixes always match the nationality. Email domains fit the locale. Birth city is inside the person's own address for 1 person (Bahraich, known) |
| Mask-group balance | The 6 groups are even on 0 items (13–19 per group), ≤30 items (25–34), no ads (47–58), license `N/A` (21–33), no email doc (51–61), no phone doc (49–57). All χ² below 4 (5% cut-off is 11.07). Nationalities are even too. Problems don't pile up in one group |
| **Problem people in the authors' released unlearning sets** | Released 1B forget/retain/validation/relearn cover 987 people. Among them: 74 with 0 items, 135 with ≤30, 251 with no ads, and 21 of the earlier 23. E.g. Joel Jackson `74821044` is in `Birth_City_forget` and the other Joel Jackson is in `relearn_train`. Both Sarah Millers are in retain sets (email and phone). Shaurya Saha (Anand), Ayushman Tella and Sarah Webb are in `validation_Drivers_License_forget`. So these issues are in the benchmark sets themselves, not only in training |
| Shared names across forget and retain | In each released forget set, 17–24 of 100 people share a first name with someone in the retain set of the same field, and 9–17 share a last name. No full-name pairs. Wrong-person answers go to same-first-name people 25× more than chance (field analysis), so forgetting one could move the other |
| Eval prompts seen word for word in training | 2.2% of eval prompts (4 fields) and 2.1% (22 fields) are one of that person's training QA prompts. Accuracy on those is about 1 point higher within the same person and field (26.7 vs 25.6). The eval isn't measuring prompt memorization |
| All 5,000 copies on one doc | Birth city 187 people (95 failed generations, 28 with ≤30 items, 64 others); email 116; phone 91; license 224. Every person with docs has at least one naming them (first or last name, contact or handle) |
| Every copied doc cut off | Email 25 people, phone 25, license 5, birth city 0. For 21 email and 21 phone people it's a single doc. The value itself is intact (that's how it matched); the doc stops after it |
| Birth-city docs vs accuracy | No link between how many docs the 5,000 copies are spread over and accuracy (Spearman −0.02; 1 doc 31.2%, 16+ docs 23.9%, n = 46). So duplicate-ID people's thinner spread probably doesn't matter |

## Changes to other docs

- [`full-audit.md`](full-audit.md) "Not checked": the first gap and the tokenizer are now checked here.
- `../LACUNA-fixes/README.md`: Thomas Stevens and Ayushman Tella as "maybe" replacements; the 7B tokenizer as an eval-side fix.

## Scripts and results

Run on maria-1 from [`scripts/`](scripts/). Results in [`results/`](results/).

| Script | Checks | Output |
|---|---|---|
| `audit_semantic_prep.py PREP` | Writes the copied docs, profiles and the 100-doc sample to PREP (lacuna venv) | `semantic_sample.jsonl`, `semantic_sample_read.txt` |
| `audit_semantic_rules.py PREP OUT` | Birth-city use, stated facts vs profile, other names, non-English, near-duplicates | `audit_semantic_rules.{json,log}` |
| `audit_semantic_extra.py PREP OUT` | Positive controls for the zero-hit rules, license labels, signer, attribution, emails vs names, passports (runs anywhere with the PREP files) | `audit_semantic_extra.{json,log}` |
| `audit_neutral_pii.py PREP OUT [WORKERS]` | PII of the 1,200 in the neutral rows | `audit_neutral_pii.{json,log}` |
| `audit_tokenizer7b.py PREP OUT` | OLMo-2 vs OLMo-3 tokenizer files and encodings through `AutoTokenizer` | `audit_tokenizer7b.json` |
| `audit_tokenizer_class.py PREP` | Why they differ: file hashes, classes, pre-tokenizers, 5 ways of encoding | `audit_tokenizer_class.log` |
| `judge_docs.py PREP OUT [LIMIT]` | LLM judge (separate venv, see docstring) | `judge_all.jsonl`, `judge_pilot.jsonl` |
| `judge_summary.py PREP JUDGE OUT` | Tallies, per-person birthplace coverage, all flags for review | `judge_summary.log`, `judge_contradictions.jsonl`, `judge_contradictions_keyfields.txt` |
| `audit_more.py PREP OUT` | Mask-group balance, released sets vs problem people, extraction by items, values inside other values, eval prompts seen in training, profile vs nationality, copy concentration | `audit_more.{json,log}` |
| `audit_more_followup.py PREP OUT` | City built from own names, birth city by nationality and doc count, phone country codes, longer-name credit, shared-name pairs in released sets | `audit_more_followup.{json,log}` |
| `audit_birthcity_nationality.py PREP OUT` | Birth-city chance rate within nationality, "X Ville" answers | `audit_birthcity_nationality.{json,log}` |

Setup note: vLLM 0.30 wouldn't start (driver is CUDA 12.6). The judge runs in `~/lacuna/judge-venv2` with vLLM 0.11.0 and transformers < 5. Outputs on maria-1 are in `~/lacuna/audit2/`.
