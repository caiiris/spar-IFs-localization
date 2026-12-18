# 00_data log

- **2026-12-10 18:46 PT.** `SPEC.md` written. Found today that the mentor's repo holds the per-prompt extraction files
  (`hybrid/extraction/formats/cpt_nospace.csv` opened: 420,000 rows, columns `UniqueID, Field, Question, Ground_Truth,
  Is_Correct, Generated, hit, strict`) and `mask.pt`; `02-setup.md` had both as missing.
- **2026-12-10 18:47 PT, first run: stopped at D2.** The spec required 175 scored people per group. The files have 172, 170,
  178, 174, 178, 178 (groups 0 to 5; 1,050 in total): the 150 tuning people are not spread evenly over the groups. The
  requirement was my assumption, not a property of the data. **D2 changed** to: all people in the cohort, none a tuning
  person, 1,050 in total, counts per group recorded. "About 175 per group" in the protocol stands; exact counts are in
  `out/manifest.json`. D1 had passed.
- **2026-12-10 18:48 PT, second run:** all checks passed; outputs written. Looking at the first lines of `people.json`
  showed the derived names were wrong: "What is her" for every woman. The rule in the spec (longest run of whole words
  common to all of a person's questions) picks the question's ending, because that is longer than the name. My check
  (fewer than two words) could not catch it. **Rule changed** to: the text every question of the person starts with, cut
  to whole words; flagged if not 2 to 5 words or if it holds a question word.
- **2026-12-10 18:49 PT, third run** (`logs/build_sets.log`, the one kept): all checks passed. Names: 1,050 of two words,
  none shared, every question starts with its person's name (checked on all 420,000). Prompt sets and known-fact lists are
  unchanged by the name fix (the draw doesn't use names). `known_facts.png` drawn from `out/known_summary.json`.
- Commands: `set -a && source .env >/dev/null 2>&1 && set +a; python attribution/lab1b/build_sets.py`.
- Times above are from the files' modification times; I had first written rounded guesses and corrected them.
- **2026-12-10 23:50 PT.** `D-prose` built on the laptop from `data/PANORAMA` and `data/PANORAMA-Plus` (`attribution/lab1b/build_docs.py`): `out/d_prose.jsonl`, 6,579 documents, up to 8 per person, every one of the 1,050 people has at least one; manifest with counts by document type and fact column in `out/d_prose_manifest.json`. A document is kept if it names the person and then states an attribute of theirs. Not checked: that these documents were rows of the training pack. `Q-null`, `D-rows`, `D-fit` and web text are still not built.
