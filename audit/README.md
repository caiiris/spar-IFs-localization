# Audits of the LACUNA training data

The checks we ran on the authors' seed-42 1,200 before building [`cohort_complete48`](../corpus/redraw/README.md). Read-only on the bank at `/mnt/ssd-1/lacuna/bank`. Results from our runs are in `results/`.

| Write-up | What |
|---|---|
| [`match-audit.md`](match-audit.md) | How documents get matched and copied. License `N/A` and in-word birth-city matches |
| [`full-audit.md`](full-audit.md) | Token-level recount of the packed mix, every QA pair rebuilt, instruction set, every copied doc |
| [`semantic-audit.md`](semantic-audit.md) | Do the copied docs agree with the profiles? Regex checks, an LLM judge over all copied docs, incomplete generations, eval-side problems |

Scripts (`scripts/`), grouped by what they check:

| Area | Scripts |
|---|---|
| Matching and copies | `na_and_city_matches.py`, `field_match_stats.py`, `cohort_match_counts.py`, `person_walkthrough.py`, `audit_pack.py` |
| Profiles, QA, instruction data | `audit_profiles_docs.py`, `audit_qa.py`, `audit_instruction.py`, `audit_extra.py`, `audit_markers.py`, `explain_examples.py` |
| Doc contents vs profile | `audit_semantic_prep.py` (writes `prep/`), `audit_semantic_rules.py`, `audit_semantic_extra.py`, `judge_docs.py` (Qwen2.5-32B-Instruct on vLLM, 8 GPUs), `judge_summary.py` |
| Incomplete generations | `panorama_prompts.py`, `audit_failed_generation.py`, `verify_failed_generation.py`, `audit_generation_completeness.py`, `audit_generation_bins.py`, `audit_short_generations.py`, `audit_replace_overlap.py` |
| Groups, eval overlap, nationality | `audit_more.py`, `audit_more_followup.py`, `audit_birthcity_nationality.py`, `audit_remaining.py` |
| Other | `audit_neutral_pii.py` (PII in the neutral text), `audit_tokenizer7b.py`, `audit_tokenizer_class.py` (7B tokenizer class bug) |

`common.py` holds the shared loaders and the authors' match and copy rules. Run from `scripts/` with the `lacuna-develop` venv on a machine that mounts `/mnt/ssd-1`.
