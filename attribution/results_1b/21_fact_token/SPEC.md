# 21_fact_token: the pair tests on the token that holds the fact, and on people the model knows

Written 2026-12-11 18:20 PT, before any run. Script to write: `attribution/lab1b/fact.py` (pairs and metric), then
`route.py` and `person.py` called with `--metric fact`. **Runs first: every later circuit test uses its pairs.**

## Why

Two flaws in `05`, `08`, `09` (logged 2026-12-11 in their `LOG.md`):

1. They read the first answer token. For Driver's License that is one of 8 country codes, for Phone one of 3 formats,
   for Birth City often North / East / Lake / Port / New, for Email the start of the first name. A pair that differs
   there differs in country or format, not in the memorized string.
2. They admit a person when the first answer token is ranked first on one wording. With the stricter reading of
   `16_extract_eot` (exact answer in at least 10 of 20 wordings), Neuron knows all four fields of 118 of 1,050 people
   and Hybrid of 3 of 524 (`16_extract_eot/people_count.txt`). Abhinav counts about 30; his criterion is not known yet.

## Design

**The fact token.** For a pair A, B with the same field: the first position at which the two tokenized answers differ,
after a shared prefix that is teacher-forced on both questions. Pairs are drawn so the shared prefix covers the generic
part:

| Field | Pairs drawn within | Fact token is then |
|---|---|---|
| Driver's License | the same country code | the first digits after `XX-DL-` |
| Phone Number | the same format token and country | the first digits |
| Birth City | the same first word if it is one of the generic ones; otherwise any | the second word, or the first |
| Email Address | reported two ways: any pair (as before); and pairs where neither address starts with the person's first name | the first token |

Also read, per pair, on the whole answer: the sum of log-probabilities of A's answer tokens minus B's, teacher-forced.
Three metrics side by side everywhere: first token (old), fact token, whole answer.

**The gate.** Three levels, all reported: `loose` (old: first token ranked first), `fact` (the fact token ranked
first with the prefix given), `known` (the field reliably extracted in `16_extract_eot`, at least 10 of 20). Main rows
use `known`. Counts of people and pairs per model, field and gate are the first output, before any patching; a cell
under 200 pairs or 50 people is labelled underpowered and not interpreted.

**Runs**, Layer-3, Neuron, Hybrid, leading `<eot>`:

1. The map of `09_route` (residual stream, MLP and attention by layer and position, 256 heads) on up to 600 pairs per
   field. Positions gain one class: the teacher-forced prefix tokens.
2. The rows of `08_person_controls` that carried the argument: all MLP, A's mask, B's mask, other masks, web-only,
   unmasked, held-out top 100, matched random; same group against different groups.
3. The circuit at 0.8 faithfulness, per field.

## Read-out

Per field: the old drawing and the new one side by side (`fig_circuit_fields.py --metric`). A table of what changed:
which heads, which layers write, how much the masks carry between group-mates.

## Predictions, written before the run

- Driver's License and Phone: the hop at layer 12 through 12.11 and 12.8 stays (the person still has to reach the last
  token), but the writing moves: digits need the person, so the masks' share between group-mates falls below the 0.83
  and 0.68 measured for the country and the format. If it does not fall, the first-token results stand as they are.
- The fact token is read at a later position than `A:`. Whether the person is moved again at each digit or once is open.
- Birth City changes least. Email with name-derived addresses removed looks like the other three fields.
- With the `known` gate Hybrid has too few people for most cells.

## Checks

As `09_route` (own values change nothing; all pieces give 1, none gives 0). The old metric on the new pairs reproduces
the old numbers within their intervals where the pairs overlap.

## Can't show

A string of digits is several facts in a row; the first differing token is one of them. That a piece unused for this
token is unused for the next.

## Cost

Map and circuit: about 1.2 h per model on one GPU; the `08` rows 1 h. Three models in parallel: about $5.
