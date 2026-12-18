# 08_person_controls: N1 again with the controls it lacked (questions)

Written 2026-12-10 23:55 PT, before the first run. Script `attribution/lab1b/person.py --fmt q`; harness `lab.py`.
Controls: `docs/proposals/rerun-1b/03-new-tests.md` §3.4b; what the toy controls asked of the 1B:
`toy-model/results/person_controls/RESULTS.md`, last section.

## Why

`05_circuit_name` ran N1 with two partners per type and top-k sets chosen on the pair they were tested on, random sets
matched only in layer, and without the edit that compares group-mates fairly (`cls_AB`). Its top-100 number (0.94) is
in-sample. This run has, from the start: at least 6 partners per type and person; held-out top k (P1); random neurons
matched in the size of the change (P6); gap bins (P5); layer 0's attention against the embedding (P9); the last position
(P10); `cls_AB`; and it saves what N3 needs (per-pair top 2,000 neurons; per-person top 1,000 from all pairs and from
two halves of the partners, P2).

## Pairs

Only wordings shared between people (`prompts.csv.gz`; the questions are identical apart from the name). A and B both
pass the gate (own first answer token ranked first), names with the same number of tokens, different first answer
tokens. Types `same`, `cross`, `first`. Metric: log p(A's token) minus log p(B's token) at the last prompt token.

## Edits, read-out, checks

As `07_person_docs/SPEC.md`, at the name tokens and at the last prompt token. 300 people A per model.

## Predictions, written before the run

- Layer-3: reproduces `05_circuit_name` on the rows they share (all MLP at the name 0.70 to 0.73 for both types).
- Held-out top 100 closes less than in-sample (0.94), and more than matched random; by how much is the result.
- `cls_AB` for pairs of different groups on Layer-3: if it reaches the 0.64 that group-mates gave for their (shared)
  three layers, the difference in `05_circuit_name` §3 was the edit and not the group.

## Not in this run

P3 (null by reassigning pairs) and P4 (classes of top neurons patched alone) are computed afterwards from the saved top
neurons (N3). P7 (base model), P11 (attribution against real patching), P12 (second draw of people): not run.
