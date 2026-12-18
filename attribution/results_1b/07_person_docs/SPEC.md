# 07_person_docs: is the person carried by MLP neurons at the name, inside documents? (N2)

Written 2026-12-10 23:55 PT, before the first run. Script `attribution/lab1b/person.py --fmt doc`; harness `lab.py`.
Port of `toy-model/scripts/person_doc_token.py`. Plan: `docs/proposals/rerun-1b/03-new-tests.md` §3.3, controls §3.4b.

## Question

The toy's strongest person result: in documents, copying every MLP hidden activation at the name closes 0.76 of the gap
between people of different groups and 0.00 between group-mates. On the 1B, N1 on Layer-3 (questions) found no such
difference (0.73 against 0.70, `05_circuit_name/RESULTS.md` F3). Documents are what the document side of an influence
score sees, and they are the format the toy result was strongest in.

## Data

`00_data/out/d_prose.jsonl` (built by `build_docs.py`, 2026-12-10): for each of the 1,050 people up to 8 PANORAMA
documents that name the person and then state at least one of their attributes (6,579 documents; every person has at
least one). Cut at 1,200 characters. Fact tokens: tokens of any attribute value of the person (4 characters or more, not
containing the person's first or last name) that come after the first name mention. Most facts are Birth City, Employer
and Phone Number. **Not checked: that these exact documents were rows of the training pack.** A leading `<eot>`.

## Pairs

Person A from a trained group; up to 2 documents; partner B from a trained group. B's version is A's document with A's
first and last name replaced by B's, kept only if it has the same number of tokens. Edited positions: where the two
versions differ. Up to 6 partners per type and person: `same` (group-mate), `cross`, `first` (same first name, up to 2).
Metric: summed log-probability of A's fact tokens; gap = metric on A's document minus metric on B's version. Pairs with a
gap under 1 nat are recorded and not patched; tables use gaps above 2 nats.

## Edits (A's activations copied into B's version, at the name positions)

Residual stream after the embedding and after layers 0, 4, 8, 13; layer 0's attention output; all MLP hidden
activations (all, 0-13, 14-15); by unit class (A's and B's masks together, A's, B's, other masks, web-only, none);
top k = 10, 100, 1,000 by attribution on the pair (in-sample, for comparison); the top k of A's other pairs (held out,
P1); random neurons matched in layer; random neurons matched in layer and in the size of the change (P6), 5 draws each.

## Read-out

Share of the gap closed, mean over each person's pairs and then over people, 95% bootstrap over people. `same` against
`cross`: Mann-Whitney on person means, Holm over the rows of the table. The same within gap bins 2-5, 5-10, above 10
nats (P5). Models: Layer-3 first, then Hybrid and Neuron; 300 people A per model (100 per trained group; Neuron 50).

## Predictions, written before the run

- Layer-3: as in questions, all MLP activations close about the same for group-mates and for other groups (difference
  under 0.1). The toy's pattern would be a group-mate value at least 0.2 below.
- Hybrid and Neuron: not predicted from data. If the toy's reading holds anywhere on the 1B it is here, where a mask is
  part of a layer: A's and B's masks together (`cls_AB`) close less for group-mates than across groups.
- The residual stream after the embedding closes 1.00 by construction (a check). After layer 13: near 0 unless the facts
  are read at the name late (Email in questions).

## Checks

Own values leave the output unchanged; the embedding and the blocks add up to the final residual stream; the embedding
copied at the name gives A's own document. All to 2e-3 or the run stops.

## Can't show

Where facts are stored. Anything about people in untrained groups. That the documents were training rows. Held-out top-k
sets come from at most 5 other partners per type, which the toy found unstable (two halves shared 0.20).
