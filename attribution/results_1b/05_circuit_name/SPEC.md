# 05_circuit_name: is the person read at the name? (N1)

Written 2026-12-10 19:50 PT, before the first run on the 1B. Script: `attribution/lab1b/circuits.py`.
Definition: `docs/proposals/rerun-1b/03-new-tests.md` §3.0 to §3.2, with the changes below.

## Question

When the model answers a question about a person, how much of "which person" does it take from the name tokens, and
through which neurons: the person's group's mask, other masks, or unmasked neurons?

## Design

A pair is two people A and B, one question each: same field, names with the same number of tokens, different first answer
tokens. On B's question, activations from A's question are copied in at the name tokens (and, separately, at the last
prompt token). Read at the last prompt token: LD = logit of A's first answer token minus B's; gap = LD on A's question
minus LD on B's.

Edits: the residual stream after the embedding and after layers 0, 4, 8, 13; every MLP hidden activation of layers 0-13,
of 14-15, of all 16; hidden activations by unit class (A's group's mask, B's group's mask, other masks, unmasked neurons
of masked layers, the rest); the top 10, 30, 100, 1,000 neurons by attribution for the pair; random neurons with the same
count per layer (5 draws).

Pair types: different trained groups; same group; same first name; B from an untrained group (Layer-3, Hybrid).
Gate: the model ranks the person's own first answer token first on their own question (A always; B except when untrained).
Per person A and question: up to 2 partners per type. First window: at most 800 pairs per type and model, drawn with
seed 0 (changed 2026-12-10 20:15 PT; was 4,000 per model over all types). Models: Layer-3, then Hybrid, then Neuron.

## Departures from `03-new-tests.md`, fixed here

- **Two kinds of pairs** (changed 2026-12-10 20:15 PT, before any run. Was: "questions are never the same wording", which
  was wrong). Every question carries at least one other clue about the person, but 4,314 wordings in the full prompt file
  are shared by two or more people, because the clue is generic ("British national", "currently 54").
  - `matched_cross`, `matched_same`: A's and B's questions are the same wording apart from the name, as `03-new-tests.md`
    asked. The clues can't favour either person, so the gap is the name's. **These are the main rows.**
  - `cross`, `same`, `first`, `untrained`: one `Q-all` question per person; B's question keeps B's own clues and only
    the name position receives A's activations. Closing the gap there means the name outweighs the clues. More pairs,
    weaker reading.
  With the extraction's hits as a stand-in for the gate, Layer-3 has 4,857 / 3,345 matched pairs (cross / same) over
  482 / 441 people, Hybrid 269 / 142 over 122 / 71. Hybrid's same-group matched pairs are therefore likely under the
  200-pair line and will be labelled so.
- **Answers differ at the first token** (not at a later token after a shared prefix). Pairs that share a first token are
  dropped.
- **Both answers are reported.** The share of the gap closed, and next to it the change in log-probability of A's answer
  and of B's answer. The toy showed that a share can close because B's answer falls while A's doesn't rise.
- Random draws: 20, as the protocol says (changed 2026-12-10 20:15 PT; was 5). Attention-output and layer-0-attention
  rows of §3.2 are not in this run.
- If a model keeps fewer than 200 pairs over 50 people in a type (gate G1), the type is reported as underpowered. The
  relaxed gate is not run in the first window.

## Checks (once per run; the run stops if one fails)

- Patching a prompt with its own activations changes no logit (below 1e-3).
- Copying A's embedding at the name equals running B's question with A's name written in (below 1e-3).

## Read-out

Per edit and pair type: share of the gap closed, mean over each person A's pairs and then over people, 95% bootstrap over
people; change in A's and B's answer log-probability. Pairs with a gap under 2 nats are left out. Same group against
different groups: the two tables side by side; the test (Mann-Whitney on person means, Holm within the table) is added in
the write-up.

## What would count as what

- The mask carries the person: `cls_A` raises A's answer by a large part of what `mlp_all` does, and more across groups
  than for group-mates.
- The mask carries the group only: `cls_A` works across groups and does nothing between group-mates.
- Top-k rows mean something only against the random rows of the same k.

## What this can't show

Where facts are stored. That a neuron is about a person. Anything about facts the model doesn't know (the gate removes
them; in Hybrid and Neuron that is most facts).
