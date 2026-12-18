# 09_route: the route from the name to the answer, and the circuit (N4)

Written 2026-12-11 00:05 PT, before the first run. Script `attribution/lab1b/route.py`; harness `lab.py`.
Ports `toy-model/scripts/circuit_contrast.py`, `circuit_contrast2.py` and `circuit_checks.py --part sufficiency`.
Plan: `docs/proposals/rerun-1b/03-new-tests.md` §3.5.

## Question

On the toy: MLPs 0-11 at the name process the name, heads in layers 10-12 at the answer position carry the person there
(one head 0.45 of the gap), heads in layers 5-9 carry the field, MLPs 12-13 at the answer position write the answer; 24
of 336 nodes kept 0.73 of the answer. On the 1B, `05_circuit_name` only says the person is at the name through layer 8
and at the last token by layer 13 (Layer-3). Open from there (§6 point 3): where between layers 9 and 13 the move
happens, and whether it is attention in the group's layers.

For the paper the circuit is one more way of naming "the units for group g": which layers and heads a group's answers
pass through, and how much of that is outside its mask.

## Contrasts

Both with every position lined up, a leading `<eot>`, and a gate (the model ranks the right first answer token first on
both questions).

- **person**: two people, the same wording apart from the name. Clean = A's question, corrupt = B's. Types `same`,
  `cross`, `first`, up to 2 partners per type and person. Classes: name, mid, last.
- **field**: one person, the same question for two fields. The corrupt question is the clean one with the field's name
  exchanged (same number of tokens; the second field's answer not among the clues). Classes: name, field, mid, last.

Metric: log p(clean first answer token) minus log p(corrupt first answer token) at the last prompt token.

## Map

Every node alone, in both directions (clean into corrupt: restore; corrupt into clean: remove), as a share of the gap.
Nodes: residual stream after the embedding and each layer × class; each layer's attention and MLP contribution (after
the norm) × class; each of the 256 heads at the last token. 600 pairs per model and contrast.

## Circuit

Nodes: MLP (layer, class), attention (layer, class) away from the last token, heads at the last token. People A split
in two halves. Ranked on the first half by the mean of restore and remove. On the second half (300 pairs), for the top
n nodes (n = 0 to all) and 5 random sets matched in node type and class: faithfulness (clean question, every node
outside the set overwritten with its corrupt value) and removal (the set overwritten). **The circuit is the smallest n
whose faithfulness is at least 0.8**, fixed here before any run.

## Read-out

Per node, mean over each person's pairs then over people. Per group of A: the 24 highest-ranked nodes and how many are
in every group's list. For Layer-3 and Layer-2: whether a group's own layers are where its list differs (forced: only
they hold its facts; reported as a check). The result is the share of a group's circuit outside its mask.

## Predictions, written before the run

- Layer-3, person: the residual stream at the name stops mattering and the last token starts mattering between layers 9
  and 13, through attention at the last token. A group's own masked layers (group 0: 5, 8, 11; 3: 6, 9, 12; 5: 7, 10,
  13) show up as MLP nodes; whether at the name or at the last token is the open point.
- If the route is shared, most of each group's top 24 is in every group's list, as the attention is unmasked.
- Random node sets of the same size keep about 0.

## Checks

Own values leave the output unchanged; blocks add up to the final residual stream; no node → 0 and all nodes → 1 in
faithfulness, exactly. On the toy (laptop, 24 pairs) the code gives head 12.6 at 0.56 / 0.48 and 0.82 at 24 nodes; the
toy write-up has 0.45 and 0.73.

## Not in this run

Links (which positions a head reads, which later blocks read it: path patching); mean ablation next to the swap; the
neurons inside the circuit's MLP nodes by unit class (needs the per-neuron map, N3 / N9).

## Can't show

That a node outside the set is unused: faithfulness counts only this metric on these wordings. Where facts are stored.
