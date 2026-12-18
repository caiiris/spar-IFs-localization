# 09_route results (N4)

Status, 2026-12-11: **done on Layer-3, Neuron and Hybrid**, person and field contrasts (overnight lanes). Untuned
checkpoints of the mentor's retrains, a leading `<eot>`. 598 to 600 pairs per model and contrast; circuit test on 139
to 232 held-out people. Layer-2 not run. Written up 2026-12-11 evening from `out/<run>/report_person.md`,
`report_field.md` and `checks/`. Exact checks pass in every report (patching a run's values into itself changes nothing; blocks add up to the
final residual stream within 1e-7).

## 0. Read this first: what the contrast measures

**The metric is the first answer token only** (`LOG.md`, 17:50 PT). Pairs are two people whose first answer tokens
differ. That token is one of 8 country codes for Driver's License, one of 3 format characters for Phone Number, one of
483 for Birth City, and for Email the start of the first name for about two thirds of people. So:

- For Driver's License and Phone Number the "person" contrast is "which country" or "which number format". The route
  found is the route by which a name selects one of a few classes, which may or may not be the route of the memorized
  digits.
- For Email the first token can be copied from the name in the prompt. The different route found for Email (F6) may be
  a copy of the first name and not recall.
- Birth City is the cleanest field (94, 116 and 64 pairs on the three models).

Two more limits on the word "circuit":

- **A node is coarse.** An MLP node is a whole layer (8,192 neurons) at a class of positions. The 48-node circuit
  contains every MLP layer from 0 to 11 at the name and 12 to 15 at the last token. It says at which positions and
  layers the computation runs, and which heads connect them. It is not a small set of units.
- **Single-node shares do not add up.** The MLP layers at the name sum to 2.5 to 3.1 on Layer-3. In a chain every link
  carries most of the signal, so each is large alone. The shares rank nodes; they are not a decomposition.

Links between nodes were not measured (no path patching). "Carries", "reads" and "writes" below are readings of where
a swap matters, joined with where heads attend (`19_attention`).

## 1. Person contrast

![Layer-3](route_person_runC.png)
![Neuron](route_person_run6.png)
![Hybrid](route_person_hybrid.png)

**F1. The person is at the name through layer 11 and at the last token after layer 12.** Share of the gap moved by
swapping the residual stream at the name / at the last token:

| After layer | Layer-3 | Neuron | Hybrid |
|---|---|---|---|
| 8 | 1.00 / 0.00 | 0.97 / 0.01 | 1.00 / 0.00 |
| 11 | 0.90 / 0.09 | 0.79 / 0.19 | 0.89 / 0.11 |
| 12 | 0.31 / 0.69 | 0.36 / 0.65 | 0.29 / 0.70 |
| 13 | 0.07 / 0.93 | 0.11 / 0.89 | 0.05 / 0.94 |
| 14 | 0.00 / 1.00 | 0.01 / 0.99 | 0.01 / 0.99 |

The positions between the name and the last token carry nothing (0.00 to 0.01 at every layer). This answers the open
point of `05_circuit_name`: the move is in layer 12, with a smaller part in 13, by attention at the last token
(attention of layer 12 at the last token: 0.61 on Layer-3; layer 13: 0.24).

**F2. Three heads do most of the moving, the same three in every model.**

| Head | Layer-3 | Neuron | Hybrid |
|---|---|---|---|
| 12.11 | 0.27 | 0.25 | 0.26 |
| 12.8 | 0.24 | 0.15 | 0.25 |
| 15.9 | 0.18 | 0.16 | 0.17 |
| 13.2 | 0.09 | 0.11 | 0.06 |
| 13.13 | 0.05 | 0.08 | 0.10 |

12.11 and 12.8 attend to the last name; 15.9 attends to the last token itself (`19_attention`), so it does not bring
the person in. Restore and remove agree within 0.02 for every head.

**F3. Before the move, MLPs at the name; after it, MLPs at the last token.** At the name every MLP layer from 0 to 11
matters alone (Layer-3 0.07 to 0.31, Neuron 0.10 to 0.30, Hybrid 0.07 to 0.42) and layers 12 to 15 do not (0.00 to
0.05). At the last token it is the reverse: layers 12 to 15 at 0.27 to 0.61, with layer 13 the largest in every model
(0.51, 0.53, 0.61), and layers 0 to 10 at 0.00 to 0.05. Layers 14 and 15, which hold no mask in any model, are at 0.31
to 0.42 each.

**F4. The circuit.** Smallest set of nodes, ranked on one half of the people, that keeps 0.8 of the gap on the other
half when every node outside it is given the other person's value:

| Model | n (of 336) | Kept at n | Kept at 24 / 32 | Random sets of n | Gap left when the top 8 are overwritten |
|---|---|---|---|---|---|
| Layer-3 | 48 | 0.91 (0.88 to 0.93) | 0.46 / 0.71 | 0.02 | 0.09 |
| Neuron | 48 | 0.95 (0.90 to 1.00) | 0.38 / 0.71 | 0.00 | 0.09 |
| Hybrid | 32 | 0.83 (0.78 to 0.90) | 0.60 / 0.83 | 0.00 | 0.08 |

n was tried on the grid 0, 1, 2, 4, 8, 16, 24, 32, 48, 64, …, so "48" means "between 33 and 48". The toy's 24 nodes
keep 0.38 to 0.60 here.

**F5. The same pieces in three models and for every group, at this resolution.** Node profiles correlate 0.95 to 0.99
between models (two halves of one model: 0.995); 22 of the top 24 nodes are in all three models' lists; within a model
22 or 23 of the top 24 are in every group's list. Pairs of group-mates and pairs from different groups give the same
profile (0.95 to 1.00 with the model's overall profile). Given the coarse nodes this is a statement about layers,
positions and heads. It is not a statement about neurons: see F8.

**F6. A group's masked layers stand out at the name on Layer-3 and Hybrid, and the rest of the route is outside its
mask.** MLP at the name, single-layer share, the group's three layers against the other masked layers:

| Model | Group 0 (5, 8, 11) | Group 3 (6, 9, 12) | Group 5 (7, 10, 13) |
|---|---|---|---|
| Layer-3, its layers | 0.25, 0.21, 0.33 | 0.25, 0.31, 0.05 | 0.25, 0.38, 0.00 |
| Layer-3, other groups' layers 5 to 11 | 0.13 to 0.24 | 0.11 to 0.29 | 0.11 to 0.20 |
| Hybrid, its layers | 0.37, 0.24, 0.34 | 0.35, 0.43, 0.06 | 0.32, 0.50, 0.01 |
| Hybrid, other groups' layers 5 to 11 | 0.19 to 0.37 | 0.11 to 0.39 | 0.15 to 0.26 |

So a layer matters more for the group whose mask it is (Layer-3, layer 5: 0.25 for group 0, 0.15 and 0.13 for groups 3
and 5), and the layers of the other groups' masks, which were not trained on this group's rows, still matter at 0.11
to 0.39. A group's layers 12 and 13 do not act at the name. At the last token the
largest node for every group is the MLP of layer 13 (0.46 to 0.71), which belongs to group 5's mask alone (and is highest for group 5: 0.58, 0.71), followed by
layers 14 and 15, which belong to nobody's. The heads are unmasked.

For the paper's question ("which units are group g's"): by this test most of what a group's first answer token passes
through is outside the group's mask, for every group, in the layer models. On Neuron the masks are within every layer
from 0 to 13, so this test can't say (nodes are whole layers).

**F7. Email takes other heads.** By field, Layer-3 / Neuron / Hybrid:

| Field | 12.11 | 12.8 | 15.9 | 13.2 |
|---|---|---|---|---|
| Birth City | 0.46 / 0.40 / 0.45 | 0.23 / 0.11 / 0.26 | 0.30 / 0.33 / 0.24 | 0.00 |
| Driver's License | 0.41 / 0.41 / 0.41 | 0.53 / 0.35 / 0.39 | 0.30 / 0.28 / 0.32 | 0.00 |
| Phone Number | 0.29 / 0.28 / 0.27 | 0.24 / 0.18 / 0.27 | 0.00 | 0.06 / 0.09 / 0.03 |
| Email Address | 0.04 / 0.03 / 0.01 | 0.01 / 0.01 / 0.00 | 0.16 / 0.09 / 0.20 | 0.24 / 0.27 / 0.23 |

Email's node profile correlates 0.57 to 0.68 with the other fields' (the other three: 0.87 to 0.95 with each other).
Its heads are 13.2, 14.8 and 13.9, and 13.2 attends to the first name. With §0 this is most simply a copy of the
start of the first name. Email is 137 to 214 of the 600 pairs, so the pooled numbers in F2 understate 12.11 and 12.8
for the other fields.

**F8. Inside the pieces, different people use mostly different neurons (Neuron only, attribution only).** From
`05_circuit_name`'s per-pair lists (`checks/neuron_check.txt`): two pairs of different people share 0.04 of their top
100 neurons at the name (same field) and 0.07 at the last token; two partners of the same person share 0.12 and 0.20.
No neuron is in the top 100 of a quarter of all pairs. The top 100 sit in layers 0 to 11 at the name and in layers 12
and 13 at the last token (0.26 and 0.40 of them), in line with F3. These lists come from attribution, were not
checked by patching, and carry the first-token limit; the ceiling of 0.12 to 0.20 shows how noisy one pair's list is.

## 2. Field contrast

![Layer-3](route_field_runC.png)

**F9. The field reaches the last token earlier, in layers 8 to 11.** Layer-3: the residual stream at the field's name
holds 0.90 after layer 7, 0.48 after layer 8, 0.21 after layer 9 and 0.01 after layer 11. Heads 8.6, 11.13 and 9.8;
single heads are smaller than for the person (8.6: 0.10 on Neuron). So at the last token the field is known before the
person arrives.

**F10. On Layer-3 and Hybrid 48 nodes keep 0.94 and 0.83. On Neuron no small set does.** Neuron: 0.48 at 24 nodes,
0.55 at 48, 0.61 at 96, 0.71 at 192; the 0.8 bar is first met with all 368. Overwriting the top 8 still removes the
gap (0.02 left), as on the other models. So on Neuron a few nodes are needed and many are needed together; I don't
know why, and the difference from the other two models is the finding. One candidate is that with the rest corrupted,
many small heads each pass a little of the other field. Not tested.

Fewer nodes are shared across groups for the field on Neuron (19 of the top 24). Driver's License has no field pairs
(no other field's name has the same number of tokens).

## 3. Reading

For the first answer token, in all three models:

1. The name is processed at the name's positions by MLPs of layers 0 to 11.
2. The field is brought to the last token by heads in layers 8 to 11.
3. The person is brought to the last token in layer 12 by heads 12.11 and 12.8, which attend to the last name. The
   training made these heads (`19_attention`: 0.04 and 0.09 on the name in the base model).
4. MLPs of layers 12 to 15 at the last token turn it into the token; nothing is readable before layer 12 (`11_lens`)
   and almost none of a masked layer's effect is direct (`12_direct_indirect`).

Steps 2 and 3 are attention, which no mask covers; step 4 is half in unmasked layers. What a mask can confine is step
1 and part of step 4. That is the mechanistic reason a group's facts are not removed with its mask alone on Neuron and
Hybrid (`03_resets`), and why the masked units are a partial answer to "which units are group g's" even on Layer-3.

This is a description at the level of layers, positions and heads. That it is "the same circuit" for every group is
true at that level and not shown, and on Neuron contradicted by F8, at the level of neurons.

## 4. Against the predictions in the spec

| Prediction | Result |
|---|---|
| Layer-3: the name stops mattering and the last token starts between layers 9 and 13, through attention at the last token | Held; sharper than predicted (layer 12, then 13) |
| A group's masked layers show up as MLP nodes; at the name or at the last token was open | At the name for layers up to 11; at the last token for 12 and 13 (F6) |
| If the route is shared, most of each group's top 24 is in every group's list | Held (22 to 23 of 24); partly forced by the coarse nodes |
| Random node sets of the same size keep about 0 | Held (0.00 to 0.02) |
| Not predicted | Email's heads (F7); Neuron's field contrast has no small sufficient set (F10) |

## 5. What this can't show

- Anything past the first answer token (§0). For two of four fields that token is a class shared by many people.
- That a node outside the set is unused: faithfulness is for this metric on these wordings, and the gate keeps only
  pairs the model gets right, so the route is that of well-learned facts.
- Where a fact is stored. A swap between two trained people shows where they differ, and both are in the model.
- Links: which head reads which MLP. The drawings (`circuit_<field>.png`) join pieces by where heads attend, and are
  means over three models with pieces under 0.05 left out. `circuit_summary.png` pools Email and is superseded.
- Neurons: only F8, on Neuron, by attribution.
- Layer-2 was not run. Swapping in another person's activations is one kind of corruption; mean ablation was not run.
- The faithfulness curve was read on a grid of n; intervals are over held-out people, one split.

## 6. For the paper

Safe to say, with "for the first answer token": the three models route the person through the same two layer-12 heads,
those heads attend to the name only after the masked training, MLPs at the name precede them and MLPs at the answer
position follow, and about 48 of 336 coarse nodes keep 0.9 of the contrast where random sets keep 0. Not safe: "one
circuit shared by all groups" without the resolution; any per-person claim for Driver's License or Phone Number; Email
as recall.

## 7. Open

1. The same maps on a later answer token or the whole answer (`21_fact_token`), Birth City first.
2. Neurons inside the pieces, checked by patching (`20_route_neurons`).
3. Path patching for the links (`24_paths`).
4. Neuron's field contrast: why no small sufficient set.
