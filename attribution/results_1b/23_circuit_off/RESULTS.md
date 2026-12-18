# 23_circuit_off: results

Run 2026-12-12 23:37 PT to 2026-12-13 00:25 PT on a rented machine (4x RTX 4090). Models: Neuron (`run6`), Layer-3 (`runC`),
Hybrid (`hybrid`), untuned, prompts `<eot>Q: {q}\nA:`. Script `lab1b/off.py`; tables `out/RUN/report.md`; cross-model
tables and figures `summary.md`, `off_sets.png`, `off_single.png` (`lab1b/window8_summary.py`, CPU, saved files).
Spec: `SPEC.md`. What was left out of the spec is in `LOG.md` (2026-12-12 20:55 PT).

## What was done

A *unit* is one person and one field, read at the token that holds the fact (as in `21_fact_token`). People come from
`21`'s evaluation half, so the circuit was ranked on other people. The *circuit* is the 48 highest-ranked of 400 nodes
(a node is an MLP layer or an attention layer at one class of positions, or one attention head at the read position).
We overwrite the outputs of a set of nodes and read whether the right token is still the model's top token.
Four replacements: the mean over up to 16 other people's prompts that line up token for token (*mean*), one such
prompt (*resample*, 3 draws), zeros, and the base model's values on the same prompt. No gradients are used.

Units answered by the model (the only ones counted) of units built:

| Model | Birth City | Driver's License | Email | Phone |
|---|---|---|---|---|
| Neuron | 48 of 60 | 53 of 60 | 56 of 60 | 14 of 14 |
| Layer-3 | 46 of 60 | 44 of 60 | 57 of 60 | 11 of 14 |
| Hybrid | 18 of 21 | 3 of 4 | 39 of 45 | 2 of 2 |

Hybrid Driver's License and Phone are not read (3 and 2 units). Phone on Neuron and Layer-3 has 14 and 11 units: wide
intervals. Fewer units than the 60 asked for exist because a unit needs 4 aligned prompts of other people.

## 1. The circuit is needed, and the other 352 nodes are not (mean and resample)

Share of units whose top token is still right (95% interval over units in `summary.md`):

| Taken out | Mean | Resample |
|---|---|---|
| The circuit (48 nodes) | 0.00 to 0.07 | 0.00 to 0.01 |
| Everything else (352 nodes), circuit kept: Neuron | 0.72 to 0.86 | 0.45 to 0.74 |
| Everything else, circuit kept: Layer-3 | 0.82 to 0.91 | 0.70 to 0.79 |
| Everything else, circuit kept: Hybrid (Birth City, Email) | 0.89, 0.82 | 0.89, 0.66 |

In nats: the circuit out costs 6.1 to 8.4; everything else out costs -0.08 to 1.02 (Neuron 0.40 to 1.02, Layer-3 0.13 to
0.50). No node outside the circuit costs more than 0.14 nats when taken out alone.

With `21`'s sufficiency result (the 48 nodes alone keep 0.83 to 0.98 of the gap between two people) this gives both
directions at this resolution: the person-specific part of the forward pass runs through these 48 nodes, and replacing
all the rest by an average over other people leaves most answers standing.

The prediction "if the model still answers with the circuit out, the circuit describes the swap and not the recall"
did not come true: it does not answer.

## 2. The matched random sets break recall too, and why that is not evidence against the circuit

Three random sets of 48 nodes, matched to the circuit by node type, leave the right token on top for 0.00 to 0.02 of
units on Birth City, Driver's License and Phone (Email: 0.12 to 0.36). As a control this fails: it does not single
the circuit out. The single-node scan says why (`off_single.png`):

- Taking out **one** node is enough to lose the right token for over half the units for 8 to 14 nodes per model and
  field (Email: none). Call these bottlenecks.
- Every bottleneck is in the circuit (8 of 8 to 14 of 14).
- The matched sets are drawn from small pools (16 MLPs at the name, 16 at the read position), so each random set
  holds 3 to 10 bottlenecks.

So "matched random" here mostly means "another draw that includes several of the same bottlenecks". The clean
comparison is the row above: all 352 nodes that are not in the circuit, taken out together. **A type-matched random
set is not a valid control when the node pools are this small**; the paper should report the complement and not the
matched sets.

## 3. What the bottlenecks are

Under mean ablation, the nodes whose single removal loses the most units (share still right):

- MLPs at the read position in layers 11 to 15: `mlp|13|last` 0.02 to 0.27, `mlp|12|last` 0.04 to 0.22.
- MLPs at the name in layers 1 to 11: 0.18 to 0.46 each, 3 to 7 such layers per model and field.
- One head: 12.11 for Birth City (0.17 to 0.31) and for Driver's License on Layer-3 (0.48); 9.10 for Driver's
  License on Neuron (0.49); 11.3 for Phone on Layer-3 (0.27). These are the heads `21` found by patching.

This is the three-step picture (the name is built up by early MLPs, a head carries it to the read position, late MLPs
write the token), now with necessity for each step. Recall is a chain: many links, each needed. The backup scan agrees:
with the heads already out, no node gains more than 0.19 nats on a powered field (0.34 for head 15.11 on Neuron Email),
against a 6 to 8 nat loss. That scan is weak evidence though: once the heads are out the answer is already gone, so
there is little left for a backup to lose, and it cannot show a path that would rescue the answer.

## 4. Email is built differently

- No single node is a bottleneck in any model.
- Its heads out: 0.02 to 0.05 still right. Its MLPs at the read position out: 0.51 to 0.68. Its nodes at the name out:
  0.13 to 0.50.
- With the **base model's values** in the circuit's heads, Email keeps 0.70 to 0.84 (other fields 0.00 to 0.06); in
  its nodes at the name 0.51 to 0.75.
- With the circuit out, the top token is another person's Email token for 0.92 to 1.00 of units.

So Email depends on attention and little on any one MLP. That fits an address assembled from the name (most are
name-derived) and not looked up. The base-value row is suggestive and not clean: the base values come from the base
model's own forward pass, so they also differ upstream of the head.

## 5. What the model says instead

With the circuit out under mean ablation the top token is another person's fact token of the same field for 0.36 to
0.79 of units on Birth City, Driver's License and Phone (Neuron, Layer-3), and the base model's top token for 0.00 to
0.02. Under resample it is 0.59 to 0.92. So the model keeps the format and the field, and loses the person. The
prediction held in part: under mean ablation a fifth to two thirds of the tokens are not any person's.

## 6. Zero and base ablation say little

Zeroing any set, the complement included, leaves 0.00 to 0.09. The base model's values in the complement leave 0.00
to 0.04. Both push activations far from anything the trained model produces, so they break recall whatever is removed.
The claims in this file rest on mean and resample only.

## 7. Against the predictions

| Prediction | Outcome |
|---|---|
| Mean, resample: a well-formed answer of the right field that belongs to nobody or is frequent | Held in part: another person's token for 0.36 to 1.00 of units |
| With only the heads out, part of the answer survives through heads in layers 13 and 14 | **Failed**: 0.00 to 0.07 still right |
| The circuit's part inside the group's mask costs that group most in Layer-3 | Not run (needs neuron-level ablation) |
| If the model answers with the circuit out, the circuit is a description of the swap | Did not happen |

## 8. Checks

Taking out nothing, and writing a prompt's own values into all 400 nodes, change the log-probability by under 2e-3 for
every unit (asserted in the script). Neuron's first try ran out of GPU memory after 218 s (shared GPU) and was rerun
alone; the rerun is the only Neuron output.

## 9. Can and can't say

Can say:
- At the resolution of 400 nodes, for the token that holds the fact, the 48-node circuit is necessary and the other
  352 nodes are jointly not: 0.72 to 0.91 of answers survive their replacement by a mean over other people, 0.45 to
  0.89 by one other person's values.
- Recall of Birth City, Driver's License and Phone is a chain with 8 to 14 single points of failure; Email has none.
- A random set matched by node type is not a usable control here.

Can't say:
- **Where a fact is stored.** A node is a whole MLP layer at a set of positions. Replacing a layer's output at the name
  by a mean over other names removes everything that layer does for a name, facts or not. "Needed for recall" at this
  resolution is not "holds the fact".
- **Anything about the masks at neuron resolution.** No mask was ablated as a set of neurons. For the two models with
  layer masks the single-layer scan can be split by group; that is §12, added after this section was first written.
  (My first version of this file said nothing could be said about masks and that no node is selective for a group.
  The second statement was wrong for Layer-3 and Hybrid; §12 corrects it.)
- That the 48 nodes are minimal, or that 48 is special: the ranking's top 32 were not tried.
- Anything about later answer tokens, generation, untrained people or web text (left out, `LOG.md`).
- Hybrid beyond Birth City and Email.

## 10. What it means for the paper

1. The sufficiency-only caveat on the circuit can go for mean and resample ablation, with the resolution stated.
   The honest sentence: "replacing the 352 other nodes by an average over other people leaves 72 to 91% of answers
   correct; replacing the circuit leaves 0 to 7%".
2. The route is serial and shared, **and it leans on the group's layers** (§12). Every person passes through the same
   MLP layers at the name and the same late layers at the read position. In Layer-3 and Hybrid a layer costs the
   people of the group written into it 2 to 3 times more than other people at the same depth, and still costs the
   others 0.65 to 0.9 nats. No node is selective for a person; whatever makes a person-level reset selective (`29`,
   `32`) lives below this resolution.
3. So "written" and "used" overlap without coinciding: the forward pass is tilted toward the group's mask and is not
   confined to it.
4. A caution for circuit work in general: with coarse nodes and a serial route, "random nodes of the same kind" is a
   weak baseline in both directions. The complement is the test.

## 11. Not done

The mask inside and outside the circuit (neuron-level ablation); 20-token generation; a second round of the route on
the ablated model; the top 32 and other sizes; other groups' questions as a separate condition.

## 12. Single layers by whose mask they are in (added 2026-12-13 01:11 PT; `by_mask.md`, `off_by_mask.png`; CPU, saved files)

Layer-3 and Hybrid give each trained group three MLP layers (5, 8, 11 to group 0; 6, 9, 12 to group 3; 7, 10, 13 to
group 5; Hybrid masks half of each). So every masked layer is *the group's* layer for one group's units and *another
group's* layer for the rest, at the same depth: a control that needs no new run. From the single-node scan (one MLP
layer replaced by the mean over other people), fall in the log-probability of the right token, nats, 95% bootstrap over
units, four fields pooled:

| | Layer-3 (158 units) | Hybrid (62 units) |
|---|---|---|
| MLP at the name: a layer of the unit's group | 1.80 (1.53 to 2.07) | 2.11 (1.68 to 2.58) |
| MLP at the name: a layer of another group | 0.65 (0.55 to 0.76) | 0.91 (0.73 to 1.09) |
| Difference, paired by unit | 1.15 (0.93 to 1.38) | 1.20 (0.82 to 1.62) |
| MLP at the name: an unmasked layer (0 to 4, 14, 15) | 0.90 (0.77 to 1.05) | 0.75 (0.57 to 0.95) |
| MLP at the read position: a layer of the unit's group | 1.87 (1.64 to 2.08) | 1.22 (0.88 to 1.55) |
| MLP at the read position: a layer of another group | 0.88 (0.76 to 1.02) | 0.35 (0.22 to 0.50) |
| Difference, paired by unit | 0.99 (0.81 to 1.16) | 0.86 (0.60 to 1.13) |

Layer by layer on Layer-3 the difference is positive wherever the layer matters at all: at the name, layers 5 to 11
(+0.86 to +2.92, every interval above 0; layers 12 and 13 cost nothing at the name); at the read position, layers 11,
12, 13 (+2.77, +2.37, +2.93; layers 5 to 10 cost under 0.7). It holds within each field (Birth City +1.69, Driver's
License +1.38, Phone +1.33, Email +0.49 at the name). Hybrid agrees with wider intervals (11 to 28 units per group).

What this shows:

- **The masks are visible in the forward pass.** A group's people need the layers their facts were written into more
  than other people need them, by a factor of 2 to 3, at matched depth.
- **And they are not the whole route.** Taking out a layer of *another* group still costs 0.65 to 0.9 nats at the
  name and loses the right token for about a fifth of unit-layer pairs (the group's: 0.43). The unmasked early layers
  1 to 4 cost at least as much as another group's layer (1.1 to 2.0 nats, `off_by_mask.png`). At the read position on Layer-3, other groups' layers 12 and 13 cost
  2.8 to 2.9 nats.
- The three late layers that write the token (11, 12, 13) are masked layers, one per group. Each is needed by all
  three groups and most by its group.

Limits. The comparison is between groups of people, so anything else that differs between groups rides along; it is
consistent across all three groups and nine layers, which makes a group artefact unlikely. A layer is taken out at a
set of positions, not a set of neurons. Neuron has neuron-level masks and cannot be split this way from the saved
files. Mean ablation only.

For the paper this is the cleanest single statement of "written and used overlap without coinciding", and it comes
with a control built into the design. `21` §12 (added after) sets the swap beside this. §11 of `21` said other groups' masks carry nearly as much of a
group-mates' contrast as the group's mask; that compared classes of unequal size (other groups' masks are twice as
large on Layer-3). Per neuron the exact swap gives 1.9 to 2.6 times for the group's mask, the same direction and
about the same size as here. A linear per-layer attribution of the swap does not show the tilt at the name; it is
crude (see `21` §12).

