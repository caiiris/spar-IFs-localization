# 10_norm_cancel results (N5)

Status, 2026-12-11: **done on Hybrid, Neuron and Layer-3** (02:47, 03:10, 03:28 PT). Untuned checkpoints of the mentor's
retrains, questions with a leading `<eot>`. Written up 2026-12-11 evening from `out/<run>/report.md` and `report.json`.

## 1. What was run

One layer's MLP at a time, a 5% reset (the rule of `03_resets`) of a set of its neurons: all; each group's masked
neurons; the neurons of the layer in no mask; random neurons, as many as a group's; a random half; a random eighth.

- **Geometry**, on the layer's inputs for 48 questions per trained group: the relative change of the MLP output `y`, the
  relative change after the norm that follows the MLP `n(y)`, the cosine between the old and new output, and the ratio of
  their sizes.
- **Loss**: the change in mean answer loss with the reset applied in the model, on 200 `Q-eval` questions per group
  (100 on Neuron). One random draw per set on Neuron.

The MLP output is a sum over neurons, so the output changes of disjoint sets add exactly (the report's first column of
"Do the parts add up" is 0.0000 everywhere). What is not additive is the loss.

## 2. Findings

![All](norm_all.png)

### 2.1 Neuron: one group's ~650 neurons in one layer

Mean over the six groups, per layer. Loss changes in nats.

| Layer | A group's neurons: that group / other groups | Random neurons, same count | The whole layer (8,192) | Neurons in no mask (~4,300) | rel `y`: group / whole layer | rel `n(y)`: group / whole layer |
|---|---|---|---|---|---|---|
| 0 | +2.69 / +0.83 | +0.01 / +0.04 | +0.10 | +0.01 | 0.093 / 0.085 | 0.170 / 0.064 |
| 1 | +1.96 / +0.29 | +0.08 / +0.06 | +0.02 | −0.02 | 0.100 / 0.092 | 0.160 / 0.057 |
| 2 | +1.23 / +0.12 | +0.02 / +0.02 | +0.04 | −0.03 | 0.119 / 0.097 | 0.175 / 0.057 |
| 3 | +1.12 / +0.10 | +0.01 / +0.00 | +0.04 | −0.02 | 0.139 / 0.106 | 0.186 / 0.055 |
| 4 | +1.00 / +0.10 | +0.00 / +0.00 | +0.02 | −0.02 | 0.140 / 0.113 | 0.176 / 0.052 |
| 5 | +0.72 / +0.08 | +0.01 / +0.00 | +0.02 | −0.03 | 0.140 / 0.115 | 0.160 / 0.054 |
| 6 | +0.75 / +0.09 | +0.01 / +0.01 | +0.01 | −0.01 | 0.130 / 0.120 | 0.153 / 0.053 |
| 7 | +1.14 / +0.12 | +0.01 / +0.00 | +0.02 | −0.02 | 0.152 / 0.120 | 0.168 / 0.054 |
| 8 | +1.03 / +0.15 | +0.01 / +0.01 | +0.01 | −0.01 | 0.142 / 0.124 | 0.152 / 0.049 |
| 9 | +1.28 / +0.09 | +0.00 / +0.00 | +0.02 | −0.00 | 0.152 / 0.120 | 0.156 / 0.054 |
| 10 | +0.54 / +0.04 | +0.00 / +0.01 | +0.02 | +0.00 | 0.105 / 0.112 | 0.109 / 0.058 |
| 11 | +0.45 / +0.04 | +0.01 / +0.00 | +0.02 | +0.00 | 0.102 / 0.105 | 0.108 / 0.060 |
| 12 | +0.42 / +0.02 | +0.01 / +0.01 | +0.02 | +0.00 | 0.088 / 0.099 | 0.092 / 0.059 |
| 13 | +0.06 / −0.00 | +0.00 / +0.00 | +0.03 | −0.00 | 0.035 / 0.098 | 0.034 / 0.059 |

**F1. A whole-layer reset costs 10 to 100 times less than a reset of one group's neurons in that layer, although it
contains them.** One group's ~650 neurons: +0.4 to +2.7 nats for that group in layers 0 to 12. All 8,192: +0.01 to
+0.10. The same number of random neurons: 0.00 to 0.08.

**F2. One group's 8% of a layer changes the layer's output as much as resetting the whole layer does** (relative change
0.09 to 0.15 against 0.09 to 0.12, layers 0 to 12).

**F3. The six groups' changes cancel.** The size of the summed change is 0.13 to 0.18 of the sum of the parts' sizes
(layers 0 to 12), and the cosine between two groups' output changes is −0.17 (−0.12 to −0.18). Six equal vectors that
sum to zero have pairwise cosine −0.20. So within a layer, each group's neurons write a large component that the other
groups' neurons together write the opposite of. Layer 13 is the exception (ratio 0.42, cosine +0.03).

**F4. A whole-layer reset is mostly a rescaling; a group's reset is a rotation.** Whole layer: the output shrinks to 0.88
to 0.92 of its size and keeps its direction (cosine 0.9986 to 0.9993), and the norm after the MLP removes about half of
the change (0.09–0.12 before, 0.05–0.06 after). A group's neurons: the size stays (0.99 to 1.00), the direction moves
(cosine 0.987 to 0.995), and the change is larger after the norm than before it (0.15–0.19 against 0.09–0.15, layers 0
to 9).

**F5. Early layers matter most for the loss and the last masked layer hardly at all.** A group's neurons in layer 0:
+2.7 nats for the group and +0.8 for the others. In layer 13: +0.06 and 0.00, where the output also changes least
(0.035).

### 2.2 Hybrid: the two halves of a layer

| Layer (group) | Masked half: that group / other trained | Web-only half, all trained | Whole layer | Random half | Size of the summed change / sum of sizes |
|---|---|---|---|---|---|
| 5 (0) | +1.21 / +0.88 | +0.49 | +0.17 | +0.08 | 0.26 |
| 6 (3) | +0.32 / +0.22 | −0.05 | +0.05 | +0.03 | 0.57 |
| 7 (5) | +0.54 / +0.45 | +1.19 | +0.04 | +0.01 | 0.33 |
| 8 (0) | +1.07 / +0.58 | +1.22 | +0.09 | +0.03 | 0.31 |
| 9 (3) | +0.32 / +0.13 | −0.02 | +0.07 | +0.04 | 0.57 |
| 10 (5) | +1.22 / +1.00 | +2.32 | +0.05 | +0.02 | 0.24 |
| 11 (0) | +1.01 / +0.20 | +0.53 | +0.07 | +0.02 | 0.38 |
| 12 (3) | +0.25 / +0.01 | +0.00 | +0.05 | +0.02 | 0.54 |
| 13 (5) | +0.24 / −0.00 | +0.02 | +0.05 | +0.02 | 0.53 |

**F6. Either half alone costs 3 to 50 times more than the whole layer, and a random half costs less than the whole
layer.** So the cost is not about the share of the layer that is touched. It is about touching one of the two trained
halves without the other.

**F7. The two halves' output changes point against each other.** With two parts, a ratio of 0.24 to 0.38 (layers 5, 7,
8, 10, 11) means the masked half's change and the web-only half's change are close to opposite; 0.53 to 0.57 (layers 6,
9, 12, 13) means partly opposite. A masked-half reset changes the output by 0.12 to 0.34 and the whole layer by 0.09 to
0.13.

**F8. Group 3's layers (6, 9, 12) and layer 13 are the weakly coupled ones**: the web-only half there costs nothing
(−0.05 to +0.02), the masked half costs least (+0.24 to +0.32), and the two halves cancel least. This is the same
pattern as `03_resets` F10.

**F9. Late masked layers are specific, early ones are not.** Layers 11 to 13: the masked half costs its group +0.24 to
+1.01 and the other trained groups 0.00 to +0.20. Layers 5 to 10: the others lose 40 to 80% of what the group loses.

### 2.3 Layer-3: no structure inside a layer

Every neuron of a masked layer belongs to one group, so only all / half / eighth exist. Whole layer: +0.01 to +0.07
nats per layer (5 to 13). Random half: +0.00 to +0.02. Random eighth: 0.00. Output change: 0.06–0.09, 0.04–0.05,
0.01–0.02. The cost falls smoothly with the share of the layer.

### 2.4 Layers without masks

On all three models, layers with no mask (0 to 4 on Hybrid and Layer-3; 14 and 15 everywhere) change by 0.01 to 0.03
and cost between −0.04 and 0.00 nats.

## 3. Reading

**The spec's question, "does a reset's effect depend on how much of a layer it touches", has the answer: on which
neurons, not on how many.** Random subsets of any size cost little and scale smoothly. Subsets that follow the training
partition (one group's mask on Neuron, one half on Hybrid) cost far more than their supersets.

**Why, as far as this test goes.** The parts of a layer that were trained on different rows write components that
cancel in the layer's output (F3, F7). Moving every part by 5% scales the cancelling components together, and the norm
removes much of a pure rescaling (F4). Moving one part leaves the rest uncompensated: the output rotates, and the loss
rises for the group and, less, for everyone.

**Why would training produce this?** A guess, not tested. Under the elementwise mask a group's rows can change only
that group's neurons, while the forward pass runs all neurons. Group B's neurons fire on group A's documents (same
format) and write what they learned for B's people. A's neurons are the only ones A's rows can change, so they learn to
write A's answers and to subtract what the others write. Each group does this to the other five. That gives parts that
are large, mutually opposed and nearly cancelling. On Hybrid the web-only half plays the part of "the others".

**What this explains elsewhere.**
- `03_resets` F2, F3: resetting one whole mask on Neuron damages every group, and the same number of neurons spread over
  all masks does far less. A spread reset moves every part a little and keeps the balance.
- `03_resets` F8: on Hybrid whole layers cost less than either half.
- `04_mattr` §3, candidate 2 ("the masks are coupled"): supported for Neuron and Hybrid in output space.

**What it means for the paper's reference score.** A partial reset of a set of neurons, and its linear term (the
first-order score summed over a set), measure two things at once on Neuron and Hybrid: what the set writes for the
group, and what it cancels for everyone. Resets of masks with different layouts are not comparable in size. On
Layer-3, where a group has whole layers, this confound is absent inside a layer.

## 4. Against the predictions in the spec

| Prediction | Result |
|---|---|
| `all` has cosine nearer 1 and a smaller change after the norm than before; its loss change is smaller than a group's in the same layer | Held on Neuron and on Hybrid's masked layers |
| Hybrid: the masked half and the web-only half each cost more than the whole layer | Held for the masked half in all nine layers; for the web-only half in layers 5, 7, 8, 10, 11 and not in 6, 9, 12, 13 |
| Random neurons, as many as a group's, cost much less than the group's | Held (0.00–0.08 against 0.4–2.7 on Neuron) |
| The cancellation may be weaker on the 1B than on the toy | It is about as strong: toy +3.56 against +0.05; here +2.69 against +0.10 in layer 0 |

## 5. What this can't show

- Why a group's reset raises other groups' loss downstream. The geometry is measured at one layer's output; the loss is
  measured at the end.
- That the cancelling component is "the other groups' answers". Only its size and direction relative to the other
  parts were measured, not what it decodes to.
- Statistical precision of the loss columns: 100 to 200 questions per group, one draw of each random set on Neuron, no
  intervals. Random-set rows on Neuron vary by up to 0.25 (layer 1, group 5), so differences below about 0.1 nats are
  not to be read.
- Geometry is on question prompts, all positions pooled (every second position). Training documents were not on the
  machine.
- One α (0.05), one layer at a time. Resetting a group's mask in all layers at once is `03_resets`.
- The original Neuron model.

## 6. Open questions, with the test that would answer each

1. **What does the cancelling component decode to?** Project a group's output change through the unembedding (or the
   lens of `11_lens`) on that group's and other groups' questions. GPU, small.
2. **Is the cancellation present at the name, at the answer, or at every position?** Split the geometry by position.
3. **Does the first-order score summed over a mask predict the sign and size of these resets per layer?** CPU:
   `02_scores` has the per-neuron first-order scores; sum by layer and group and compare with table 2.1.
4. **Is the guess about training right?** It predicts that on a document of group A the other groups' neurons fire about
   as much as A's (in early layers `18_split` finds exactly that) and that ablating group B's neurons changes A's
   answers toward B-like strings. `23_circuit_off` reads what the model writes after an ablation.
