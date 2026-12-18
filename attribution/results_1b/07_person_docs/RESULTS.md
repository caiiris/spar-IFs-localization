# 07_person_docs results (N2, documents)

Status, 2026-12-11: **done on Layer-3, Hybrid and Neuron** (00:48, 02:42, 03:27 PT). Untuned checkpoints of the mentor's
retrains, documents with a leading `<eot>`, about 300 people A per model. Written up 2026-12-11 evening from
`out/<run>/report.md`.

## 1. What was run, and why it is the stronger person test

A is a person of a trained group and one of A's documents (it names A, then states some of A's attributes). B's version
is the same document with A's name replaced by B's. The metric is the summed log-probability of **all of A's fact
tokens** in the document. The gap is that metric on A's document minus on B's version: how much the right name helps the
model predict A's facts. An edit copies A's activations at the name positions into B's version.

Unlike `05`, `08` and `09`, this metric is not the first answer token, so the flaw logged on 2026-12-11 (the first token
is a country code or a format) does not apply here. The facts are mostly Birth City, Employer and Phone Number.

Pairs: about 1,600 with B in A's group ("same"), 1,600 with B in another trained group ("cross"), 89 to 106 with the
same first name; 568 to 577 documents. Pairs with a gap of 2 nats or less are left out. Harness checks exact on all
three models (largest 2e-4).

**Not checked: that these documents were rows of the training pack.** They are PANORAMA documents about the same people.

## 2. Findings

![Documents](person_doc.png)

Share of the gap closed by copying A's activations at the name, mean over people A (95% interval over people):

| Edit | Layer-3: same / cross | Neuron: same / cross | Hybrid: same / cross |
|---|---|---|---|
| Residual stream after layer 4 | 0.95 / 0.95 | 0.95 / 0.98 | 0.87 / 0.85 |
| Residual stream after layer 8 | 0.90 / 0.91 | 0.90 / 0.84 | 0.78 / 0.78 |
| Residual stream after layer 13 | 0.02 / 0.02 | 0.04 / 0.02 | 0.10 / 0.11 |
| All MLP neurons | 0.53 (0.48–0.58) / 0.53 (0.49–0.58) | 0.68 (0.63–0.73) / 0.82 (0.78–0.86) | 0.50 (0.43–0.56) / 0.44 (0.34–0.54) |
| Masked neurons of A's and B's groups together | 0.35 / 0.43 | **−0.11 (−0.20 to −0.02)** / 0.31 (0.25–0.37) | 0.10 / −0.02 |
| Masked neurons of A's group | 0.35 / 0.35 | −0.11 / 0.32 | 0.10 / 0.03 |
| Masked neurons of B's group | (same neurons) / 0.16 | (same) / 0.24 | (same) / −0.02 |
| Masked neurons of the remaining groups | 0.23 / 0.13 | 0.03 / 0.36 | −0.04 / −0.06 |
| Neurons of masked layers in no mask | none exist | −0.02 / 0.09 | **−0.53 / −0.58** |
| MLPs of layers with no mask | 0.27 / 0.28 | 0.01 / 0.00 | 0.19 / 0.19 |
| Top 100, chosen on the person's other pairs | 0.53 / 0.57 | 0.46 / 0.65 | 0.64 / 0.65 |
| 100 random neurons matched in size of change | 0.01 / 0.00 | −0.17 / 0.07 | −0.01 / −0.02 |
| Top 100, chosen on the same pair | 1.06 / 1.07 | 0.66 / 0.71 | 1.06 / 1.06 |

**F1. In documents too, all MLP neurons at the name tell group-mates apart.** Layer-3 0.53 against 0.53; Hybrid 0.50
against 0.44; Neuron 0.68 against 0.82 (Holm p = 2.5e-4). The toy's pattern (0.00 for group-mates against 0.76) is not
there for the neurons taken together. On Neuron group-mates are told apart less well than other pairs, by 0.14.

**F2. On Neuron, no class of neurons alone tells group-mates apart, and the masks do tell groups apart.** For
group-mates: the group's mask −0.11, the other five masks 0.03, the unmasked neurons −0.02, the top layers 0.01. All of
them together: 0.68. For pairs of different groups: A's mask 0.32, B's mask 0.24, the other four 0.36, unmasked 0.09,
which sum to about 1.0 against 0.82 together. So what separates two groups is carried piecewise by the masks, roughly
additively. What separates two people of one group appears only when every class is copied at once.

**F3. On Hybrid, copying one half of the layers alone makes things worse.** A's activations in the web-only half only:
−0.53 for group-mates and −0.58 across groups, that is, B's version moves a further half-gap away from A. The masked
neurons alone: about zero. All together: 0.44 to 0.50.

**F4. On Layer-3, A's group's layers carry more than B's group's layers** for pairs of different groups (0.35 against
0.16, Holm p = 3e-14). In questions the two were equal (`08_person_controls`: 0.46, 0.44).

**F5. A person's top 100 neurons from other pairs close half to two thirds of the gap**, and random neurons matched in
the size of their change close nothing (Layer-3, Hybrid) or move the wrong way (Neuron, group-mates: −0.17). Held out,
0.53–0.57 (Layer-3), 0.46–0.65 (Neuron), 0.64–0.65 (Hybrid). On Neuron the held-out set works less well for group-mates
(0.46 against 0.65, p = 4e-6).

**F6. The name still matters through layer 8 and not after layer 13**: 0.78 to 0.91 after layer 8, 0.02 to 0.11 after
layer 13.

## 3. Reading

**F2 and F3 are the same phenomenon as `10_norm_cancel`, seen through patching.** There, the parts of a layer trained on
different rows write components that cancel, and moving one part without the others costs far more than moving all of
them. Here, setting one part to A's values while the rest stay at B's is such a one-sided move. On Hybrid the web-only
half alone drives the output away from A (−0.55); on Neuron the group's mask alone does, slightly (−0.11). Only a
consistent set of activations reproduces A. This is a reading that fits both tests; neither test was designed to show
it, and it has not been tested directly.

**What this says about "the masks carry the group, not the person" on Neuron.** In documents, patching by class finds
exactly the toy's pattern for the mask classes: group differences are in the masks (0.31) and group-mate differences
are not (−0.11). But the group-mate difference exists (0.68 with all neurons). So the accurate statement is: on Neuron
a per-class edit can move the model between groups and cannot move it between two people of a group, although the
neurons jointly carry the person. For a per-neuron attribution score this is the unfavourable case: no subset that
follows the mask structure carries the person on its own. A held-out top-100 set does carry part of it (0.46), so
"no subset" is about mask classes, not about every small set.

**Layer-3 behaves differently** (F1, F4): classes are roughly additive for group-mates (0.35 + 0.23 + 0.27 = 0.85
against 0.53) and A's layers are where A's documents are told apart. With whole layers per group there is no partner
inside a layer to cancel against.

## 4. Against the predictions in the spec

| Prediction | Result |
|---|---|
| Layer-3: all MLP about the same for group-mates and other pairs (difference under 0.1) | Held: 0.53, 0.53 |
| Hybrid and Neuron: if the toy's reading holds anywhere, `cls_AB` closes less for group-mates than across groups | Neuron: yes (−0.11 against 0.31, p = 1.6e-15). Hybrid: no, both near zero (0.10, −0.02) |
| Residual after layer 13 near 0 | Held (0.02 to 0.11) |

## 5. What this can't show

- Where facts are stored. Every edit is at the name positions and copies activations in.
- That the documents were training rows.
- Anything about untrained groups.
- Which fact tokens drive the gap. The metric sums over all of A's fact tokens of a document; long values (phone
  numbers) weigh more, and part of a phone number is format.
- Stability of the held-out sets: they come from at most 5 other partners per type.
- Negative shares and sums that differ from the whole (F2, F3) say the edits interact. They do not locate anything.
- The same test with the route metrics fixed (`20`, `21`) has not been run; this folder does not depend on the first
  answer token, but its class edits use the same class definitions.
- The original models.

## 6. For the paper

The safest sentence: at the name, the MLP neurons of the three models jointly distinguish people of the same group
(0.50 to 0.68 of the gap closed in documents, against 0.44 to 0.82 for people of different groups). On Neuron, the
masked neurons alone distinguish groups and not group-mates (0.31 against −0.11). Rows for `record.md`: the "all MLP",
"A's and B's groups together" and "top 100 held out" rows with intervals (`out/<run>/report.json`).

## 7. Open questions, with the test that would answer each

1. **Is F2 the cancellation?** Copy A's activations into the group's mask and, at the same time, into the other masks'
   neurons in the same layers only; if the layer-wise consistent copy recovers the gap where the class-wise copy does
   not, it is. GPU, small.
2. **By fact type.** Split the gap by the attribute the fact tokens belong to (saved in `pairs.json`; CPU).
3. **Training rows.** Repeat on rows of the pack once they are on hand.
