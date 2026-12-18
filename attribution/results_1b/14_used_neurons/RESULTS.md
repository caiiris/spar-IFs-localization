# 14_used_neurons results (N6, R3)

Status, 2026-12-11: **done on Neuron, Hybrid and Layer-3** (overnight lanes). Untuned checkpoints of the mentor's
retrains; per trained group 150 sampled neurons per class and 32 `Q-eval` questions, a leading `<eot>`. Written up
2026-12-11 evening from `out/<run>/report.md` and `used.json`. Standard errors, medians and the by-layer means are from
`checks/spread.py` → `checks/spread.txt`, added for this write-up (not in the spec; reads `used.json`, no model).

## 1. What was run

One neuron at a time, inside the forward pass, and the change of the group's mean answer loss:

- **reset@0.05, reset@0.25**: the neuron's input and output weights moved 5% or 25% of the way to the base model's.
- **mean**: the neuron's activation replaced by its mean over all tokens of 200 questions of the other groups.

Classes: the group's mask; the other trained groups' masks; on Neuron and Hybrid, neurons of the masked layers in no
mask ("web"). On Layer-3 every neuron of a masked layer is in some mask, so there is no third class, and "the group's
mask against the others'" compares different layers.

The spec's check (in-pass reset equals a weight reset) is asserted in the script for the first neuron of each run; the
runs completed, so it passed.

## 2. Findings

![All](used_all.png)

### Neuron

| Class | reset@0.25, mean over groups (range of group means; standard error within a group) | Share of neurons whose reset raises the loss | Median |
|---|---|---|---|
| The group's mask | +0.0016 to +0.0036 (±0.0004 to 0.0009) | 0.79 to 0.89 | +0.0004 to +0.0013 |
| Other groups' masks | −0.0003 to +0.0009 (±0.0002 to 0.0012) | 0.43 to 0.49 | −0.00008 to −0.00001 |
| No mask | −0.00002 to 0.00000 (±0.00001 to 0.00003) | 0.41 to 0.53 | about 0 |

**F1. On Neuron a single neuron of the group's mask matters, measurably, and a neuron outside it does not.** Four in
five of the mask's neurons raise the group's loss when moved a quarter of the way back. A neuron of another group's
mask is as likely to lower it as to raise it, and its mean is within about two standard errors of zero for every
group. A no-mask neuron does nothing (a hundred times smaller).

**F2. The effect is heavy-tailed.** Of 150 sampled mask neurons, the 8 largest hold 43 to 56% of the summed positive
effect; the largest single neuron costs +0.04 to +0.11 nats at 25%, the median +0.0004 to +0.0013. A few neurons of
other groups' masks are as large (the largest in the whole sample is one: L4.1778, +0.17 on group 1's questions).

**F3. It falls with depth.** Mean over the mask's sampled neurons at 25%: +0.0027 to +0.0055 in layers 0 to 4,
+0.0016 to +0.0041 in layers 5 to 9, +0.0004 to +0.0016 in layers 10 to 13. Same direction as the per-layer resets of
`10_norm_cancel` and `12_direct_indirect` (layer 0 costs most, layer 13 least).

**F4. As a classifier of the mask, one neuron's reset effect is somewhat below the first-order score and above the
gradient-size scores against other masks; against no-mask neurons the gradient-size scores do best.**
AUROC on the same sampled neurons, range over six groups:

| | reset@0.25 | mean ablation | first-order | gradient norm | SNIP | Fisher |
|---|---|---|---|---|---|---|
| Mask against other masks | 0.74 to 0.82 | 0.58 to 0.67 | 0.81 to 0.88 | 0.66 to 0.68 | 0.66 to 0.69 | 0.58 to 0.63 |
| Mask against no mask | 0.79 to 0.90 | 0.64 to 0.73 | 0.83 to 0.93 | 0.91 to 0.96 | 0.94 to 0.97 | 0.88 to 0.91 |

Two things follow. (a) "Is this neuron in a mask at all" is easy for gradient size (0.91 to 0.97) and "whose mask" is
not (0.66 to 0.69): gradient size finds neurons the masked training changed, for any group's questions. The signed
first-order score is the one that tells whose. This is the same split as `18_split` and `15_sides`. (b) The measured
single-neuron effect is not a better label than the first-order score here; with 32 questions it is noisier
(F6).

**F5. Mean ablation is a worse measure of the mask than the reset, and its large values are mostly not about the
group.** Its AUROC is 0.58 to 0.73. Its largest values are in layer 0 and are as often in another group's mask as in
the group's (L0.4790, another group's: +2.48 nats on group 0's questions while its 25% reset costs +0.016). The mean
is taken over all token positions, so it also removes how a neuron varies along the prompt, which has nothing to do
with whose fact is asked.

**F6. The 5% reset and the first-order score agree less than the spec assumed.** The spec said their agreement would
be forced (Taylor) and so not evidence. Rank correlation over the mask's sampled neurons: 0.63 (Neuron), 0.42
(Hybrid), 0.23 (Layer-3). reset@0.05 and reset@0.25 agree at 0.97 to 0.98, so one neuron's reset is in the linear
range, and the gap is not curvature. What differs is the data: 32 questions here, the question set of the score in
`02_scores`. So single-neuron effects from 32 questions are a noisy estimate, and where the two disagree I can't say
which is right. I have not checked the score's definition line by line against the reset used here.

### Hybrid

**F7. Weak and uneven.** Group 0: mask neurons +0.0008 (±0.0001) at 25%, 68% positive, AUROC against other masks 0.68
and against web-only neurons 0.77. Groups 3 and 5: +0.0002 (about two standard errors), 55% positive, AUROC 0.55 to
0.61 against either class. The first-order score on the same neurons: 0.64 to 0.79 against other masks, 0.66 to 0.90
against web-only.

**F8. For group 0, resetting a web-only neuron lowers the loss slightly on average** (−0.0003 ± 0.0001; 32% positive).
One group, three standard errors, 150 neurons: a hint in the direction of `03_resets` F6 and `10_norm_cancel` (the two
halves oppose each other), not a result. Groups 3 and 5 show nothing (+0.00003, +0.00006).

**F9. Two web-only neurons in layer 5 cost +8.5 and +3.3 nats under mean ablation and nothing under a reset**
(L5.6835, L5.6927; reset@0.25 +0.0001 and −0.002). They make group 0's "web" mean (+0.079) and should not be read as a
class effect. See F5 for the likely reason; not looked into further.

### Layer-3

**F10. Not readable.** One neuron's reset moves the loss by +0.00003 to +0.00005 at 25%, with standard errors of
0.00002 to 0.00003; 48 to 61% of neurons are positive; every AUROC of the measured effects is 0.47 to 0.52. A layer
has 8,192 neurons that were all trained on the group, so one neuron carries too little to see with 32 questions. The
first-order score separates the same neurons at 0.65 to 0.68, but on Layer-3 that is a comparison of layers.

## 3. Reading

On Neuron, where a group has about 650 neurons in a layer, the group's recall depends on its mask neurons one at a
time: most of them a little, a few a lot. This is the "used" side of "written against used", and for Neuron the two
mostly coincide at the level of single neurons: a neuron written by group g's rows is, four times in five, one whose
reset hurts group g, and a neuron written by another group's rows on average is not.

That last point sits beside `03_resets` F2, where resetting another group's whole mask costs this group +2.8 to +3.9
nats. The single-neuron means for other groups' masks here are too imprecise to add up (a standard error of 0.0002
per neuron becomes about 2 nats over 9,000 neurons), so this test neither confirms nor contradicts that the
bystander damage is a joint effect of many neurons (`10_norm_cancel`'s account). It would take a larger sample.

On the layer models a single neuron is the wrong unit for this test.

## 4. Against the spec

The spec made no numbered predictions. Its "known in advance" (5% reset = first-order plus noise) held only loosely
(F6). The old single-neuron number (0.66 on 4 people per group) is in the range found here for mean ablation on
Neuron (0.58 to 0.67 against other masks), but it is a different model and sample, so that is a coincidence of size,
not a replication.

## 5. What this can't show

- Joint effects. Everything here is one neuron with the rest trained.
- 150 neurons per class and group out of about 9,000 (Neuron) or 4,096 to 8,192 per layer; 32 questions per group, one
  draw of each. No intervals on the AUROCs in the report.
- A reset moves a neuron toward the base model. It measures dependence on what training changed in that neuron, and a
  neuron the model uses unchanged from the base model shows nothing.
- Mean ablation here uses a mean over all positions of other groups' questions (the toy used web rows, which are not
  on the machine); see F5 and F9.
- The class "other masks" on Layer-3 and Hybrid is other layers.
- The loss is the answer loss of the reset tests (`C.answer_stats`), not the first-token contrast of the pair tests, so
  that flaw does not apply here.

## 6. For the paper

Usable, for Neuron only, with the sample sizes: single mask neurons matter for their group (79 to 89% raise the loss
when partly reset; neurons of other masks 43 to 49%); the effect is heavy-tailed and largest in early layers;
gradient-size scores separate "in a mask" from "in no mask" (0.91 to 0.97) far better than "whose mask" (0.66 to
0.69), where the first-order score has 0.81 to 0.88. Not usable: anything from Layer-3; mean ablation as ground truth.

## 7. Open

1. More neurons from the other groups' masks (a few thousand, CPU-days or a GPU-hour), to settle whether the bystander
   damage of `03_resets` is visible one neuron at a time.
2. The same questions for the reset and for the first-order score, to see what F6's gap is.
3. Mean ablation with a per-position mean.
