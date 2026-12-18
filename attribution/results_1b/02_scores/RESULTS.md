# 02_scores results

Status, 2026-12-11 03:15 PT: **Hybrid, Layer-3 and Neuron done.** The base-model gradient control is running.
Sections 1 to 6 are Hybrid, written 2026-12-10 23:35 PT and not changed. **Section 7, added 2026-12-11, is Neuron and
Layer-3 and the comparison of the three models.**
Everything below is Hybrid, untuned, `Q-all` (40,550 prompts, every scored person), prompts with a leading `<eot>`.
Numbers: `out/hybrid/metrics.json`, `out/hybrid/analysis.json`. Plots made by `attribution/lab1b/analysis.py scores hybrid`.

Not in the spec, added while reading the output and marked where used: activation size as a score (`actsize`), the
per-layer table, and the first-order sums by class.

## 1. What was measured

Hybrid has three trained groups (0, 3, 5). Each has three layers; in each of those layers half the neurons (4,096) are the
group's mask and the other half are web-only. So inside one layer there are two sets of neurons with the same input, and
only one of them was ever updated by the group's rows. M3 asks whether a score puts the masked half above the web-only
half, and it is asked three times: with the group's own questions, with the other trained groups' questions, and with the
untrained groups' questions (1, 2, 4). The third stands in for never-trained people, which are not built yet.

Answer loss of the model on these prompts: 1.40, 1.06, 0.88 nats per token for groups 0, 3, 5; 5.7 for the untrained groups.

## 2. Findings

![M3 in three numbers](m3_hybrid.png)

| Score | Own questions | Other trained groups' questions | Untrained groups' questions | Split-half (M5) |
|---|---|---|---|---|
| First-order, −⟨∇L, ΔW⟩ | 0.80 (0.70 to 0.93) | 0.45 (0.39 to 0.54) | 0.30 (0.25 to 0.34) | 0.95 |
| SNIP | 0.78 (0.75 to 0.81) | 0.77 | 0.78 | 1.00 |
| Fisher | 0.73 (0.72 to 0.76) | 0.73 | 0.74 | 1.00 |
| Gradient norm | 0.69 (0.66 to 0.73) | 0.68 | 0.70 | 1.00 |
| Activation size at the name (added) | 0.66 (0.62 to 0.68) | 0.65 | 0.64 | |
| Activation contrast at the name (ratio) | 0.59 (0.55 to 0.61) | 0.51 | 0.46 | 1.00 |
| Activation contrast at the last prompt token | 0.53 | 0.51 | 0.48 | 0.71 |
| Activation contrast on the answer | 0.55 | 0.50 | 0.48 | 0.96 |
| Activation change from base at the name | 0.62 | 0.62 | 0.61 | 1.00 |
| Activation size, base model | 0.49 | 0.49 | 0.49 | |
| Activation contrast, base model | 0.50 | 0.50 | 0.50 | |
| ‖ΔW‖ (no questions) | 1.00 (0.99 to 1.00) | | | |

Mean over the three trained groups, range over groups in brackets. 0.50 is chance.

**F1. Three scores that use only the questions pick the masked half, and they pick it equally whoever is asked about.**
SNIP, Fisher and the gradient norm give 0.69 to 0.78 with the group's own questions, and the same to within 0.01 with other
trained groups' questions and with untrained groups' questions. They separate "neuron that personal data was written to"
from "neuron that only saw web text". They do not say whose.

**F2. The same is true of plain activation.** The masked half is more active than the web-only half on these prompts
(0.66 at the name), again for every group's questions alike, and not in the base model (0.49). The part of activation that
is specific to the group, the contrast against other groups' prompts, is small: 0.59 at the name, 0.53 to 0.55 elsewhere.

**F3. The first-order score is the only one that depends on whose questions are asked**: 0.80 for the group's own, 0.45
for other trained groups', 0.30 for untrained groups'. The last two are below chance.

**F4. ‖ΔW‖ separates the halves perfectly (1.00).** Masked neurons moved further from the base model than their web-only
neighbours, in every masked layer.

**F5. Across layers nothing query-only works.** M2 (the group's masked neurons against the other groups' masked neurons,
which sit in other layers) is 0.43 for SNIP and the gradient norm, 0.49 for Fisher, 0.57 for activation contrast at the
name, 0.71 for first-order. Where the top 1% of each score lies:

![Top 1% by class](m1_hybrid.png)

First-order puts 41% of its top 1% in the group's mask (chance 9%). SNIP, Fisher and the gradient norm put 5 to 10% there:
at chance or below, although inside a layer they prefer the masked half. Their top neurons are mostly in layers that hold
no mask.

Per layer and per group of questions (rows: the nine masked layers; columns: whose questions):

![Per layer](m3_layers_hybrid.png)

For first-order the high cells are where the layer's group and the questions' group agree. For SNIP and activation size
every column is the same.

## 3. Why this might be, and how sure

**F1, F2: why query-only scores see "written to" and not "whose".** For a neuron, the gradient of its weights is its input
times the error signal arriving at it. Its input row is shared by the whole layer, so differences between neurons of one
layer come from the error signal on the neuron's output and from its own activation. A neuron that fires more on these
prompts, and whose output weights are larger, gets a larger gradient and a larger weight-times-gradient, whatever the
person. F2 says the masked half fires more on the Q/A format for everyone; F4 says its weights moved more. That is enough
to give F1 with no reference to the group. I have not separated the two contributions (activation against output-weight
size); that is the S1 split in `04-existing-tests.md` and it is not run.

This is statement E1 of `09-what-each-test-shows.md` read in the negative: a gradient score separates groups where their
data activates different units, and inside a Hybrid layer the groups' data mostly does not (contrast 0.53 to 0.59). The
prediction written in §9.3 was that if the masked half is not more active on the group's data than on others', the
gradient scores fail M3 as a test of the group. They do.

**It also touches E3.** §9.3 reserved the pattern "above 0.5 for every group's questions and for never-trained people" for
the inverse Hessian ("marks units any group was written to, not whose"; toy only). Here that pattern appears with no
Hessian at all, in the plain query gradient and in activation. So if EK-FAC shows it on Hybrid too, the Hessian need not
be the cause. I can't say more: no EK-FAC score has been computed on Hybrid by us.

**F3: why first-order is different, and why this is a check and not a finding.** −⟨∇L_q, ΔW_n⟩ is the first-order estimate
of how much the loss on questions q rises if neuron n is put back to its base weights. ΔW_n of a masked neuron is the sum
of the updates made by the group's rows, each of which pointed down the gradient of that group's loss. So for the group's
own questions the product is positive by construction, as long as the gradient at the end of training still points along
the path. §9.5 lists this as forced. What F3 adds is the sign for everyone else, next point.

**F3, the below-chance numbers: the web-only half seems to work against the masks.** Added analysis, not in the spec.
Summing the first-order score over a class of neurons gives the predicted loss change if the whole class were reset
(a linear extrapolation to a full reset; see the caveat):

| Questions of | Group 0's mask | Web-only half of group 0's layers | Group 3's mask | Group 5's mask | All web-only | All 16 layers |
|---|---|---|---|---|---|---|
| Group 0 | **+31.9** | −19.3 | +0.6 | +3.1 | −30.1 | +1.4 |
| Group 3 | −4.4 | +1.5 | **+10.7** | −7.5 | +3.1 | −0.1 |
| Group 5 | −8.1 | +4.9 | +2.1 | **+8.2** | −0.7 | −0.1 |
| Group 1 (untrained) | −11.0 | +9.5 | −7.9 | −16.8 | +29.9 | −2.8 |
| Group 2 (untrained) | −13.7 | +11.6 | −7.7 | −18.0 | +33.4 | −2.8 |
| Group 4 (untrained) | −13.9 | +11.7 | −7.6 | −17.5 | +33.0 | −3.1 |

Nats per answer token, predicted for a full reset.

Read as directions:

- A group's mask helps its own people (positive on the diagonal).
- Every mask hurts the untrained groups' people (−8 to −18 each): resetting it is predicted to lower their loss.
- The web-only half does the opposite of the masks. It is predicted to help the untrained people (+30 to +33 if reset)
  and to hurt group 0 (−30).
- The two nearly cancel: the total over all neurons is between −3 and +1.4 nats for every group, although the parts are
  ten times larger.

A mechanism that would produce this: the group's rows can only change the masked neurons, so those neurons learn to push
the output toward the group's answers whenever a prompt of this format appears. On any other text that push is an error.
The rows that can change the web-only neurons then learn to subtract it. If so, the web-only half holds a correction
that is tied to the masks, and the masks alone are not a neutral slice of the model.

This is what test N5 (norm cancellation) was written to look for, found here through the gradients and not through the
MLP outputs. It would also explain the toy and Neuron observation that resetting one group's mask damages the others.

**How sure.** Not very, for three reasons. (1) These are first-order predictions at the trained weights extrapolated to
a full reset, and the loss near a memorized answer is strongly curved; sizes are not to be trusted, signs possibly. (2)
The untrained groups have loss 5.7, so their gradients are large and their sums weigh most. (3) I don't know which rows
were allowed to update the web-only neurons in Hybrid (web rows only, or also the untrained groups' rows), and the
mechanism depends on it. **This is a question for whoever trained Hybrid.**

**A prediction, written before the reset table is read** (`03_resets`, still running; I have seen one number from it, the
mean loss over all prompts after resetting the web-only half of group 0's layers by 5%, 5.31 against 3.4 with no
reset). If the cancellation is real, then at α = 0.05: resetting group 0's mask raises group 0's loss and lowers the
untrained groups'; resetting the web-only half of group 0's layers raises the untrained groups' loss by more than it
raises group 0's; and resetting whole layers (both halves) costs the untrained groups less than resetting the web-only
half alone. The one number seen fits the last part (whole layers at α = 0.25 gave a lower mean loss than the web-only half
did in the smoke test). If the reset table shows the web-only reset hurting group 0 as much as everyone else, the sign
pattern above is a first-order artefact and this section is withdrawn.

**Outcome, added 2026-12-11 evening (`03_resets/RESULTS.md` §2.4).** Two of the three parts held and one failed. At
α = 0.05, group 0's mask: group 0 +2.94, untrained −0.66 (held). Web-only half of group 0's layers: untrained +1.05,
group 0 +2.20, other trained groups +2.99 (failed: it hurts group 0 more than the untrained groups). Whole layers:
untrained −0.14 (held). By the rule above, the claim that the web-only half works against a trained group's answers is
withdrawn: a reset of it raises that group's loss. What stands is that the two halves compensate each other (whole
layers cost less than either half) and that the masks cost the untrained people while the web-only half helps them.

## 4. Against past results

| Past statement | Here |
|---|---|
| Neuron (1B): gradient scores find the mask. Layer-2/3: they point away (0.39 to 0.45). E1 and E2 explain one each | Hybrid inside a layer: query-only scores point *to* the masked half (0.69 to 0.78), so E2 ("a well-fit group has a smaller gradient on its own units") does not show inside a layer. But they point there for everyone, so it is not E1 either. Across layers (M2 0.43 to 0.49) they are at or below chance, like Layer-2/3 |
| Toy: masked neurons fire about 100 times more on all names after training; own/other ratio 1.34 | Same shape on the 1B: activation size separates masked from web-only for everyone (0.66), contrast between groups small (0.59). Much weaker than the toy |
| Toy: activation alone 0.74 to 0.76 against 0.69 to 0.79 for the gradient scores (E1) | Hybrid: activation size 0.66, gradient scores 0.69 to 0.78. Same order, and the same lack of group dependence |
| First-order score finds the mask (Neuron 0.82; forced) | 0.80 inside a layer. Forced. Group 5 lowest (0.70), group 0 highest (0.93); group 0 is also the least well fit (loss 1.40 against 0.88) |
| E3, toy only: the inverse Hessian marks written-to units, not whose | The same signature without a Hessian |

## 5. What this can't show

- Whether any neuron stores anything. All of these are correlations with a label.
- Whether the third column would look the same for never-trained people. The untrained groups are cohort people; if
  their rows were in the pack in some form, they are not a clean control. To check with the training manifest.
- Anything about documents or about EK-FAC.
- Whether the picture holds on scored tokens (§1.4c). Email answers start with the name; if the gradient is dominated by
  copy tokens, "whoever is asked about" could partly mean "any name". Per-field scores were not saved.

## 6. Open questions, with the test that would answer each

1. **Is the masks-against-web-only cancellation real?** `03_resets` on Hybrid, per group (running). Then N5 directly:
   cosine between the masked half's and the web-only half's contribution to the MLP output, per layer.
2. **Which rows updated the web-only neurons in Hybrid?** Ask the mentor; read the training config.
3. **Activation or output weights: what makes SNIP and Fisher prefer the masked half?** S1's split (activation size, error
   size, their agreement), per neuron.
4. **Does EK-FAC on Hybrid show F1's pattern or F3's?** Needs an EK-FAC fit on Hybrid. Abhinav has one on the new Neuron
   run; Neuron has no web-only half inside a mask's layer in the same sense, but M3 against the unmasked neurons of
   layers 0-13 is the nearest thing and will be in this folder when Neuron finishes.
5. **Do the scores change by field and on scored tokens?** Rerun `scores.py` per field (cost: the same pass, saved four
   ways).
6. **Group 0 against group 5** (first-order 0.93 against 0.70): fit, layer position (group 0 holds the first masked layer,
   5), or noise over three groups? Not answerable with three groups; the per-layer table suggests layer position (layer 5
   is the highest row), which the Layer-3 run will show again or not.

## 7. Neuron and Layer-3, and the three models side by side (added 2026-12-11 03:15 PT)

Untuned, `Q-all`, leading `<eot>`. Numbers: `out/<run>/metrics.json`, `out/<run>/analysis.json`. Plots by
`analysis.py scores <run>`: `m3_run6.png`, `m3_layers_run6.png`, `m1_run6.png`, `m1_runC.png`. Answer loss: Neuron 0.52
to 0.66 for its six groups; Layer-3 0.61, 0.41, 0.34 for groups 0, 3, 5 and 5.6 to 5.7 for the untrained groups.

Neuron has no untrained group, so "whose" has two columns, not three. In Neuron the unmasked neurons of layers 0 to 13
play the part of Hybrid's web-only half (46% of all neurons). Layer-3 has no unmasked neuron inside a masked layer, so the
inside-a-layer question can't be asked of it.

![Neuron](m3_run6.png)

### 7.1 Three questions per score

**Where** = AUROC of a group's masked neurons against the unmasked neurons of the same layer, asked with *other* groups'
questions (the score knows nothing of the group). **Whose** = (a) the same AUROC with the group's own questions, minus
with other trained groups' questions; (b) M2, the group's mask against the other groups' masks; (c) share of the score's
top 1% that is in the group's own mask.

| Score | Where: Neuron | Where: Hybrid | Own minus other: Neuron | Own minus other: Hybrid | M2: Neuron | M2: Hybrid | M2: Layer-3 | Top 1% in own mask: Neuron (chance 0.07) | Hybrid (0.09) | Layer-3 (0.19) |
|---|---|---|---|---|---|---|---|---|---|---|
| SNIP | 0.94 | 0.77 | +0.04 | +0.01 | 0.69 | 0.43 | 0.45 | 0.33 | 0.09 | 0.03 |
| Fisher | 0.92 | 0.73 | +0.04 | 0.00 | 0.63 | 0.49 | 0.49 | 0.51 | 0.10 | 0.14 |
| Gradient norm | 0.90 | 0.68 | +0.06 | +0.01 | 0.69 | 0.43 | 0.44 | 0.34 | 0.05 | 0.03 |
| Activation size on the answer | 0.88 | 0.66 | +0.06 | 0.00 | 0.61 | 0.50 | 0.50 | | | |
| Activation contrast on the answer | 0.37 | 0.50 | +0.37 | +0.05 | 0.80 | 0.55 | 0.50 | 0.93 | 0.22 | 0.15 |
| Activation contrast at the name | 0.40 | 0.51 | +0.30 | +0.08 | 0.75 | 0.57 | 0.53 | 0.77 | 0.28 | 0.22 |
| First-order, −⟨∇L, ΔW⟩ | 0.40 | 0.45 | +0.50 | +0.35 | 0.86 | 0.71 | 0.68 | 0.71 | 0.41 | 0.41 |
| ‖ΔW‖ (no questions) | 1.00 | 1.00 | | | | | | 0.17 | 0.33 | 0.33 |

**G1. "Where" is easy and nearly everything gets it.** With no knowledge of the group, SNIP, Fisher, the gradient norm
and plain activation size separate masked from unmasked neurons at 0.88 to 0.94 on Neuron (0.66 to 0.77 on Hybrid). So
does the weight change, perfectly. On the base model the same scores give 0.50.

**G2. On Neuron the gradient scores are mostly "where".** Asking about the group itself adds 0.04 to 0.06 to an AUROC that
is already 0.90 to 0.94. Their top 1% is 33 to 51% in the group's own mask and 45 to 65% in *other* groups' masks; almost
none of it is outside a mask. M2 is 0.63 to 0.69. So a gradient score's agreement with a Neuron mask, the number the paper
reports, is mostly "this neuron was written to by someone".

**G3. The activation contrast is the best query-only score for "whose" on Neuron, and it fails on the other two models.**
93% of its top 1% (on the answer) lies in the group's own mask on Neuron, chance 7%; M2 0.80. On Hybrid M2 is 0.55, on
Layer-3 0.50. Dividing by the other groups' activation removes what all groups share, which is what the gradient scores
keep.

**G4. First-order is "whose" on all three models** (M2 0.86, 0.71, 0.68; own minus other +0.50 and +0.35). It uses the
weight change, which no query-only method has. With other groups' questions it is below chance (0.40, 0.45): for them the
group's neurons are predicted to hurt.

**G5. On Layer-3 no query-only score finds anything.** M2 0.44 to 0.53 for all of them. SNIP and the gradient norm put 85%
of their top 1% in the layers that hold no mask (44% of neurons) and 3% in the group's own layers (chance 19%). This is
the earlier Layer-2/3 result ("they point away") with a leading `<eot>`.

**G6. First-order sums: on Neuron every other group's mask is predicted to hurt.** Summed over a class, as in §3
(nats per token for a full reset, linear extrapolation, signs only): a group's own mask +46 to +102; group 0's mask for
the other five groups' questions −34 to −72; the unmasked neurons of layers 0 to 13 −2.6 to −7.4; total +3 to +6.5. On
Layer-3: own mask +4.0 to +5.4, other masks −0.2 to −3.7, layers with no mask −0.8 to −1.4 for trained groups. So the
cancellation of §3 is not special to Hybrid's web-only half: on Neuron the other groups' masks do the cancelling. Group
0's mask stands out (its predicted harm to others is 3 to 10 times any other mask's); I have no explanation.

### 7.2 What changes in the reading of §3

§3 put the opposition between a mask and "the web-only half". With Neuron in hand the more general statement is: **a
group's mask is predicted to help its own people and hurt everyone else, and whatever else was trained at the same time
carries the correction.** In Hybrid that is the web-only half of the same layers; in Neuron, the other five masks. The
measured version on Hybrid is now in `10_norm_cancel` (resetting either half of layers 5, 7, 8, 10, 11 by 5% costs 0.5 to
2.3 nats, both halves together 0.04 to 0.17); the Neuron run of that test is done and not read yet.

### 7.3 Why, and how sure

- **G1, G2.** Same reasoning as §3 for F1 and F2: a neuron's gradient is its activation times the error signal reaching
  it; masked neurons are more active on this format for everyone and moved further. `17_hessian_mask` reports the same
  from Abhinav's fit with no prompt of ours (masked against unmasked by the activation second moment alone, 0.67 to 0.96).
  `18_split` (queued) separates activation from error signal.
- **G3, why contrast works on Neuron only.** A Neuron group's neurons were written by that group's rows alone in every
  layer, so their activation is group-specific. In Layer-3 and Hybrid a group's layers are read by every later group's
  layers and by every prompt; `05_circuit_name` shows a group's layers carry other groups' people (0.44 for B's layers).
  Untested as a cause.
- **How sure.** One seed per model. Neuron has no untrained group, so its "other" column is trained people only. All
  scores are over all answer tokens, Email included.

### 7.4 What this means for judging an influence method

A single agreement number against the mask mixes "where" and "whose". SNIP on Neuron (M3 0.98) and first-order (0.90)
look alike and are different things. The table an influence method should fill is the one above: the score with the
group's own questions, with other trained groups', with untrained groups', plus M2 and the top-1% split by class. An
EK-FAC score that gives 0.9 everywhere is finding "where", which ‖ΔW‖ and plain activation already do.

### 7.5 Open

1. EK-FAC in this table: not computed. Needs per-neuron scores from Abhinav's fit with queries by group.
2. First-order without the base model: replace ΔW by the gradient of the group's training documents (an influence
   function with the identity for the Hessian). Not run.
3. Group 0's mask on Neuron (G6).
4. Per field and on scored tokens (§6 point 5), still not saved.

## 8. Main table and what can be said about uncertainty (added 2026-12-11 evening)

`main_table.md` (built by `main_table.py`; every number with its two halves in `main_table.json`) is the fixed table
for the three models: sixteen rows chosen before the numbers were looked at (`LOG.md`), the three M3 questions, M2 and
the top 1%. It reproduces `out/<run>/metrics.md` where they overlap and adds activation size and the base-model
gradient controls for Neuron and Layer-3 (the base model and the prompts are the same for every run, so
`out/hybrid/grad_base.npz` is scored against each model's masks; all at 0.50).

**Intervals.** A bootstrap over people can't be made from what was saved: `scores.py` kept one sum per group and half,
and the halves are wordings (5 of the 10 `Q-all` questions of each person and field), with the same people in both.
What the table gives:

- **Over wordings**: a split-half standard error of the mean over groups. It is below 0.001 for most cells and at most
  0.006 (first-order M3 on Hybrid). For one group alone the two halves differ by up to 0.036 (the same cell); for every
  other row the largest single-group difference is under 0.02. With about 3,400 prompts per group and half (40,550 over six groups and two halves), the
  choice of wording moves a mean over groups by less than 0.01.
- **Over groups**: the range, which is the larger spread by far (first-order M3 on Hybrid 0.70 to 0.93; M2 on Neuron
  0.82 to 0.89). Three or six groups, one training run per model.
- **Over people: not measured.** It is at least the wording error. To get it, the gradient pass has to save sums per
  block of people (20 blocks per group would do); that is a GPU rerun of about 85 minutes per model and is not run.
- **Over neurons**: none given. An AUROC here is over all neurons of a class, a full count and not a sample.

So for the paper: report mean and range over groups, say that wording noise is below 0.01, and do not print a
confidence interval that reads as "over people" until the blocked pass exists.

