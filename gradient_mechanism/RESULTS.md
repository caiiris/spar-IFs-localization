# Results: why gradient attribution points at the mask in run 6 and not in B and C

## Summary

### The question

Abhinav scored model weights with gradient-based attribution and asked whether the scores point at the weights where each group of facts was trained. His score for group \(g\) and weight \(p\) is \(r_g[p] = (H^{-1}\bar d_g)[p]\,\bar q_g[p]\):

- \(\bar d_g\): the mean gradient of the group's **documents** (prose about its people);
- \(\bar q_g\): the mean gradient of 16 **queries** (question-and-answer prompts the model answers correctly);
- \(H^{-1}\): an approximate inverse Hessian (**EK-FAC**), which rescales each direction by how curved the loss is along it.

On our models it scores at chance with his default settings. With better settings it points at the right weights in run 6 and below chance in B and C. **The question is why**: which steps of the calculation cause each outcome, and what property of the trained models the signal reflects.

### The models

| model | what each PII group was allowed to train | groups that trained |
|---|---|---|
| run 6 | 9,064 whole MLP neurons, scattered at random over layers 0–13 (about 650 per layer) | all six |
| B | two whole MLP layers: group 0 owns 8 and 11, group 3 owns 9 and 12, group 5 owns 10 and 13 | 0, 3, 5 |
| C | three whole MLP layers: 5+8+11, 6+9+12, 7+10+13 | 0, 3, 5 |

A group's facts updated only its own weights. Web text (57% of training rows) updated every weight. Groups 1, 2 and 4 in B and C are in the data but never trained, which makes them a "nothing learned" reference. All six groups are synthetic people with PII fields (200 people each), so everything here is about one kind of fact.

**AUROC**, used throughout: the chance that a randomly chosen weight (or neuron) of the group's own mask scores higher than one from the comparison set. 0.5 is chance, 1 is perfect, and below 0.5 means the score points *away* from the mask.

### Run 6: the signal is there; his default steps remove it

![run 6 steps](figs/s1_run6_steps.png)

*His pipeline, rerun from scratch and validated against his exported numbers (rank correlation 0.998–1.000). Each column changes one step. The test: a group's own neurons against other groups' neurons, all of layers 0–13 ranked together. Dots are the six groups.*

- **The document gradient's size alone separates a group's neurons from the others** (AUROC 0.75–0.78).
- **Two steps remove most of it:**
  - *Keeping the sign* (0.67–0.71 → 0.54–0.57 per neuron; 0.50 for single weights, his default). The document and query gradients barely agree on which way to push each weight, so signed products cancel. About half of the disagreement is noise: each query is a different person and fact, so a mean over 16 queries can't have a cosine above about 0.37–0.55 with anything, even a perfect match.
  - *The inverse Hessian, when all layers are ranked together* (0.73–0.76 → 0.67–0.71). It divides by the covariance of each layer's inputs, which grows about 50× with depth, so deep layers shrink. A ranking pooled over layers then becomes partly a ranking of layers. The activation-factor-only variant reproduces the whole drop; the gradient-factor-only variant causes none. Within a single layer, the Hessian costs much less.
- **Why the size points at the owner:** the owner's data activates its own neurons 1.5–1.7× more than other groups' data (6 of 6 groups). This appears between training steps 1,000 and 2,000, exactly when the group's loss falls. A weight's gradient scales with how strongly the input activates it, whatever direction the error points.

![per-neuron sizes](figs/s5_neurons.png)

*Per neuron, at the group's own units: log gradient size from the owner's documents minus from the other trained groups' documents. Run 6 is shifted right (the owner's data drives its neurons harder); B and C are centred just below 0.*

### B and C: no owner signal under any test; the below-chance AUROCs come from three other things

![fair tests](figs/s2_fair_tests.png)

*Two tests, on all three designs. Test A fixes the group and compares locations: in run 6 within each layer, in B and C across layers, with layer scale removed using the never-trained groups. Test B fixes the location and compares groups. Run 6's dots are per group (A) or per layer and group (B); B and C have fewer, because they have fewer owned locations.*

- **Neither test finds the owner standing out in B or C**, for the document gradient, the query gradient, after EK-FAC, or his final score. The effects are small and slightly negative: between about 0% (query gradient) and 17% (document gradient in B) below the other groups. In run 6, both tests give about +1.2 (natural log, about 3.4×), with every one of the 84 layer-by-group cells positive. So the gap between designs isn't caused by which test is used.
- **His very low AUROCs (own layers ranked against all layers 0–13: 0.04–0.30 on his exported numbers, 0.12–0.39 in his C plot) come from three things. Only the third is owner-specific, and it's small:**

![B and C layer profiles](figs/s3_bc_layers.png)

*Each group's score per layer (log, the group's own average removed). Shaded: the masked layers. Big dots: the group's own layers. Grey dashed: never-trained groups.*

1. **EK-FAC scores deep layers low (bottom row), and the masks are all deep.** Every group's score falls steadily with depth after the Hessian, including the never-trained groups. The raw document gradient (top row) has no such trend. Any mask in layers 5–13 ranks low against layers 0–4.
2. **Every trained group scores low across the whole masked region compared with the never-trained groups (top row, coloured below grey).** This is still there after removing depth using the never-trained groups. It isn't specific to the owner: at each layer, all three trained groups sit close together.
3. **A small owner-low effect at the early owned layers** (next figure).

![B and C ablation vs gradient](figs/s6_ablation.png)

*Each point is one owned layer. x: how much more ablating the layer hurts the owner than the other trained groups (from E4). y: the owner's gradient minus the others' at that layer.*

- At the early owned layers, which ablation shows every trained group needs, the owner's document gradient is on average 11% below the others' (range 3–23%). At the last owned layers (12–13), which mostly matter for the owner, it's within ±5%. **The gradient never clearly points at the owner, even where the layer is owner-specific.** His final score shows no clear relation.
- *Confound:* the owner-specific layers are also the deepest, so "early vs last owned layer" and "shared vs owner-specific" can't be separated here.
- **Why the owner is low where it trained: the reading that fits** (measured on training rows; detail in the record). At the end of training, the owner's mean gradient on its own weights still points toward "keep changing them", and web text's points back the other way. In training's own mix, the two roughly balance along that direction. So the owner's consistent direction is largely used up there, while other groups, which never trained those weights, keep theirs. It isn't weight decay: the owner's gradient points *with* the base weight, not against it.

![B and C error profiles](figs/s4_bc_error.png)

*Same training rows through the trained model and the base model, per group and layer. Solid and dashed: size of the error flowing back into each layer's MLP output. Dotted: neuron activation.*

- **Where item 2 comes from: the backpropagated error, not the activations.** Relative to the base model, activations changed the same way for every group (dotted lines overlap). The error's squared size fell about 20× for trained groups at every layer (their loss is low) and rose about 3× for never-trained groups. The two profiles have different shapes: the trained groups' fall is largest at the first masked layers (B layer 8, C layers 6–9) and smallest just before the masked region (B layers 4–7). The never-trained groups' rise is smallest at those same first masked layers. The gap between the two profiles is the masked-region low. Why the profiles have these shapes is not known.

### How sure we are

| claim | evidence | confidence |
|---|---|---|
| In run 6, the sign step and the Hessian (with all layers ranked together) remove most of the signal | pipeline rerun from scratch, validated against his numbers, every step switched separately, all 6 groups | high |
| In run 6, the signal is the gradient's size, which follows the owner's data activating its neurons more | activation owner-high in 6/6 groups; appears with learning; size alone 0.75–0.78, direction alone 0.54–0.63 | high |
| In B and C, no score points at the owner, by any test we tried | both tests, four statistics, his exported numbers (B's gradients reproduced exactly) | high for "no owner-high signal"; the slight owner-low is small |
| His B/C below-chance AUROCs are mostly the EK-FAC depth trend plus the trained-group low across the masked region | the depth trend appears for every group, including never-trained; the owner-specific part is small | high for the depth trend; the B/C rerun with each Hessian factor switched is running |
| The owner-low comes from a tug of war along the trained direction | 3 predictions held on training rows; base model shows 0; the two halves of the data agree | medium: measured on training rows, not on his prose documents, and on raw gradients rather than Adam's normalised updates |
| The masked-region low is in the error, not the activations | E1 decomposition, base model shows nothing | located, not explained |
| The designs differ because run 6's mask forces neurons that respond to one group and B/C's doesn't | fits everything above | hypothesis; untested (a direct test would need a new mask design, see the record) |

### What this means for localization

- **End-of-training gradients report which weights a group's data drives hard, not where its facts were written.** These coincide when the facts sit in units that respond to that group only (run 6). They come apart when the facts sit in weights every input passes through (B, C).
- **In B and C, a group's facts can only have been written directly into that group's layers.** Only its PII updated them, and web text, which updated everything else, never mentions those people. So the method fails on this design; the facts aren't somewhere else. Which owned layer does what is still open.
- **For any gradient score:** compare groups at the same location, remove each group's overall level, rank by magnitude rather than sign, and don't pool layers whose scales differ. Use never-trained groups as the "nothing learned" baseline.
- **The mask is an imperfect ground truth for B and C.** Ablation shows the early owned layers are shared machinery. Checking against what each layer *does* (resetting it to the base model, activation patching, logit lens) is the next step; the planned checks are listed under [Where B and C stored the facts](#where-b-and-c-stored-the-facts-what-can-be-checked).

### Not claimed

- Anything about where facts are stored or how they're computed. Ablation shows what recall needs, not where facts are written.
- That this explains the authors' released model. There, his own plot shows EK-FAC working (own mask 0.73–0.79), and other groups' masks also score well above chance (0.60–0.70), so it's partly "this is a PII weight".
- That it holds beyond synthetic PII facts in one question format, or for models trained without masks.

### Status

- **Done:** the run 6 rerun with each step switched; the fair-test comparison; the size-vs-direction split; the B/C ablation comparison; the masked-region decomposition.
- **Running:** his pipeline on B and C (gradients validated; EK-FAC fit queued). It checks the prediction, written down before any output, that no variant makes the owner stand out in B or C.
- **Open:** why the error falls most at the early masked layers; why EK-FAC's down-projection rescaling isn't explained by mean curvature.

---

# Detailed record

The record of every analysis, in the order it was done. Superseded statements are marked where they were corrected.

## The question in detail

Abhinav scored parameters with gradient-based attribution (EK-FAC influence, and a per-weight score \(r_g = (H^{-1}\bar d_g)\cdot\bar q_g\)) and compared the rankings with the masks. Run on our models with his code, it gives:

- **chance** for his default ranking (signed single weights) in run 6, B and C;
- in **run 6**, a group's own neurons scoring *above* other groups' neurons, once magnitudes are used and groups are compared with each other;
- in **B and C**, a group's own mask layers scoring *below* the other trained groups' at the same layer, under EK-FAC, cosine and the per-weight score. His Run C plots (below) show a related but different test: a group's own mask layers ranked against **all** other layers 0–13 come out far below chance (AUROC 0.12–0.39), and so do the other groups' masks under the same ranking (0.21–0.35);
- on the **authors' released model** (his comparison plot, driver's license field), EK-FAC localizes above chance (own mask 0.73–0.79; other groups' masks 0.60–0.61), and slightly higher without the inverse Hessian (0.79–0.83; other masks 0.68–0.70).

**The question here is why.** It has two parts:

1. **Which steps of the calculation produce each outcome?** (A question about the method.)
2. **What property of the trained model does the surviving signal reflect?** (A question about the models.)

Out of scope here, though touched below: where facts are stored, and circuits. Nothing in this file measures storage.

## How far we've gotten

### Part 1, the calculation: mostly answered for run 6; for B and C, mostly depth plus a small owner effect

From the per-neuron factors his pipeline exported (details in [Why Abhinav got what he got](#why-abhinav-got-what-he-got-every-factor-in-his-score)):

Owner's neurons against other groups' owned neurons, AUROC, range over the 6 groups, gate and up rows summed per neuron (`pw_within_layer.py`). "Pooled" ranks all neurons of layers 0–13 together, as he does; "within layer" averages per-layer AUROCs, so differences in overall scale between layers can't matter. The last column is the share of variance of the log statistic explained by layer and matrix (`pw_varshare.py`).

| step of his calculation | pooled | within layer | layer × matrix share of variance |
|---|---|---|---|
| mean document gradient, raw \(\bar d^2\) | 0.85–0.88 | 0.87–0.90 | 14–22% |
| apply the EK-FAC inverse Hessian, \(u^2\) | **0.64–0.66** | **0.79–0.84** | **77–81%** |
| query gradient alone \(\bar q^2\) | 0.62–0.68 | 0.66–0.73 | 26–34% |
| the product, as magnitude \(\sum\lvert r\rvert\) | 0.68–0.72 | 0.75–0.80 | 38–55% |
| keep the sign \(\sum r\) | 0.53–0.57 | 0.53–0.58 | |
| signed single weights (his default) | 0.50 | | |

- **What this establishes:** on run 6, his chance result is not "the gradients carry no ownership information". The raw document gradient carries a lot, and the default steps remove it, in this order of size:
  1. *Sign:* the owner's weights are large in both directions, so they fill both ends of a signed ranking; this takes any score to about 0.5. The size and the sign of \(r = u\cdot\bar q\) are set separately:
     - *Size:* both the document and the query gradient are large on the owner's neurons, which fire on the owner's data.
     - *Sign:* whether the two push a weight the same way, and on the owner's neurons they barely agree. The median cosine between \(\bar d_g\) and \(\bar q_g\) over a neuron's weights (`pw_signs.py`) is +0.08 to +0.27 on gate and up and +0.05 to +0.12 on down; on other groups' neurons it's +0.02 to +0.12.
     - So 38–44% of the owner's neurons have negative \(\sum r\) per matrix, against 44–48% of other groups' neurons.
     - *Why they disagree:* the hypothesis "prose documents put loss on every token, queries only on the answer" was tested and **failed** (see "Rerun of his pipeline" below: training rows in the query's own format, with loss on answer tokens only, agree with the query *less* than prose documents do).
  2. *Hessian × pooling:* the inverse Hessian makes layers and matrices differ far more in overall scale (from 14–22% of the variance to 77–81%), so a ranking pooled over layers becomes mostly a ranking of layers. Within a layer the Hessian costs much less (0.87–0.90 to 0.79–0.84).
  3. *Query:* multiplying by the query gradient, which carries less ownership signal than the document gradient.
- **Correction to an earlier version of this file:** it said the Hessian's drop happens because "the owner's neurons get divided by more curvature". That accounts for at most the smaller within-layer part. Most of the pooled drop (about three quarters on gate and up) is the between-layer scale effect above. The owner's neurons do get a lower gain \(u^2/\bar d^2\) than other groups' neurons (AUROC 0.28–0.33), but I haven't checked how much of that is within-layer.
- **What it doesn't establish:**
  - These numbers come from exported per-neuron sums. The rerun with each step switched has since confirmed them; see [Rerun of his pipeline on run 6](#rerun-of-his-pipeline-on-run-6-each-step-switched-done-2026-11-11).
  - It's on our models. On the released model, his own plot shows EK-FAC working (0.73–0.79), and better without the Hessian (0.79–0.83). But the other groups' masks rise too (0.60–0.61 to 0.68–0.70), so the gap between own and other masks is 0.13–0.18 with the Hessian and 0.09–0.14 without (per group, read off his plot). **On the released model, the Hessian does not visibly hurt the owner-specific part.** Our run 6 result shouldn't be generalised to it.
  - **Why EK-FAC scales layers so differently: partly answered** (`q2_curvature.py`, EK-FAC refit pass 1 on run 6, compared with his export).
    - Measured: after the inverse Hessian, the per-layer score falls almost steadily with depth (Spearman −0.93 to −0.99 in all three runs); the raw document gradient doesn't in B and C (−0.24 to +0.45).
    - *Gate and up: mostly the input scale.* The input to gate and up is the normalised residual stream, and its mean square grows about 50× from layer 0 (0.016) to layer 15 (0.77). So the K-FAC curvature (mean input² × mean output-gradient²) rises with depth (Spearman +0.62 to +0.65). Per layer, it tracks how much the Hessian shrinks the gradient (Pearson +0.66 to +0.73 between \(\log(u^2/\bar d^2)\) and \(-2\log\) curvature).
    - *Down: not explained by mean curvature.* Down's curvature *falls* with depth (Spearman −0.88), yet the Hessian still shrinks deep layers more (gain vs depth −0.72). So the mean eigenvalue isn't the whole story. The likely factor is alignment: how much of a layer's mean gradient lies in its high-curvature directions, which get divided by large eigenvalues, against the tail, which only gets the damping. The rerun's activation-only, gradient-only and K-FAC variants will separate these per layer.
    - The curvature here is from my refit, and the gains from his export. The refit was later checked against his export (rank correlation 0.998–1.000 per neuron).
    - The rerun's factor variants later showed that the activation factor alone reproduces the whole Hessian effect on run 6's neuron test. That covers the AUROC; the per-layer behaviour of down hasn't been broken down by factor.
- **B and C:** the owner-low result is weak and depends on normalisation. If each group's overall level is removed (README's version), the document gradient is owner-lowest at 6/6 (B) and 9/9 (C) layers. If not, 4/6 and 6–8/9, and after the Hessian 2/6 and 3–4/9. The choice of normalisation was made after seeing the data, so I can't call either one right yet.
- **B and C under the contrast fixed below** (applied to his exported numbers, so *not blind*; natural-log contrast \(c\), owner-low count, exact one-sided p):
  | statistic | B gate / up / down | C gate / up / down |
  |---|---|---|
  | raw document gradient \(\bar d^2\) | −0.14 / −0.25 / −0.08; 5/6 each; p 0.01–0.02 | −0.06 / −0.09 / −0.05; 8, 8, 7 of 9; p 0.004 |
  | after the Hessian \(u^2\) | −0.06 / −0.06 / −0.02; 5/6 each; p 0.02–0.16 | −0.03 / −0.04 / −0.02; 8/9 each; p 0.02–0.03 |
  | query gradient \(\bar q^2\) | −0.01 / −0.04 / +0.02; p 0.23–0.66 | −0.03 / −0.06 / +0.01; p 0.09–0.55 |
  | his score \(\sum\lvert r\rvert\) | −0.04 / −0.04 / −0.03; 4–5 of 6; p 0.05–0.17 | −0.02 / −0.03 / −0.02; 5–7 of 9; p 0.06–0.20 |

  Read: in B and C the owner-low direction is consistent and comes from the document gradient. The Hessian keeps the direction but shrinks it by about half. The query gradient carries none, and his final score is borderline. The effects are small: a few percent to about 20% below the other groups. With 6 and 9 layers, the p-values have little resolution.

### Checking against Abhinav's own plots

He shared four plots, which are not included here.

His plots use 8 people and 32 questions per group, a newer query set than the ek96 queries his exported sums come from. So they shouldn't match our numbers exactly, only in direction.

**Run C, layers ranked by \(\sum\lvert r\rvert\)** (his first plot; own mask layers against all other layers 0–13). Same test reproduced from his export (`pw_layer_check.py`), next to a ranking that uses nothing but depth (shallower = higher):

| group | his plot: own (other masks), group mean, every document | his export, our reproduction: own (other masks) | depth only: own | Spearman(layer score, depth), export |
|---|---|---|---|---|
| 0 (owns layers 5, 8, 11) | 0.39 (0.21) | 0.30 (0.26) | 0.36 | −0.85 |
| 3 (owns layers 6, 9, 12) | 0.15 (0.33) | 0.06 (0.38) | 0.27 | −0.92 |
| 5 (owns layers 7, 10, 13) | 0.12 (0.35) | 0.21 (0.30) | 0.18 | −0.87 |

B behaves the same way. Owned layers are 8–13; the layer score falls with depth at Spearman −0.98 to −0.99; own AUROCs are 0.04–0.17 against 0.08–0.25 for depth only.

What this says:

- **Consistent with what we found, in direction.** Own mask layers rank low, and the signed version is no better. His neuron-level signed plot is near chance (0.40–0.58, own ≈ other masks), matching our "the sign step takes everything to about 0.5".
- **His B/C "below chance" is mostly depth, not ownership** (partly revised in the next subsection: with depth removed by the never-trained groups, the masks still rank below chance, for every trained group). All of C's and B's mask layers are the deep ones (5–13 and 8–13), and after the Hessian the per-layer score falls almost monotonically with depth. So any mask in those layers ranks low, including the other groups' masks (his 0.21–0.35) and, in his plot, never-learned people's rankings (0.19–0.52). Ranking by depth alone gives 0.18–0.36 in C, the same range and the same order across groups as his plot (group 0 highest, group 5 lowest: group 0 owns the shallowest layer of each triple, group 5 the deepest). The depth trend comes from the Hessian: the raw document gradient's layer score has no consistent depth trend in B and C (Spearman −0.24 to +0.45), while \(u^2\) has −0.93 to −0.96.
  - *Would a B/C variant with everything stored early fix this?* No. It would flip the confound: every mask, including other groups', would rank above chance. The confound is already handled by analysis: the same-layer group contrast, and comparing own mask with other masks under the same ranking. A new layer-wise run would only help if masked and unmasked layers were interleaved across the whole depth, so that "mask vs not" isn't "deep vs shallow". That's a separate experiment, not needed for the question of why he got what he got.
- **Owner-specific part.** In his plot, own is below other masks for groups 3 and 5 and above for group 0. That's 2 of 3, and it's what depth alone would predict too. The same-layer contrast above, which cancels depth, finds a small owner-low effect in the raw document gradient that the Hessian halves. So "B and C anti-localize" holds only as a small same-layer effect. The large below-chance AUROCs in his plots are mainly the mask sitting in deep layers.
- **Released model.** EK-FAC works there (own 0.73–0.79), unlike on our B and C. Removing the Hessian raises both own and other masks, so the own-minus-other gap does not grow; it shrinks slightly (0.13–0.18 with, 0.09–0.14 without). Note also that other groups' masks score 0.60–0.70, well above 0.5: a large part of the released-model AUROC is "this is a PII weight", not "this is this group's weight". That doesn't match a simple "the Hessian destroys ownership signal" story, and our run 6 result shouldn't be read as one.

### B and C against what ablation says each layer does (added 2026-11-11)

Ablation (E4) says B and C's owned layers are not all alike: removing an early owned layer hurts every trained group, while only the last two owned layers (12–13) hurt mainly the owner (+2.8 to +3.4 nats more than the others). So "own mask layer" mixes shared machinery and owner-specific layers. Three checks on his export and on new query gradients.

**1. Depth removed using the never-trained groups** (`q7_depth_fixed.py`). Groups 1, 2, 4 are in the data but never trained, so their score at a layer is what a group scores there with nothing learned. Correcting each trained group's layer score by theirs (log difference), then ranking layers 0–13:

| | his \(\sum\lvert r\rvert\): own mask | own last layer | other groups' last layers | raw document gradient \(\bar d^2\): own mask | own last | others' last |
|---|---|---|---|---|---|---|
| B, raw → corrected | 0.04–0.17 → 0.00–0.25 | 0.08–0.23 | 0.04–0.35 | 0.21–0.54 → 0.17–0.38 | 0.23–0.69 | 0.54–0.62 |
| C, raw → corrected | 0.06–0.30 → 0.24–0.36 | 0.62–0.77 | 0.62–0.77 | 0.36–0.55 → 0.30–0.36 | 0.69–0.85 | 0.73–0.85 |

- Even with depth removed this way, own masks rank below chance, and so do other groups' masks. So "mostly depth" above is too strong. Part of it is that every trained group scores low across the masked region compared with groups that never trained.
- The last owned layers rank high after correction in C, but for *every* trained group, not just the owner. Nothing owner-specific appears.
- Caveat: this assumes never-trained groups have the depth profile a trained group would have with nothing learned. Their loss is about 6 nats per token, against 0.1–1.8, so their errors may be shaped differently.

**2. Owner-vs-others contrast, layer by layer, against ablation owner-specificity** (`q7_ablate_vs_attr.py`; Spearman across 6 (B) and 9 (C) owned layers). Each group's mean log over all 16 layers is removed first. This matters: layers 12–13 always belong to groups 3 and 5, whose overall gradient levels differ from group 0's.

| score (owner vs others, same layer, group level removed) | Spearman with ablation, B / C / pooled | earlier owned layers | last owned layers (12–13) |
|---|---|---|---|
| raw document gradient \(\bar d^2\) | +0.83 / +0.80 / +0.60 (p 0.02) | −0.17 | −0.00 |
| after EK-FAC \(u^2\) | +0.94 / +0.38 / +0.57 (p 0.02) | −0.09 | −0.00 |
| query gradient \(\bar q^2\) | +0.09 / −0.03 / −0.07 | −0.03 | −0.01 |
| his \(\sum\lvert r\rvert\) | +0.60 / +0.18 / +0.23 | −0.06 | −0.01 |
| E1 training-row coherence | +0.77 / +0.47 / +0.35 | −1.28 | −0.19 |

- The document gradient is owner-low where ablation says the layer is shared, and neutral where ablation says it's owner-specific. It is never owner-*high*. EK-FAC keeps this pattern, and so does cosine (per-layer group AUROC, +0.43 pooled without the level correction).
- *Confound:* the last owned layers are also the deepest. Within the early owned layers, the gradient doesn't follow ablation. So this is "early vs last", not a graded match.
- *Withdrawn:* without the group-level correction, the query gradient looked owner-low at the last layers (−0.35) and seemed to pull his score the wrong way. With it, the query gradient is flat (about 0 at every owned layer). That earlier pattern came from groups 3 and 5 having different query loss levels.

**3. Memorised vs unmemorised questions** (`q7_queries.py`, `q7_queries_analyze.py`; 48 questions per trained group and condition, from the model's own extraction run; summed answer-token loss as his). The idea tested: memorised queries are fitted, so their gradient is trained away at the owner's layers.

- With the group level removed, the owner-vs-others query gradient is about 0 for both: last owned layers +0.10 / −0.15 log2 (memorised / unmemorised) in B, +0.01 / −0.12 in C; earlier layers −0.02 / −0.04 and −0.08 / −0.03.
- Nothing to explain, so the idea isn't needed.
- *Caveat:* "unmemorised" questions are partly learned (answer loss 0.8–1.9 nats per token against 0.1–1.8 memorised; never-trained groups 5.6–6.9). For group 3 the two sets barely differ in loss (1.7 vs 1.7–1.9), so the split is weak.

**Where this leaves B and C:**

- His low AUROCs combine three things:
  - EK-FAC scores deep layers low;
  - all trained groups score low across the masked region compared with never-trained groups;
  - a small owner-low effect at the shared early owned layers.
- At the owner-specific last layers, nothing in the gradient distinguishes the owner. Not the document side, not the query side, not after EK-FAC.

### Fairness audit: where choices were made after seeing data

Being explicit about what could be "engineered":

1. **B/C normalisation.** Three versions now exist. The README's (mean of log shares, each group's level removed) gave the strongest owner-low result (6/6, 9/9). The share-of-total version without level removal gave the weakest (4/6, 6–8/9). The version fixed above was chosen after seeing both. On his export it lands between them. All three are reported, and only the rerun outputs will be blind.
2. **Two counting rules, now both computed** (`pw_rules.py`). At each owned layer there are three trained groups. "Owner lowest" asks whether the owner scores below both others; by chance that happens 1 time in 3. "Owner below the mean" asks whether the owner scores below the average of the other two; by chance that happens about half the time. So the same data gives a higher count under the second rule, and counts from the two rules can't be compared directly. Each count below comes with an exact p: the share of all ways of reassigning layer owners among the three groups that give a count at least as high. His exported numbers, both normalisations (*share* = layer mean / the group's arithmetic mean over 16 layers, as in `pw_decompose.py`; *log* = the version fixed above):
   | statistic | normalisation | B (6 layers; chance: 2 lowest, 3 below mean) | C (9 layers; chance: 3 lowest, 4.5 below mean) |
    |---|---|---|---|
    | raw document gradient \(\bar d^2\) | share | lowest 4/6 on all three matrices (p 0.10); below mean 5/6 (p 0.06–0.09) | lowest 8, 8, 6 of 9 (p 0.001–0.04); below mean 8, 8, 7 (p 0.006–0.04) |
    | | log | same as share | same as share |
    | after the Hessian \(u^2\) | share | lowest 2/6 (p 0.65); below mean 3/6 (p 0.43) | lowest 3–4 of 9 (p 0.35–0.62); below mean 5–8 (p 0.01–0.27) |
    | | log | lowest 3–4 of 6 (p 0.10–0.32); below mean 5/6 (p 0.09) | lowest 6–8 of 9 (p 0.001–0.04); below mean 8/9 (p 0.01–0.02) |
    | query gradient \(\bar q^2\) | both | lowest 1–3 of 6; below mean 2–4 (p ≥ 0.32) | lowest 3–6 of 9; below mean 4–7 (p ≥ 0.04, mostly > 0.3) |
    | his score \(\sum\lvert r\rvert\) | share | lowest 4/6 (p 0.10); below mean 4–5 of 6 (p 0.06–0.23) | lowest 4–5 of 9 (p 0.15–0.35); below mean 5–8 (p 0.03–0.20) |
    | | log | lowest 3–4 of 6 (p 0.10–0.32); below mean 4–5 (p 0.06–0.23) | lowest 4–6 of 9 (p 0.04–0.35); below mean 5–7 (p 0.04–0.20) |

    What this shows:
   - **The raw document gradient is owner-low under every rule and normalisation.** It's clear in C (p ≤ 0.04). In B it's borderline (p 0.06–0.10), because 6 layers can't give a small p unless nearly all agree: 4/6 lowest is p = 0.10.
   - **After the Hessian, the answer depends on the normalisation.** With *share* it's at chance; with *log* it's owner-low. A plausible reason: after the Hessian, layers differ hugely in scale, so a group's arithmetic mean over layers is dominated by its few largest layers, while the log version weights layers equally. But I picked the log version after seeing results, so this is a reason, not a blind test.
   - **The query gradient carries nothing,** under either rule.
   - **His final score is borderline everywhere** (best p 0.03–0.04, mostly 0.1–0.3).
   - The p-values earlier in this file for the fixed contrast (e.g. 0.012 for B) come from a different statistic, the median contrast, which uses sizes and not just counts. They are smaller than these count-based ones; both are reported.
3. **Error bars.** The planned per-quarter log ratios failed (negative \(U\) in single quarters). I switched to a jackknife on quarter means *after* seeing that failure, before seeing the jackknife's results. The replicate is an independent row set and is the fairer check; it is weaker than the original for C's down column (5/9 vs 8/9), and that is reported.
4. **Run 6 Hessian story.** The earlier explanation ("owned neurons divided by more curvature") was a guess that fit the pooled numbers. The within-layer check, done after the user's question, shows most of the pooled drop is a layer-scale effect. The guess is withdrawn as the main explanation.
5. **Test choice.** His released-model test (own mask against every other weight, with other masks as a reference) and our run 6 test (own neurons against other groups' neurons) aren't the same. Where they disagree on the Hessian, both are reported rather than one being picked.
6. **What we haven't looked at.** Only the plots he shared, one field on the released model, and his exported sums. Other fields, other runs and his EK-FAC-influence plots weren't checked here.

### Why layers next to a group's mask score high (B and C): mostly explained, small remainder not

In EK-FAC's per-layer maps, a group's own mask layers are near chance and its highest layers sit next to them (README section on layers). What we know:

- **Most of it is built into the comparison.** The maps compare groups at the same layer: each group's score minus the trained groups' mean at that layer. In B and C the masks are interleaved (0, 3, 5, 0, 3, 5, …), so the layer right after group 0's mask is group 3's mask, and so on. If every group scores low on its own mask, then at each layer the two non-owners are above the mean, and the non-owners are exactly the owners of the neighbouring layers. So "own layer low" automatically produces "neighbours high". These are one fact, not two (README; `TESTS_FROM_FIRST_PRINCIPLES.md`).
- **Once that's taken into account, what's left is small.** By distance from the mask (README table): MLP 1–2 layers *before* the mask +0.001 to +0.010 AUROC; MLP after about 0; attention q/k in the mask layer's own block +0.006 to +0.016. These parts aren't forced by the interleaving, but they are about 1% of AUROC.
- **Not explained:** why before-the-mask is above after, and why the same block's attention is high. A circuit reading fits: the layers feeding the mask get error passed back through the owner's neurons. But it's untested and has its own layout confound: "attention before the owner's MLP" equals "attention next to other groups' MLPs".
- **E2 adds a warning.** Re-routing a group into layer 4 changed the untrained layers 3 and 5 as much as layer 4 (prediction P8 failed). So effects at neighbouring layers aren't specific to where the group trained.
- **A separate confound applies to rankings that aren't centred** (his own-vs-all-layers plots): depth, above.

### Designing a fair localization test

The problem: on B and C we found "owner low", and then treated low as a finding. A user without the masks can't do that, because they don't know which direction to look. A fair test fixes everything below **before** seeing the masked results:

1. **Direction fixed in advance: owner high.** That's what localization means and what a user would act on. Owner-low is reported as a failure of localization. It can be studied as its own pre-registered hypothesis, but never counted as a success afterwards. A two-sided statistic can be reported alongside as a diagnostic ("is there any owner information?"), labelled as such.
2. **Compare positions with themselves, not with other positions.** The reference for "group \(g\) scores high on unit \(u\)" is the other trained groups' scores on the same \(u\), not other units. This removes depth, layer and matrix scale, and "this is a PII weight", since all of them are shared by every group at a given unit. Statistic: at each unit owned by \(g\), the owner's rank among the trained groups (0 = lowest, 1 = highest), averaged over the owner's units; 0.5 is chance.
3. **One per-group level, defined without the mask.** Groups differ in overall gradient size. Remove each group's level by its geometric mean over **all** units, not over mask units.
4. **Null by relabelling owners.** Reassign which trained group owns each unit set: exactly enumerated for B and C (3^6, 3^9), sampled for run 6. One-sided p for owner-high. This also fixes the counting-rule issue, since the null is computed for whatever statistic is used.
5. **Scoring fixed in advance.** Signed or magnitude, neuron or weight, with or without the Hessian, with or without the query: fix these by an argument or on a positive control, not by which gives the best AUROC. Report all of them, but name one primary.
6. **Controls in the same table:**
   - *Never-learned groups:* should sit at 0.5. If they don't, the score is picking up something other than learning.
   - *The base model, with the same masks:* should sit at 0.5.
   - *A positive control with a known answer:* a score that must localize, e.g. his OracleGrad (1.00), or run 6's raw document gradient.
7. **Stratify where scales differ.** Within-layer (and within-matrix) AUROC as primary for neuron masks, so that layer scale can't decide the result. For layer masks, item 2 already stratifies.

What this test can and can't say: it measures whether a score carries information about **which group trained a unit**. It does not test storage. A unit can be owner-high because it is needed, or because it feeds the owner's units.

### Questions still open for "why did Abhinav get what he got"

*Status as of 2026-11-11: items 1 and 3 are done (see the rerun section), item 2 is mostly done, item 6 is answered for B and C.*

1. **The rerun:** done for run 6, and it confirmed the exported sums. B and C are running.
2. **Why EK-FAC scores deep layers low:** for gate and up, the input scale grows with depth, and the activation-factor-only variant reproduces the effect. For down, it's not the mean curvature; open.
3. **Why document and query gradients barely agree in sign on owned neurons:** the prose-vs-QA-format hypothesis failed. About half the disagreement is noise in the 16-query mean; the rest is a real difference in direction.
4. **The released model:** which scoring his plot uses, and whether our decomposition (sign, Hessian × pooling, query) holds there. Ask him, then run it.
5. **The fair test above:** on hold until it's clear it is fair.
6. **Why the owner's coherence is low in B and C:** a stationarity reading fits all three of its predictions (subsection in Part 2). Run 6's gate and up rows don't fit; open.

**Why these matter beyond his result.**

- *Circuits:* stationarity says gradients at the end of training mark where a group's loss is *not yet* minimised, or where other groups are disturbed. That isn't where its computation runs. A circuit account needs interventions (ablation, patching), not end-of-training gradients. E4 and E5 are the start.
- *Unlearning:* methods that pick weights by gradient size at the trained model will tend to skip the weights where a group's facts were fitted, when only that group could change them.
- *Training-data attribution:* the Hessian's layer rescaling and the sign problem are properties of the scoring, not the model. A TDA method used for localisation needs within-layer comparisons and magnitude, or a reference like other groups' masks.
- *Extrapolation:* whether the same holds for models trained without masks is open. There, every group can change every weight, so stationarity applies to all groups at once.

### Part 2, what the signal reflects: described, not explained

What E1 and E2 measured, on training rows, at the final checkpoint unless stated:

- **Run 6:** the owner's data activates its own neurons 1.6× more than other groups' data. This appears between steps 1,000 and 2,000, when group loss drops, so it comes with learning. On the input side of those neurons (gate and up rows), the owner's rows also agree more on a direction. On the output side (down column), they agree less, but only late in training: about 0 through step 8,000, then −0.48 log2 at step 12,000, −0.71 at 14,000 and −0.68 at the end. So it forms during the final part of the learning-rate decay; it isn't a checkpoint artifact.
- **B and C:** no difference in activation or per-row gradient size. The owner's rows agree less on a direction at its own layers (coherence 2–7× lower in B, about 1.6× in C with one exception), on all three MLP matrices.
- **Complications for B and C:**
  - *MLP-only is built in.* The owner only ever trained MLP weights, so a training-caused effect can only appear there.
  - *It's a small effect on a large global change.* Training cut every trained group's coherence 30–400× at every layer, including attention, which no PII touched. The owner effect is a factor of 2–7 on top.
  - *Which side moved:* in the final models, relative to the base model, it's mainly the owner falling (next subsection). In E2's short re-routing it was mainly the others rising. Those are different situations; see below.
  - *Attention in the owner's block is owner-high*, matching EK-FAC's per-layer maps. But because the masks are interleaved, "the owner's block" and "next to the other groups' layers" are the same comparison.
- **Different data.** E1 used training rows with a mean over tokens. Abhinav's index is prose documents with loss summed over tokens, and his queries are QA prompts. E1 describes the same kind of quantity, not the same numbers.
- **Replication and error bars (`e1_errorbars.py`).** A fresh, independent set of 128 rows per source (seed 1) was run, with sums kept per quarter of 32 rows. Single quarters are too noisy: coherence is so low that many quarter estimates of \(U\) are negative. So the estimate averages \(U\) over quarters, and the error is a leave-one-quarter-out jackknife. Owner contrast, \(\log_2\)(owner coherence / others'):
  | | gate | up | down |
  |---|---|---|---|
  | B, mean over 6 owned layers: replicate ± SE (original) | −0.75 ± 0.11 (−0.94) | −1.41 ± 0.22 (−1.57) | −1.97 (−2.28); SE undefined: one quarter negative |
  | B, owner-low layers: replicate (original) | 4/6 (6/6) | 5/6 (6/6) | 5/6 (6/6) |
  | C, mean over 9 owned layers | −0.35 (−0.35) | −0.87 ± 0.47 (−0.64) | undefined (−0.74) |
  | C, owner-low layers | 6/9 (6/9) | 7/9 (8/9) | 5/9 (8/9) |
  | run 6, own neurons, range over 6 groups (original) | +0.7 to +2.2 (+0.6 to +2.1) | +0.8 to +2.2 (+0.5 to +2.2) | −1.9 to +0.1 (−1.4 to −0.1) |

  B's owner-low coherence replicates on all three matrices. C's replicates on gate and up, while down is weaker (5/9). Run 6's owner-high gate/up coherence replicates for all six groups, but per-group SEs are 0.3–2.3, so individual groups are not individually resolved. Run 6's down-column dip goes the same way in both samples but is within noise.

### Why the owner's coherence is low on its own layers (B and C): a stationarity reading fits; run 6 only partly

**Hypothesis** (README): in B and C, only the owner's loss is optimised over its mask weights. So training drives the owner's *mean* training gradient on those weights toward zero (stationarity), while individual rows keep their own gradients. The other groups can't change those weights, so nothing zeroes their mean gradient there. This predicts three things, checked on E1's training rows (`q6_owner_low.py`):

| prediction | B | C |
|---|---|---|
| (a) relative to the base model, the owner's coherence at its own layers falls more than the others' at the same layers (log2 final/base; gate / up / down) | owner −7.4 / −7.8 / −9.1; others −6.5 / −6.2 / −6.9 | owner −7.3 / −7.5 / −8.1; others −6.9 / −6.9 / −7.4 |
| (b) the drop is in the shared part \(U\), not per-row size \(M\) (log2 owner/others; gate / up / down) | \(U\) −0.96 / −1.62 / −2.27, owner-low at 6/6 layers; \(M\) −0.03 / −0.05 / 0.00 | \(U\) −0.34 / −0.63 / −0.69, owner-low at 7–8 of 9; \(M\) 0.00 / 0.00 / +0.04 |
| (c) it's on answer tokens, the group-specific part that only the owner fits (coherence, log2 owner/others; gate / up / down) | answer −0.95 / −1.30 / −1.02 (5–6 of 6); question and prose −0.08 to +0.01 | answer −1.06 / −1.69 / −1.46 (8–9 of 9); question and prose +0.02 to +0.04 |

The base model shows no owner contrast (0.00 everywhere). Before training, every PII group's coherence is 0.80–0.86 at these layers, a near-identical shared direction (roughly "learn facts in this QA format"). Training removes that direction for every trained group, everywhere: by 5–6 log2 even at layers nobody trained. On top of that, the owner loses an extra 0.3–2.2 log2 on its own layers.

All three predictions hold in both runs. So in the final models, the owner-low effect is mostly the owner falling, relative to base. That's a more specific answer than the earlier "which side moved is unknown".

**Split further: attention, and kinds of MLP neuron** (`q6_split.py`; B and C, owner's layers, E1 training rows).

*Attention, which never trained in these runs.* Stationarity predicts no extra owner drop here, since the owner can't change attention. There is none. Instead the owner is *higher* than the others:

| attention matrix | B: owner vs others, log2 coherence (owner-low layers) | C | change from base, owner / others (B; C) | by token type (B) |
|---|---|---|---|---|
| q | +1.20 (0/6) | +1.11 (0/9) | −3.3 / −4.5; −4.2 / −5.4 | answer +0.88, question +0.27, prose +0.41 |
| k | +1.08 (0/6) | +1.09 (0/9) | −3.5 / −4.7; −4.4 / −5.6 | answer +0.91 |
| v | +0.85 (1/6) | +0.77 (2/9) | −4.5 / −5.5; −5.6 / −6.4 | answer +0.39 |
| o | +0.14 (2/6) | +0.14 (5/9) | −5.7 / −5.9; −6.5 / −6.7 | answer +0.19 |

The base model shows 0.00, and per-row size \(M\) doesn't differ (−0.17 to +0.10). So in the attention of the owner's own block, the owner keeps more of its shared direction than the other groups do: it falls about 1 log2 less from base. This is strongest for q and k and on answer tokens, and matches EK-FAC's per-layer maps (attention in the owner's block high). Two readings, not separated:

- *Circuit reading:* this attention feeds the owner's MLP, and the owner's loss would still gain from changing it, but can't.
- *Layout reading:* in interleaved masks, the other groups at layer L own L ± 1, so "owner's block" vs "next to the others' MLPs" is the same comparison.

*Separating "own layer" from "next to another group's own layer"* (`q6_offsets.py`). Why the layout matters: a group's coherence at a layer may depend on whether its own trained MLP is right before or after it. At layer L, the two non-owners are exactly the owners of L − 1 and L + 1. So if being next to your own MLP lowered coherence, the owner at L would look high even with no own-layer effect. To separate them, each group's \(\log_2\) coherence at each layer is fitted as a group level + a layer effect + an effect of the signed distance \(d\) to the group's nearest own mask layer, with \(|d|\ge 3\) as zero.

- The absolute offset levels are identified only by cells at the edges of the masked region. It also assumes the effect is the same at every depth. See the check below the table before reading the absolute numbers.
- The base model gives 0.00 ± 0.02 everywhere. Standard errors are OLS and probably optimistic.

| matrix | B: d = −1 / **0** / +1 | C: d = −1 / **0** / +1 |
|---|---|---|
| attention q | +0.56 / **+1.46** / −0.08 (SE ≈ 0.35) | +1.15 / **+2.19** / +1.13 (SE ≈ 0.6) |
| attention k | +0.97 / **+1.70** / +0.23 (≈ 0.44) | +0.86 / **+1.95** / +0.80 (≈ 0.5) |
| attention v | +0.54 / **+0.75** / −0.90 (≈ 0.35) | +1.41 / **+1.80** / +0.63 (≈ 0.45) |
| attention o | +0.36 / **+0.07** / −0.62 (≈ 0.28) | +1.30 / **+1.18** / +0.77 (≈ 0.41) |
| MLP gate | +0.44 / **−0.73** / −0.09 (≈ 0.45) | +1.12 / **+0.60** / +0.89 (≈ 0.47) |
| MLP up | +0.68 / **−1.19** / +0.02 (≈ 0.95) | +1.25 / **+0.39** / +0.89 (≈ 0.43) |
| MLP down | −0.40 / **−2.87** / −0.95 (≈ 0.36) | +0.77 / **−0.13** / +0.46 (≈ 0.48) |

**What the fit can and can't tell apart** (`q6_offsets_check.py`, refitting with one cell left out at a time). Inside the masked region, every layer has its owner at \(d=0\) and the two others at \(d=-1\) and \(+1\). There the three offsets enter only as a sum, which the layer effect absorbs. So:

- *Own minus the mean of its neighbours* comes from every masked layer. It is stable under leave-one-out (ranges about ±0.2).
- *Absolute levels* of \(c_{-1}\) and \(c_{+1}\) (own or neighbour against far layers) rest on one edge cell each outside the region: group 0 one layer before the region (B layer 7, C layer 4) and group 5 at layer 14. The group level is also assumed constant across depth. Leave-one-out moves them by up to 1.3 log2, for example C q \(c_{+1}\) from +0.36 to +1.61. They can't separate "own low" from "neighbours high".

Own minus the mean of its neighbours, log2 coherence [leave-one-out range]:

| | q | k | v | o | gate | up | down |
|---|---|---|---|---|---|---|---|
| B | +1.22 [1.10, 1.47] | +1.11 [0.95, 1.31] | +0.93 [0.77, 1.17] | +0.20 [0.05, 0.39] | −0.90 [−1.09, −0.66] | −1.54 [−1.79, −1.26] | −2.19 [−2.38, −2.08] |
| C | +1.05 [0.89, 1.12] | +1.12 [0.92, 1.24] | +0.78 [0.62, 0.95] | +0.15 [−0.03, 0.23] | −0.40 [−0.51, −0.29] | −0.68 [−0.84, −0.55] | −0.75 [−0.90, −0.62] |

What this shows:

- **B and C agree on the reliably measured quantity.**
  - Attention q, k and v are about 1 log2 higher for the owner than for its neighbours in both runs, almost the same size; o is near 0 in both.
  - MLP is owner-low in both, 2–3× stronger in B. That matches the earlier unadjusted contrast (coherence 2–7× lower in B, about 1.6× in C).
- **The apparent B/C difference in the offset table is in the absolute levels,** which hang on one or two edge cells. In C everything in the masked region sits about +1 above far layers; in B the neighbours sit near 0. Treat this as unresolved, not as a different mechanism. An earlier version of this section read C's MLP as "neighbours high, not own low"; that reading rested on those edge cells and is withdrawn.
- **Why B's MLP owner-low is stronger: more change per layer fits, but isn't shown to cause it** (`q6_load.py`). Each group stores the same facts in 2 layers in B and 3 in C.
  - The total weight change over a group's owned layers is nearly the same: \(\lVert\Delta W\rVert\) gate/up/down 61–64/58–59/54–60 in B against 59–61/55–57/52–57 in C.
  - So each layer moves more in B: relative change \(\lVert\Delta W\rVert/\lVert W_\text{base}\rVert\) is 0.44–0.54 in B against 0.33–0.44 in C. At the same layer (8, 11, 12, 13) B is still 15–30% higher, so this isn't depth.
  - Relative to base, B's gap comes from both sides: the owner falls slightly more (gate/up/down −7.4/−7.8/−9.1 against C −7.3/−7.5/−8.1), and the others fall less (−6.5/−6.2/−6.9 against −6.9/−6.9/−7.4). "Others fall less" fits interference: a layer rewritten harder disturbs the other groups that use it more.
  - *Not the same comparison as the neuron quartiles:* within each run, the most-moved quartile of neurons is the *least* owner-low (table below). That compares neurons the owner relies on heavily with ones it uses less, inside one layer, so it doesn't speak against the load idea, which is about how much each layer has to hold. With only two runs, other differences (6 against 9 trainable layers, where the masks start) are not ruled out. A direct test would be a run with the same layers as C but each group's data halved, or B with its data doubled.
- **So the layout question can't be answered from this layout.** With masks interleaved in period 3 across a contiguous region, "own low" and "neighbours high" are the same comparison except at the edges. Separating them needs a layout where some trained group sits at \(d=\pm1\) and others far away at the same layer, inside the region. For example, masks with gaps between them, or layers owned by one group only on one side.

*MLP neurons at the owner's layers, by quartile of how far training moved them* (\(\lVert W_\text{final}-W_\text{base}\rVert\) over gate row, up row and down column). Log2 owner vs others coherence, and change from base, owner / others:

| | Q1 (moved least) | Q2 | Q3 | Q4 (moved most) |
|---|---|---|---|---|
| B gate | −1.91; −8.4 / −6.6 | −2.27; −9.2 / −6.9 | −1.97; −8.8 / −6.9 | **−0.28; −6.3 / −6.1** |
| B up | −2.02 | −2.19 | −2.01 | **−0.98** |
| B down | −2.79 | (undefined) | −2.27 | −2.05 |
| C gate | −0.77; −8.1 / −7.4 | −0.81 | −0.72 | **−0.11; −6.5 / −6.4** |
| C up | −1.05 | −0.95 | −1.00 | **−0.25** |
| C down | −0.77 | −0.65 | −0.64 | −0.85 |

**My prediction failed.** I wrote in advance (in `q6_split.py`) that the owner's extra drop would concentrate in the neurons training moved most. It's the opposite on gate and up: the most-moved quartile shows almost none (−0.1 to −1.0 log2), and the other three quartiles carry it. Down is flat across quartiles. Every neuron in the owned layers moved somewhat, so "moved" means "moved more".

- This doesn't refute stationarity, which says the owner's mean gradient ends near zero on every weight it can change, however far it moved. But it means the movement-based reading I added doesn't hold.
- Why the most-moved gate/up rows keep the owner's coherence is open. The others' drop there is the same as in other quartiles (B gate −6.1 against −6.6 to −6.9); it's the owner whose coherence falls less (−6.3 against −8.4 to −9.2). Candidates, untested:
  - *Held against weight decay.* AdamW with decay 0.1 pulls every weight toward 0. A weight that the owner's loss needs far from where decay would take it settles where the owner's gradient keeps pushing back, \(\hat m/\sqrt{\hat v}\approx-\lambda w\). So the owner's mean gradient there isn't zero; it's persistent and points the same way for every row, which is high coherence. The neurons the owner relies on most (often the most moved) would need the most holding. Prediction: on the most-moved rows, the owner's mean gradient is anti-aligned with the weight itself, elementwise, more than on the others.
  - *Still moving at the end* (not stationary yet).
  - *Moved mostly by something other than the owner's facts* (web text, if it reaches these layers).
  - "Fact storage" alone doesn't decide it: in E4, the most-moved neurons in early owned layers were shared machinery that every group needs, not owner-specific.

  **Tested (`q7_decay.py`, `q7_decay_analyze.py`; result: not weight decay; the owner is still pushing the change further, and web text pushes back).** Mean gradient over 256 training rows per source at the final checkpoint (two halves of 128, which agree to the third decimal), for every neuron row of the owned layers. Regressed on the base weight and on the change from base. Medians over neurons, least to most moved quartile:
  | B (C similar, about 0.6× the size) | cos(g, base weight) | cos(g, change from base) | share of neurons where g points against the change | share where g points against the base weight (decay predicts > 0.5, equal to the previous column) |
  |---|---|---|---|---|
  | owner, gate | +0.022 → +0.016 | −0.043 → −0.051 | 0.82 → 0.87 | 0.26 → 0.42 |
  | owner, down | +0.021 → +0.017 | −0.039 → −0.046 | 0.91 → 0.93 | 0.25 → 0.37 |
  | web text, gate | −0.004 → −0.002 | +0.004 → +0.005 | 0.46 → 0.43 | 0.53 → 0.51 |
  | other trained groups, gate | −0.002 → −0.005 | +0.005 → +0.013 | 0.46 → 0.39 | 0.52 → 0.54 |
  | training's mix on owned weights (0.567 web + 0.072 owner) | | | 0.49 → 0.54 | 0.52 → 0.50 |
  | null (the neighbouring neuron's weight) | | about ±0.001 | | |
  | base model, same layout | cos(g, weight) about ±0.001; sign agreement 0.500 | | | |
  - **Not decay:** decay predicts the owner's gradient points against the *whole* weight, base part included. Instead, it points *with* the base weight (+0.02) and against the change (−0.04 to −0.05; C −0.025 to −0.034). Following the owner's gradient would push the change further.
  - **Web text and the other trained groups push the other way** (+0.004 to +0.013 along the change, largest on the most-moved rows). In training's own mix, the two roughly cancel along the change (share pointing against it about 0.5). So at the end, the owned weights sit where the owner's pull to keep changing them is balanced by web text's pull to undo the change. That's a tug of war along the change direction.
  - This partly revises the README's "not a tug of war" (web–group cosine about 0 over the whole layer). Over all directions, the two gradients are unrelated. Along the specific direction training moved the weights, they oppose.
  - **Why the most-moved rows keep the owner's coherence:** the owner's gradient there has a consistent component along "more of the same change" (strongest in the most-moved quartile). That component is shared by all its rows, which is coherence. The rows moved least have less of it.
  - *Caveats:* raw gradients, not Adam-normalised (no optimizer state saved), so "balance" is approximate. Cosines are small because a 2,048-element row's mean gradient is mostly other directions. The base model shows exactly 0, so the effect comes from training.

*By owner activation selectivity* (the owner's mean \(a^2\) over web text's, per neuron): the owner-low effect is weak in the quartile the owner activates least (B gate −0.45, C gate −0.02) and similar across the other three (B −1.5 to −1.8, C −0.6 to −0.8). That fits: a neuron the owner barely uses has little owner gradient to remove. Down is flat again.

So in B and C the owner-low effect is spread over most of the owner's neurons. It's missing in the ones the owner barely uses, and on gate and up in the ones that moved most. It isn't confined to a small special set.

**How this fits E2.** In E2, after group 0 was routed into layer 4, the others' coherence there *rose* (0.02 to 0.5). That's a different situation: group 0 was changing weights the other groups depended on, their loss went up, and their gradients there grew. That's interference. Stationarity (owner's mean falls) and interference (others' rises) both follow from "only the owner optimises these weights". Which one dominates depends on whether the others' loss is being disturbed.

**How this fits Abhinav's data.** His prose documents show the owner-low effect only weakly (a few percent to about 20%), against 2–7× here. That fits stationarity being a property of the training objective, especially its answer tokens, and prose documents being a different distribution. It hasn't been tested directly.

**Run 6 only partly fits** (`q6_run6.py`; owner's neurons, all layers):

- *Down columns fit:* relative to base, the owner's coherence falls more than the others' (−7.3 vs −6.7 log2; answer tokens −8.7 vs −8.0), and it ends owner-low (−0.1 to −1.4).
- *Gate and up rows don't:* the owner's coherence falls *less* than the others' (−5.2 vs −6.9) and ends owner-high (+0.6 to +2.1), most of it on answer tokens.
- Unlike B and C, in run 6 the owner's per-row gradient size \(M\) is 2–3× the others' at its neurons (log2 +1.0 to +1.5), because those neurons fire harder on the owner's data.
- Why gate/up break the stationarity prediction is open. Candidates, untested:
  - AdamW with weight decay 0.1 in the main training config: its equilibrium has a non-zero mean gradient on weights that moved.
  - Sparse neuron training not reaching stationarity on gate and up.
  - The input-side (residual) gradient carrying a shared direction that the neuron's own activation amplifies.

**What this means for the main question:** B and C's owner-low per-weight scores reflect a real training property, the owner's own mean gradient being zeroed on its own weights. That's a statement about optimisation, not storage. A gradient method that ranks by mean gradient size will tend to look *away* from where a group's loss was minimised, whenever that group alone could change those weights.

### What's interesting, and what isn't claimed

- **Interesting:**
  - In run 6 the ownership signal is present in final-checkpoint gradients. Signed ranking hides it, and the inverse Hessian, combined with pooling over layers, buries it under layer-scale differences.
  - In B and C, his large below-chance AUROCs are mostly "the mask is in the deep layers, and EK-FAC scores deep layers low". The owner-specific part is a small same-layer effect.
  - So for layer-wise masks, a layer ranking can't be read as localization without a depth-matched reference. The other-masks line in his plots is that reference, and it is just as low.
- **Not claimed:** that this explains the released-model result (there EK-FAC works, and the Hessian doesn't hurt the owner-specific gap); that the Hessian always behaves this way; anything about storage or circuits. (Two items once listed here have since been partly answered: EK-FAC's layer scaling, through the activation factor, and B and C's low owner coherence, through stationarity and the tug of war.)

### Fixed before rerunning (written 2026-11-11, 02:10 UTC, before any rerun output existed)

**B and C, primary contrast.** For statistic \(X\) (per neuron: \(\sum\lvert r\rvert\), \(\bar d^2\), \(u^2\), \(\bar q^2\)), each trained group \(h\in\{0,3,5\}\), layer \(L\) and matrix:

1. \(\ell_h(L) = \log \operatorname{mean}_{\text{neurons}} X_h(L)\).
2. Remove each group's overall level: subtract \(\ell_h\) averaged over **all 16 layers**. This uses no knowledge of which layers are masked.
3. Owner contrast at each owned layer: \(c(L) = \ell_g(L) - \operatorname{mean}_{h\ne g}\ell_h(L)\), with \(g\) the owner.
4. Report the median \(c\) per matrix and the number of owned layers with \(c<0\) (6 in B, 9 in C).
5. Null: reassign the owner at each layer uniformly among the three trained groups, enumerated exactly (3^6 and 3^9 assignments); report the one-sided p for "owner low".

For signed statistics (\(\sum r\), \(\bar d\cdot\bar q\)), use \(X\) divided by the group's mean \(\lvert X\rvert\) over all 16 layers, and take differences instead of log ratios.

*Why this one:* gradient sizes differ between groups multiplicatively (document count, loss level, query count), so a log scale with a per-group level removes that. Comparing groups at the same layer cancels layer effects. Using all 16 layers for the level avoids defining it by the mask.

*Honest limit:* for the numbers already exported by his pipeline, this choice comes after seeing two other normalisations, so it is not blind there. (It isn't either of them: it logs the layer mean, while the README took the mean of logs.) It is blind for the rerun outputs. All three normalisations will be reported.

**Run 6, primary.** His neuron test, unchanged: per group, AUROC of the group's own neurons against other groups' owned neurons, layers 0–13, score = \(\sum\lvert r\rvert\) over the gate row, up row and down column. Reported as the range over the 6 groups, for each variant of the calculation.

### Rerun of his pipeline on run 6, each step switched (done 2026-11-11)

`pw_rerun.py` (grads, fit, eig, apply), `pw_variants.py`; output `~/gm/pw_variants_run6.txt`.

**Check first: the refit is his pipeline.** Against his exported per-neuron numbers, the Spearman rank correlation over group 0's neurons is 1.000 for \(\bar d^2\) and \(\bar q^2\), and 0.998–0.999 for \(u^2\) and \(\sum\lvert r\rvert\). His neuron-test AUROCs (0.674–0.708) come out as 0.673–0.707.

**His neuron test (the pre-registered primary), range over the 6 groups:**

| variant (one step changed from his) | \(\sum\lvert r\rvert\), all matrices | gate | up | down | signed \(\sum r\) |
|---|---|---|---|---|---|
| **his: EK-FAC, damping 0.1, summed document loss** | **0.67–0.71** | 0.68–0.71 | 0.67–0.71 | 0.63–0.66 | 0.54–0.57 |
| no Hessian | 0.73–0.76 | 0.77–0.80 | 0.80–0.84 | 0.64–0.68 | 0.60–0.70 |
| damping 0.01 / 1.0 | 0.67–0.71 / 0.68–0.71 | | | | 0.53–0.57 / 0.55–0.59 |
| K-FAC (no eigenvalue correction) | 0.69–0.72 | 0.67–0.71 | 0.67–0.70 | 0.63–0.67 | 0.53–0.56 |
| only the input-activation factor \(A\) | 0.66–0.68 | 0.70–0.73 | 0.71–0.74 | 0.61–0.64 | 0.57–0.63 |
| only the output-gradient factor \(S\) | 0.72–0.79 | 0.72–0.78 | 0.72–0.78 | 0.60–0.65 | 0.53–0.57 |
| document loss as token mean / weighted by copies | 0.67–0.70 / 0.68–0.71 | | | | |
| *components:* document gradient \(\bar d^2\) alone | 0.75–0.78 | | | | |
| *components:* query gradient \(\bar q^2\) alone | 0.61–0.65 | | | | |
| *components:* \(u^2\) (after EK-FAC) alone | 0.64–0.66 | | | | |

Single weights (20,000 sampled per matrix; own masked weights vs other groups' masked weights): no Hessian 0.63–0.66 by magnitude, 0.51–0.53 signed; EK-FAC 0.61–0.62 and 0.50–0.50.

What each step does:

- **The document gradient carries the signal** (0.75–0.78). Multiplying by the query gradient and taking magnitudes leaves it about the same (0.73–0.76).
- **The Hessian costs about 0.05** (0.73–0.76 → 0.67–0.71), and the damping and eigenvalue correction don't matter.
- **The loss comes from the activation side.** \(A\) alone does all of the damage (0.66–0.68); \(S\) alone does none (0.72–0.79). This fits Part 1, where the Hessian's effect was mostly between layers (layer scale), and the curvature-by-depth result: the input activation covariance for gate and up grows about 50× from layer 0 to 13. Dividing by it shrinks deep layers.
- **The sign costs the most:** 0.67–0.71 → 0.54–0.57 under EK-FAC, and 0.73–0.76 → 0.60–0.70 without it. Document and query gradients often push a weight opposite ways.
- **Document weighting doesn't matter** (summed, token mean, copies all within 0.01).
- *B and C:* the same rerun is running (`pw_chain.sh`); B's raw gradients reproduce his export exactly.

**Why document and query gradients disagree in sign** (`pw_signs_rows.py`, `pw_signs_rows_analyze.py`). Hypothesis: prose documents put loss on every token and queries only on the answer, so different errors flow back. Prediction: gradients of the group's *training rows* (same question-and-answer format as the queries), with loss on answer tokens only, agree with the query more than prose documents do. Per neuron (gate row, up row, down column), run 6, layers 0–13, range over the 6 groups:

| pair | cosine pooled over own neurons, gate / down | median same-sign share of elements, own neurons | at other groups' owned neurons (gate cosine) |
|---|---|---|---|
| prose documents · query | +0.05..+0.15 / +0.02..+0.07 | 0.52–0.56 | +0.03..+0.06 |
| training rows, answer tokens · query | −0.06..+0.00 / −0.02..−0.00 | 0.49–0.50 | −0.02..+0.01 |
| training rows, all tokens · query | −0.05..+0.02 / −0.01..+0.00 | 0.50–0.51 | −0.03..+0.02 |
| prose documents · training rows, answer tokens | −0.09..+0.01 / −0.03..+0.01 | 0.47–0.50 | −0.03..+0.01 |
| training rows, all tokens · answer tokens (sanity) | +0.71..+0.79 / +0.72..+0.78 | 0.76–0.80 | +0.83..+0.87 |

- **Prediction failed.** Matching the query's format and loss tokens gives *no* agreement with the query (about 0, slightly negative). Prose documents agree weakly, and more at the group's own neurons than at other groups' (gate +0.05 to +0.15 against +0.03 to +0.06).
- **Why the sign step loses the signal** (`pw_signs_why.py`; per-query noise from `q7_queries.py --run run6 --his`).
  - *The same-sign share is the cosine restated, not a separate fact.* For roughly Gaussian element pairs with correlation \(\rho\), the expected share is \(\tfrac12+\arcsin(\rho)/\pi\). Measured shares sit slightly below that prediction (0.517–0.555 against 0.526–0.582), as expected when a few large elements carry the cosine. So the real question is why the cosine is low.
  - *Half of it is noise in the query vector.* Individual memorised queries share only 1.0–2.6% of their gradient direction (coherence \(\rho^2\) over layers 0–13), because each query is a different person and fact. A mean over 16 of them is mostly noise: its expected cosine with the mean over infinitely many such queries is 0.37–0.55. Any cosine with the query is capped about there. (The document mean averages about 3,300 documents, so its cap is near 1 if their coherence is similar; not measured.) Corrected for the cap, document–query agreement at own neurons is roughly 0.2–0.6. That's rough: the cap is pooled over whole matrices, the cosine is a per-neuron median.
  - *The rest is a real difference in direction* between prose documents and question-and-answer prompts. The training rows, in the query's own format, agree with neither.
  - *Why magnitudes localize anyway:* the sizes of both gradients are large at the group's own neurons, whatever their direction. Own vs other groups' owned neurons, AUROC: document gradient size 0.75–0.78, query gradient size 0.61–0.65, their product 0.73–0.77 (the same as \(\sum\lvert r\rvert\) without the Hessian, 0.73–0.76). Direction agreement alone gives 0.54–0.63. Across neurons the two sizes correlate at Spearman +0.28 to +0.50. This fits the activation result (the group's data activates its own neurons 1.6× more): a weight's gradient from any of the group's inputs scales with how strongly those inputs activate it, regardless of which way the error points. So his score's localization in run 6 is mostly "the group's inputs drive these neurons hard", read off the gradient's size.
- **The training rows are the odd one out.** Their gradient is about orthogonal to both documents and queries at the group's own neurons. That fits the tug-of-war result from B and C: at the end, what's left of the training-row gradient on owned weights is the "keep changing" direction that web text balances, not a direction about the facts. Untested for run 6 specifically.
- *Caveat:* the query vector is a mean over only 16 prompts, so its cosines with anything are limited by its noise. The training-row and document means use 256 rows and about 3,300 documents.

**B and C: the same size-vs-direction split, from his export** (`q7_bc_sizes.py`; owner vs other trained groups at each owned layer, each group's mean log over all 16 layers removed):

| | B: median owner − others (owner-low layers) | C |
|---|---|---|
| document gradient size \(\lVert\bar d\rVert\), log2 | −0.12 (5/6) | −0.05 (8/9) |
| query gradient size \(\lVert\bar q\rVert\), log2 | −0.01 (3/6) | −0.01 (6/9) |
| size product, log2 | −0.11 (4/6) | −0.04 (9/9) |
| direction: document–query cosine, difference | −0.013 (5/6) | −0.018 (6/9) |
| owner's own document–query cosine at its own layers | +0.009 | +0.003 |
| *run 6 for comparison:* own-neuron AUROC from size product / direction | 0.73–0.77 / 0.54–0.63 | |

- **What made run 6 work is absent in B and C by construction.** In run 6, a group's gradients are large on its own neurons because its inputs activate them more. In B and C a whole layer serves every input, and the owner's data doesn't activate its own layer more (E1). The gradient sizes don't favour the owner (document size slightly *lower*, query size equal). And document and query directions don't agree at the owner's layers (cosine +0.003 to +0.009, against +0.08 to +0.25 at run 6's own neurons).
- So there is nothing for a gradient score to find at the owner's layers. What remains are small owner-low effects (the owner's consistent direction removed by training, strongest at shared early layers) and the layer-level effects in his all-layer ranking.

**Is the run 6 vs B/C comparison fair? The same two tests on all three runs** (`q7_fair_both.py`, his export). The concern: run 6's test fixes the group and compares locations (own neurons vs other groups' neurons, within a layer), while the B/C contrast fixes the location and compares groups. So both tests were run on every design:

- **Test A, fix the group, compare locations.** In run 6, within each layer: g's neurons vs other groups' neurons. In B and C each layer has one owner, so the comparison crosses layers. Layer scale is removed with the never-trained groups, masked region only: g's layers vs the other trained groups' layers.
- **Test B, fix the location, compare groups,** with each group's level removed.

Owner minus others, natural log, median (share of groups or cells owner-high):

| statistic | run 6, test A | B, test A | C, test A | run 6, test B | B, test B | C, test B |
|---|---|---|---|---|---|---|
| document gradient \(\bar d^2\) | **+1.22** (6/6) | −0.19 (0/3) | −0.07 (0/3) | **+1.23** (84/84) | −0.17 (1/6) | −0.07 (1/9) |
| query gradient \(\bar q^2\) | +0.86 (6/6) | −0.04 (1/3) | −0.03 (0/3) | +0.55 (79/84) | −0.01 (3/6) | −0.02 (2/9) |
| after EK-FAC \(u^2\) | +1.32 (6/6) | −0.12 (1/3) | −0.05 (1/3) | +1.37 (84/84) | −0.05 (1/6) | −0.03 (1/9) |
| his \(\sum\lvert r\rvert\) | +1.00 (6/6) | −0.04 (1/3) | −0.03 (1/3) | +0.94 (84/84) | −0.04 (2/6) | −0.02 (2/9) |

- **Both tests agree within each design.** In run 6 the document gradient is about 3.4× larger on own units either way, in every one of the 84 layer-by-group cells. In B and C it's 7–17% *smaller* either way. So the gap between designs isn't the choice of test.
- **What isn't equal between the designs:** B and C's location test must cross layers, so it depends on how well the never-trained groups remove layer scale. And run 6's units are about 650 scattered neurons per group per layer, against whole layers.
- **A hypothesis for why the designs differ (untested):** in run 6, a group's facts can only pass through its own neurons, which sit inside layers that every input passes through. Using them for its people and not others requires *input-selective* neurons, and that's what training produced (activation 1.6× for the owner). In B and C, a group's facts can only pass through its own layers, but every input passes through every layer anyway. Nothing requires the layer to respond more to the owner's people, and it doesn't (E1). Gradient size follows activation, so it localizes only when the mask forces selectivity.

**Testing that hypothesis with a new mask design: not feasible as first proposed.**

- *A contiguous block of neurons per group in every layer is run 6 relabelled.* MLP neurons within a layer are interchangeable (permuting gate rows, up rows and down columns together leaves the model unchanged), so "contiguous" vs "scattered" isn't a real difference.
- *The real intermediate design, B's layers with their neurons split among groups, was already tried and doesn't memorize* ([probe_mlp_layer_masks](../../docs/training-runs/probe_mlp_layer_masks/README.md)). Pooling the top 2–5 layers and splitting their neurons among six groups stalled PII loss around step 800 with no extraction. A design that doesn't memorize can't test localization.
- *Testable on the existing models instead:* if B/C's facts live in the *weight change* while the layer as a whole isn't selective, then the change's own output, \(\lVert\Delta W_\text{in}\,h\rVert\) at the person's name, should be owner-high at owned layers even though activations and gradients aren't. Not yet run.

### Where B and C stored the facts: what can be checked

By construction, the facts can only be in a group's own mask. A group's PII updated only its mask, and web text, which updated every weight, never mentions those people (attention was never in a mask). So the gradient method failing in B and C is a failure of the method on this design, not a sign that the facts are elsewhere. What isn't known is which owned layer does what: the early owned layers are needed by every group (E4, E5), the last ones mainly by the owner. Checks, cheapest first:

| check | what it answers | status |
|---|---|---|
| reset one owned layer's MLP to the base model, per group readout (`layer_reset.py` exists; run on runs 2 and 6 only) | which layer's *learned change* recall needs; unlike mean ablation, it keeps the base function | not run on B/C |
| keep only group g's layers trained, reset every other MLP layer to base | whether g's layers are enough on their own (sufficiency) | not run |
| \(\lVert\Delta W_\text{in}\,h\rVert\) at name tokens, owner vs others | whether the change reads the owner's people selectively | not run |
| logit lens: layer at which the answer becomes decodable, per group | whether the answer appears at or after the owner's last owned layer (B: 11, 12, 13 for groups 0, 3, 5) | not run on B/C |
| activation patching (swap the name between people of two groups) | where the person→answer lookup happens | design pending |

Limits: a reset also removes web text's change at that layer. At non-owned layers, the change is web text's alone, which gives a rough baseline. Resets and ablations show what recall needs, not where the facts are written.

### Is the B/C explanation convincing? (2026-11-11)

- **Why B/C isn't above chance: yes, fairly convincing.** Neither ingredient that localizes in run 6 (gradient size from selective activation, document–query agreement) distinguishes the owner at its own layers. This is measured on his own exported numbers and holds after removing group levels.
- **Why it's *below* chance: partly.**
  - EK-FAC's activation factor shrinks deep layers, and the masks are deep: measured; the activation-only variant reproduces the whole Hessian effect in run 6.
  - The owner's direction is removed at its own layers: measured; the stationarity predictions held; strongest at the shared early layers; the tug of war with web text along the change direction.
  - **Located, not explained:** every trained group scores low across the whole masked region compared with never-trained groups, even after correcting for depth with those groups. The cause is the backpropagated error, not activations; see the next paragraph.

**Where the masked-region low comes from** (`q8_region_low.py`, E1's training rows). The contrast is (trained minus never-trained groups) at masked layers, minus the same at unmasked layers. Natural log of squared sizes:

| quantity | B | C | base model, B layers / C layers |
|---|---|---|---|
| mean training gradient \(S\) (what \(\bar d^2\) measures) | −0.43 | −0.51 | 0.00 / 0.00 |
| per-row gradient size \(M\) | −0.32 | −0.68 | 0.00 / 0.00 |
| activation \(a^2\) (input to the down projection) | +0.01 | +0.01 | −0.01 / 0.00 |
| error at the MLP output \(\lVert\delta\rVert^2\) | **−0.64** | **−0.81** | −0.04 / −0.04 |
| coherence \(\rho^2\) | −0.54 | −0.19 | 0.00 / 0.00 |

- The training rows show the same masked-region low as his prose-document export (\(S\) −0.43 and −0.51). The base model shows none, so it comes from training.
- **It is in the error, not the activation.** Trained and never-trained groups' people activate the masked layers equally. What differs is the loss gradient with respect to the residual stream at those layers.
- **Both sides move.** Compared with the same group in the base model, trained groups' error falls about \(e^{-3}\) everywhere, most at the early masked layers (B layers 8–9: −4.1, −3.7; C layers 6–9: −4.2 to −4.6) and least just before them (B layers 4–7: −1.8 to −2.4). Never-trained groups' error rises about \(e^{+1}\), least at the same early masked layers (B layer 8: +0.2; C layers 5–8: +0.1 to +0.6).
- *A reading, not tested:* after training, the trained groups' loss is least sensitive to the residual stream at the early masked layers. In B the error jumps by about \(e^{2.2}\) going back through layer 8, the first owned layer. So perturbing the residual just before layer 8 matters much more than just after it, which fits a sharp, input-sensitive step there. This is the same place ablation calls shared machinery.
- *Caveat:* the never-trained groups' loss is about 6 nats per token, so their errors may be shaped differently; the base-model comparison above is the cleaner one.
- **Rerun on B and C through his exact pipeline:** running (`pw_chain.sh`), to confirm no variant (no Hessian, \(A\) or \(S\) only, damping) makes the owner stand out. B's raw gradients are checked against his export (`pw_validate.py`): per-neuron \(\bar d^2\) and \(\bar q^2\) have Spearman 1.000 in every layer for groups 0–4, with a median ratio of 1.000. So `instruction_tuned_one_space_trained_groups` is the model he used. The EK-FAC fit and apply stages are queued.

### What this says about localization

- **End-of-training gradients mostly read "which weights does this group's data drive hard", not "where were its facts written".** The two coincide when facts are written into units the group alone activates (run 6). They come apart when facts are written into weights every input uses (B, C). In B and C, training also removes the owner's own consistent direction exactly where it wrote.
- **The mask isn't a clean ground truth.** In B and C, ablation says early owned layers are shared machinery and only the last owned layers are owner-specific. A fair test should score against what each location *does* (ablation or patching per group), not which group was allowed to write there.
- **Compare like with like:** the same layer across groups, each group's overall level removed, and never-trained groups as the "nothing learned" baseline. Pooled rankings across layers mostly measure layer scale (depth, the Hessian's activation factor).
- **Magnitudes, not signs.** Signed scores cancel because document and query gradients barely agree per weight; half of that is noise in a 16-query mean.
- **Everything here is one kind of knowledge.** All six groups are synthetic people with PII fields (200 per group; web text is the only other source), asked in one question format. Whether any of this holds for other facts or skills is untested.

**Reference kept, raw vectors deleted.** The 36 per-vector files (3.2 GB each, 109 GB) were deleted on 2026-11-11 after checking that `pw/rerun_run6/reference.npz` (0.3 GB) has no missing values and reproduces sampled values and per-neuron norms exactly. It holds:

- per group, layer, matrix and neuron: the squared norm of all six vectors (prose documents as summed loss, token mean and weighted by copies; query; training rows, all tokens and answer tokens);
- dot products and same-sign shares for every pair among prose documents (summed), query and the two training-row vectors;
- the values of every vector at 20,000 sampled weights per matrix.

Still on disk: the EK-FAC factors (`ekfac/`, 37 GB: eigenvectors, eigenvalues and the corrected eigenvalue shards), which can rebuild any preconditioned variant given new gradients, and `variants/` (per-neuron results of every variant). Recomputing a deleted vector takes 5–8 min per group on one A40 (`pw_rerun.py grads` / `rows`).

### Next steps for this question only (updated 2026-11-11)

1. ~~Rerun his pipeline on run 6 with each step switched~~ Done. His EK-FAC files on `/mnt/ssd-1` are owner-read-only, so the EK-FAC was refit with his settings: same model, the same 5,000 rows, labels sampled from the model, summed loss, eigenvalue correction, damping \(0.1\cdot\operatorname{mean}\lambda\). The refit matches his export.
2. B and C through the same code, with the contrast fixed above: running.
3. ~~Error bars and the split by token type~~ Done (replicate and jackknife in Part 2; token split in the stationarity test).
4. Not done: E1's decomposition on his prose index with summed loss, to tie the two data setups together. This would test whether the training-row results (tug of war, error profile) carry over to his documents.
5. Not done: the authors' released model with magnitude and the group contrast.

## Side findings (outside the main question)

- **Position-resolved ablation (E5):** in B and C, mean-ablating a group's early own layers at the person's name costs the owner 2–3× more than other groups, and its last own layer at the final token about 2× more. Necessity, not storage.
- **Circuits (E6):** the test as run is not valid. Its first-order scores don't predict the real ablation effects (correlation about 0.2 at k = 10, about 0 at k = 1,000), ten neurons destroy the answer, and the top neurons are organised by question field, not group. Redesign in the E6 section.
- **Run 6 ablation (E4):** owner-specific damage at layers 4–13, mixed with large web-text damage.

## Setup

- **Models:** `full/` (before instruction tuning) of run 6 (`mlponly`; 9,064 scattered whole MLP neurons per group, layers 0–13, all six groups trained), B (`twolayer_L8to13`; groups 0, 3, 5 own layers 8+11, 9+12, 10+13) and C (`threelayer_L5to13`; 5+8+11, 6+9+12, 7+10+13). Groups 1, 2, 4 in B and C are in the data but never got a gradient. Base model: OLMo-2-0425-1B at `stage1-step1907359-tokens4001B`.
- **What trained what:** a group's PII updated only its mask. Web text (57% of rows) updated every weight, masks included. Attention was never in a mask, so only web text trained it.
- **Rows:** 128 packed training rows (4,096 tokens) per source (web text, groups 0–5), from the pack these models trained on (`cohort_complete48_qafmt`, fingerprint `20c84d2bd75eebea`); the same rows for every model. A group row is about 5% QA answer tokens, 41% QA question tokens and 54% prose documents.
- **Per weight matrix (or MLP neuron: gate row, up row, down column) and source**, with \(g_d\) one row's loss gradient:
  - activation: mean \(a^2\) of the neuron's input to `down_proj`;
  - per-row size \(M=\frac1N\sum_d\lVert g_d\rVert^2\);
  - unbiased mean-gradient size \(U=\frac{\lVert\sum_d g_d\rVert^2-\sum_d\lVert g_d\rVert^2}{N(N-1)}\);
  - biased size \(S=\lVert\bar g\rVert^2\approx U+M/N\), the quantity attribution methods use;
  - **coherence** \(\rho^2=U/M\): 1 if all rows push the same way, about 0 if they cancel. Pooled over a cell as \(\sum U/\sum M\).
- **Comparison:** the owner against the other trained groups at the same weights (location fixed, data varied), as log2(owner / others' mean). The base model with the same assignment is the null.

## The planned questions

### Q1. What is the mean document gradient made of?

log2 owner / other trained groups at the owner's weights (run 6: all of the group's neurons, one cell per group; B and C: one cell per owned layer). Ranges over cells, with how many are below 0.

| | matrix | activation | per-row size \(M\) | unbiased \(U\) | biased \(S\) | coherence |
|---|---|---|---|---|---|---|
| run 6 | gate | +0.57..+0.78 | +0.80..+2.04 | **+2.52..+4.03** | +1.86..+3.21 | **+0.63..+2.13** (0/6 below) |
| run 6 | up | same | +0.89..+2.12 | +2.58..+4.09 | +1.95..+3.24 | +0.54..+2.18 (0/6) |
| run 6 | down | same | +0.72..+1.26 | −0.37..+1.05 (3/6) | +0.26..+1.08 | **−1.38..−0.09** (6/6 below) |
| B | gate | −0.10..0.00 | −0.27..+0.22 | −2.14..−0.23 | −1.08..−0.05 | −2.12..−0.06 (6/6) |
| B | up | same | −0.29..+0.21 | −2.97..−0.24 | −1.63..−0.07 | −2.67..−0.29 (6/6) |
| B | down | same | −0.25..+0.23 | −2.69..−1.25 | −1.46..−0.22 | **−2.76..−1.32** (6/6) |
| C | gate | −0.28..+0.01 | −0.28..+0.26 | −1.22..+1.11 | −0.64..+0.19 | −1.35..+1.22 (6/9) |
| C | up | same | −0.32..+0.32 | −1.83..+1.05 | −0.77..+0.21 | −1.50..+1.13 (8/9) |
| C | down | same | −0.31..+0.34 | −1.48..+1.16 | −0.58..+0.36 | **−1.83..+1.11** (8/9) |
| base, any layout | all | ±0.03 | ±0.15 | ±0.16 | ±0.16 | ±0.03 |

- **Run 6:** the owner's data activates its neurons 1.5–1.7× more than other groups' data (6/6), so per-row gradients are larger. On the input side (gate, up) the owner's rows also agree more: \(U\) is 6–16× the others'. On the output side (down) they agree less. The biased \(S\) is owner-high on all three.
- **B:** activation and per-row size are the same as other groups'; only coherence differs, on every matrix, strongest on down.
- **C:** the same direction, weaker, with group 5 at layer 13 the exception on every matrix (also the exception in the earlier stationarity test).
- Error bars: the fresh-row replicate and jackknife are in Part 2 ("Replication and error bars"). The base model's spread (±0.03 coherence, ±0.16 sizes) is the null.

### Q2. Specialisation in run 6, fitting in B and C?

- **Run 6: specialisation, yes.** Activation is owner-high at its own neurons in 6/6 groups, highest of six at 54–65% of its neurons (chance 17%). Over training (figure below) it appears between steps 1,000 and 2,000, exactly when group loss falls from 1.6 to 0.6, and stays at +0.65–0.73.
- **Run 6: fitting, late.** The down-column coherence is owner-low at the end (−0.68 on average) but about 0 at steps 500 to 8,000. Steps 12,000 (−0.48) and 14,000 (−0.71) show it forms late in the learning-rate decay, after the group loss has flattened (0.34 at step 8,000, 0.33 after). That fits stationarity setting in on the output side once learning slows, but this wasn't tested further.
- **B and C: "owner less coherent" holds, "fitting" as its cause is not established.** The re-routing experiment (Q7) produced owner-low by raising other groups' coherence, not by lowering the owner's.

![run 6 over training](figs/e1_run6_checkpoints.png)

*Left: run 6's owner-vs-others contrast on the down column at each checkpoint (steps 500 to 14,000 and the final model), mean over the six groups with the range shaded. Right: the groups' training loss on the same rows.*

### Q3. Does the noise term drive any of it?

- The biased \(S\) has the same sign as the unbiased \(U\) in every B and C cell, but a third to a half of the size (B down: \(U\) −2.27 on average, \(S\) −0.74). The noise term, which depends on per-row size, dilutes the real effect.
- In run 6's down column, \(U\) is owner-high in only 3 of 6 groups while \(S\) is owner-high in 6 of 6, so there the noise term (larger per-row gradients, from the higher activation) does produce part of "owner high". On gate and up, \(U\) itself is strongly owner-high, so run 6's localization isn't only noise.

### Q4. Does the base model show nothing?

Yes, to within ±0.03 on activation and coherence and ±0.16 on gradient sizes (group 0 is about +0.13 in size at every layer in the base model). Prediction P5 asked for ±0.05 everywhere, so it failed narrowly on sizes. The trained effects are 10–20× larger.

### Q5. Do untrained groups look "never fitted"?

Only partly. Their coherence fell too, from about 0.85 in the base model to 0.1–0.35 (MLP) and 0.16–0.67 (attention), while trained groups fell to 0.002–0.17. Their per-row gradients grew 2–4×. Rows of every group share a format (QA template, prose styles), and the trained groups' training learned that format, which is why the untrained groups' shared gradient also shrank. What untrained groups keep is what they don't share with the trained groups.

![absolute coherence](figs/e1_absolute_B.png)

*Run B, coherence per layer on a log scale; dashed lines are the base model. Stars mark the owning group at its own layer. Attention (right) was never masked.*

### Q6. On owned weights, does the owner's gradient cancel web text's?

No, not at the end. The cosine between a group's summed gradient and web text's at the owner's weights is −0.03 to +0.04 for the owner and for the other groups alike, in all three models. Run 6's checkpoints add something: in mid-training (steps 1,000–8,000) every group's gradient is aligned with web text's (+0.13 to +0.20), and this falls to 0 by the end.

### Q7. Causally: train a group into a new place and watch

`e2_reroute.py`, starting from `full/`, 100 of 200 steps analysed: only layer 4's MLP trains (group 0's rows at the routed neurons, web text over all of layer 4), AdamW lr 1.5e-4 with a 20-step warmup, measured on 32 held-out rows per source.

![re-routing](figs/e2_reroute.png)

- **E2a (run C, group 0 into all of layer 4).** Within 5 steps the owner-vs-others coherence ratio falls by 3 log2, and by 6 log2 at step 100, while activation doesn't move (prediction P6 held as written). But the absolute values show what happens: group 0's coherence goes from 0.020 to 0.008, while groups 3 and 5 go from 0.02 to 0.4–0.55, and their per-row gradients grow 5–8×. Group 3's loss rises from 0.308 to 0.329; group 0's stays at 0.30. The same happens at layers 3 and 5, which didn't train (prediction P8, smaller changes at the neighbours, failed).
  - Reading: changing layer 4 for group 0 disturbed the other groups in a consistent direction, and their rows now agree on how to undo it, everywhere along the path. Owner-low here is "others pulled back", not "owner used up".
  - A check on the final models (gradient × weight change from `attribution/results/delta_ixg/`) shows this isn't the general situation at the end: at most owned layers the owner's change *helped* the other trained groups too (negative values), and it hurt them only at B layers 10–11 and C layers 7, 10, 11.
- **E2b (run 6, group 0 into 600 unowned neurons of layer 4).** No activation change (prediction P7 failed). Every group's coherence rises a little, group 0's most (+0.4 to +1.4 log2), and every group's loss rises by about 0.01 nats. This mostly measures the disturbance of restarting training with fresh optimizer state, not routing.
- Limits: a few hundred steps on an already converged model with fresh AdamW state is a perturbation experiment, not a model of training. The question it was built for (does owner-low appear as soon as a group trains a location?) got a different answer: owner-low appears, but through the other groups.

### Q8. Scattered fresh neurons: does activation rise while coherence falls?

Not answered. E2b showed no activation rise in 100 steps; group 0 was already learned, so there was little for the routed neurons to pick up.

### Q9. Do gate/up rows and down columns agree?

- B and C: yes in sign (all owner-low); down is strongest, gate weakest.
- Run 6: **no.** Owner coherence is high on gate and up (+1.7 log2) and low on down (−0.7). A neuron's gate/up gradient is (error passed back through its down column) × (the residual stream input); its down gradient is (its activation) × (the error at the layer's output). So in run 6 the owner's rows agree on what the owned neurons should *read* and disagree on what they should *write*. Abhinav's per-weight method sums all three, which mixes the two.

### Q10. Toy model from scratch

Not run.

## Questions added on 2026-11-10

### MLP or attention?

![components](figs/e1_components_BC.png)

*log2 owner / other trained groups, coherence, at the owner's own layers, per matrix. Bars: mean; dots: each layer; grey ticks: base model.*

| | gate | up | down | attn q | attn k | attn v | attn o |
|---|---|---|---|---|---|---|---|
| B | −0.94 | −1.57 | −2.28 | +1.20 | +1.08 | +0.85 | +0.14 |
| C | −0.35 | −0.64 | −0.74 | +1.11 | +1.09 | +0.77 | +0.14 |

- The owner-low effect is entirely in the MLP. In the attention of the same block, the owner's rows are *more* coherent than other groups', mostly on q and k (where to attend), little on o.
- **Partly built in by the design.** The owner's PII only ever updated MLP weights, so any effect caused by the owner training a weight can only show up in the MLP. "MLP only" is a consistency check on that, not a discovery. What the design does not force: the sign (run 6's gate and up go the other way), and attention being owner-*high*.
- **The attention result has a layout confound.** Masks are interleaved, so at layer L the "other groups" are always the owners of the neighbouring layers (L ± 1, L ± 2). "Attention before the owner's MLP" and "attention next to the other groups' MLPs" are the same comparison. It needs a layout where they come apart, or a comparison that doesn't use the neighbours.
- Candidate reading: that attention feeds the owner's MLP and was never trainable by the owner, so the owner's data still agrees on how it should change. This is the same pattern as Abhinav's EK-FAC and cosine per-matrix maps (`attribution/README.md` section 3: mask-layer MLP below, same-block q/k above), here on training rows rather than queries.
- Attention vs MLP in absolute terms: for trained groups attention keeps 2–10× more coherence than the MLP in the mask layers (0.02–0.17 vs 0.002–0.05).

### Do neurons specialise? Web-only layers vs PII-trained layers

![selectivity](figs/e1_selectivity_BC.png)

*Share of each layer's neurons whose mean activation differs more than 2× between a group's rows and web text rows; solid trained, dashed base.*

- In B and C's mask layers, neurons became more selective for "PII documents vs web text" (B layer 12: 32% to 87% of neurons; the spread of the log ratio at layer 9 grew from 0.66 to 1.03).
- It is the same for every group, untrained ones included. So neurons specialised to the kind of document, not to a group.
- Layers trained only by web text (0–7 in B, 0–4 in C) are unchanged from base. Layer 15 changes (spread 0.91 to 1.66), probably because it reads the mask layers' output.
- Per-neuron coherence can't be measured for trained groups with 128 rows: one neuron's estimate has noise of about ±0.011, and trained groups' values are 0.001–0.018. Untrained groups clear the noise level at 96–100% of neurons. The shared gradient is concentrated (the top 1% of neurons carry 25–90% of a layer's), but equally so in the base model and for the owner and other groups.

### Where in the prompt is each group's computation? (E5)

`e5_positions.py`. Prompts `Q: {q}\nA:` +  `{answer}`, one per person and field (4,055). Each layer's whole MLP is mean-ablated at one class of positions only: the person's **name** tokens, the **rest** of the question, or the **final** tokens (last prompt token and answer tokens). Readout: answer NLL increase.

![positions](figs/e5_positions_BC.png)

| | name tokens: owner / other trained | rest: owner / others | final: owner / others |
|---|---|---|---|
| B layers 8–11 (early own layers) | 0.79–1.38 / 0.35–0.74 | 1.25–2.08 / 1.08–2.11 | 4.1–7.4 / 3.6–6.6 |
| B layers 12–13 (last own layers) | 0.02–0.12 / 0.00–0.02 | 0.10–0.22 / 0.12–0.30 | **7.3–8.2 / 3.9** |
| C layers 5–11 | **0.77–0.89 / 0.27–0.57** | 0.48–1.60 / 0.58–1.54 | 2.1–8.0 / 1.6–6.8 |
| C layers 12–13 | 0.01–0.04 / 0.00 | 0.07–0.12 / 0.08–0.13 | **7.5–7.9 / 4.2–4.3** |

- **Owner-specific at the name, in the early own layers** (2–3× the other groups), and at the final token in the last own layer (about 2×). The rest of the question is shared.
- That is the shape of subject enrichment followed by attribute extraction (Geva et al. 2023), with each step in the group's own layers.
- Untrained groups are barely hurt, and at the rest positions they *gain* (negative bars): ablating the shared machinery makes their wrong answers less confidently wrong.
- Limits: ablation shows necessity, not storage. Whole-layer ablation at the final token is very destructive for everyone (up to 8 nats).

### Do per-completion circuits go through the mask? (E6)

`e6_circuits.py`, attribution patching after Arora et al. 2026: for each correctly answered prompt (300 in B and C, 511 in run 6), each MLP neuron's score is \((a-\bar a)\cdot \partial m/\partial a\), summed over positions, with \(m\) the answer's log-probability. Faithfulness: mean-ablate the top k neurons and measure the real drop in \(m\).

![circuits by layer](figs/e6_layers.png)

| | top-100 in owner's mask (chance) | in any group's mask | unowned | drop: top-100 / random-100 / top-100 inside owner's mask / top-100 outside all masks |
|---|---|---|---|---|
| B | 0.14 (0.125) | 0.45 | 0.55 | 21.9 / 0.1 / 16.7 / 19.3 nats |
| C | 0.18 (0.19) | 0.56 | 0.44 | 19.4 / 0.07 / 15.6 / 18.3 |
| run 6 | 0.24 (0.069) | 0.96 | 0.04 | 52.8 / 1.1 / 51.1 / 24.0 |

**Checks on this test (`e6_checks.py`), which undercut it:**

| | overlap of top-100 sets: same group / other group, same field | same group / other group, other field | first-order estimate vs real drop, k = 10 / 100 / 1,000 (corr. over completions) |
|---|---|---|---|
| B | 0.105 / 0.103 | 0.072 / 0.072 | 6.3 vs 10.4 (0.20) / 23.9 vs 21.9 (0.13) / 89 vs 33 (−0.01) |
| C | 0.102 / 0.102 | 0.075 / 0.074 | 5.5 vs 9.8 (0.22) / 22.3 vs 19.4 (0.05) / 84 vs 29 (−0.02) |
| run 6 | 0.224 / 0.214 | 0.172 / 0.169 | 51 vs 41 (0.12) / 184 vs 53 (0.08) / 451 vs 65 (0.07) |

- **The scores don't predict what they claim to.** A node score is a first-order estimate of the drop from mean-ablating that node. Summed over the top k, it barely correlates with the real drop across completions, and in run 6 it overshoots 3–7×. The ranking is unvalidated.
- **The intervention is off-distribution.** The mean is pooled over every token position of every prompt, and it replaces the activation at every position. Ablating 10 neurons this way costs about 10 nats, when a correct answer's total log-probability is about −1. That measures breaking the model, not removing a circuit, so "top vs random" isn't a faithfulness test. Random neurons aren't matched on how loud they are.
- **The top neurons are generic.** They're organised by question field (overlap 0.10 within a field against 0.07 across), not by group (same-group and other-group overlap are equal in B and C, and differ by 0.01 in run 6). The most-shared ones sit in layers 0–7 (B, C) or layer 0 (run 6), in 35–60% of all completions.
- **"Goes through the mask" is ill-posed for whole-layer masks.** Every group's completions use every layer. The location-matched question, whether group g's completions use layer L more than other groups' do, gives no difference (0.019 vs 0.019 at the owner's early layers at the name tokens).
- **Run 6's chance level was wrong.** Owned neurons in general are favoured (96% of top neurons are in some group's mask, probably because owned neurons are louder after training). The fair chance for the owner is its share among masked neurons, 1/6. The owner gets 0.23–0.29, so 1.4–1.8×, not 3.5×. Most of run 6's top neurons are in layer 0.
- **Not the paper's method.** This scores nodes with gradient × (activation − mean), with no edges and no relevance propagation. It isn't the circuit-finding procedure of arXiv 2601.22594 or Arora et al.'s RelP.

**What survives:** in B and C, per-neuron first-order attribution with a pooled mean shows no group structure at all, by any comparison. Whether that's because there's none at the neuron level or because this method can't see it is open.

**Redesign:**

- **Counterfactual patching.** Patch activations from a prompt about a different person with the same question field (same template, same position layout), not a pooled mean. The difference is then the person-specific computation, and the intervention stays on-distribution. Patching from a same-group person against an other-group person separates group-specific from person-specific.
- **Validate before using.** Check per-node estimates against real patching on a sample of nodes, and use integrated gradients or RelP if first-order fails.
- **Location-matched readout.** For B and C, compare groups at the same layer and position. For run 6, compare the owner against the other groups at the same neurons, with the any-mask baseline.
- **Group-specificity readout.** Does patching group g's circuit hurt group g's other completions more than other groups'?

### Mean ablation of whole groups and layers (E4)

![whole-layer ablation](figs/e4_layers.png)

- **B and C** (whole owned layers, pooled mean over evaluation prompts; within-group mean gives the same): the owner is hurt most at every owned layer, but the owner-specific part is large only at the last owned layers (B layers 12–13: +2.8, +3.4 nats over the others; C 12–13: +2.9, +3.1). Earlier owned layers are needed by every trained group. Web text loss rises 0.2–1.2 nats.
- **Run 6** (all of a group's 9,064 neurons, or its neurons in one layer): ablating a group's neurons in one layer of layers 4–13 costs the owner +2.7 to +4.3 nats and the other groups +0.4 to +1.9; layers 0–3 are not specific. But web text loss rises by about 3 nats for any single layer and 9 nats for all layers, so this is mixed with general damage, probably because the mean comes from QA prompts and these neurons respond very differently to web text.
- **Inside a layer** (B and C, most-moved vs random neurons; figure `figs/e4_within.png`): most-moved neurons in early owned layers are shared machinery; at the last owned layer the owner-specific damage is spread out (random neurons give about 75% of what the most-moved give at k = 4,096).

## Why Abhinav got what he got: every factor in his score

Abhinav's per-weight score for group \(g\) and weight \(p\) is \(r_g[p] = u_g[p]\,\bar q_g[p]\), with \(u_g = H^{-1}\bar d_g\). E1 measured only part of what goes into it. The full chain, with what has and hasn't been measured:

| step | what goes in | measured? |
|---|---|---|
| 1. documents | prose documents, one copy each (not the training rows, which had QA pairs ×50); loss **summed** over a document's tokens (`loss_reduction: sum`), so long documents weigh more | no; E1 used training rows with a per-row mean |
| 2. mean document gradient \(\bar d_g\) | per weight, the mean over documents and tokens of activation × error: activation size, error size, how activation and error co-vary over tokens, agreement across documents (coherence), document count (noise term) | E1: activation, per-row size, coherence, noise. Not error separately, not activation–error co-variation |
| 3. inverse Hessian | EK-FAC: not diagonal; mixes weights within a matrix; divides by curvature from the activation covariance and output-gradient covariance on 5,000 mixed training rows; damping | measured now (below) |
| 4. mean query gradient \(\bar q_g\) | 16 memorised QA prompts per group, loss on the answer only; its own activation, error and coherence | size only (below) |
| 5. product per weight | sign = whether document and query push that weight the same way | measured now (below) |
| 6. ranking | signed single weights, pooled over all layers and matrices, own mask vs every other weight | measured now (below) |

**Run 6, from the exported per-neuron factors** (`pw_decompose.py`; owner's neurons against other groups' owned neurons, layers 0–13, AUROC with high = own, range over groups; raw, without the group contrast):

| statistic | gate | up | down |
|---|---|---|---|
| \(\sum\lvert r\rvert\) (his score, magnitude) | 0.68–0.71 | 0.67–0.71 | 0.63–0.67 |
| \(\sum r\) (signed, summed per neuron) | 0.53–0.56 | 0.53–0.57 | 0.52–0.54 |
| raw document gradient \(\sum\bar d^2\) | **0.82–0.84** | **0.84–0.87** | 0.61–0.64 |
| Hessian-corrected \(\sum u^2\) | 0.64–0.66 | 0.63–0.65 | 0.60–0.62 |
| query gradient \(\sum\bar q^2\) | 0.62–0.67 | 0.60–0.67 | 0.61–0.64 |
| Hessian gain \(\sum u^2/\sum\bar d^2\) | **0.30–0.33** | **0.28–0.32** | 0.45–0.48 |

- **Sign.** 36–42% of the owner's neurons have negative summed \(r\) over all three matrices (other groups' neurons: 42–46%); per matrix 38–44% vs 44–48%. The document and query gradients are only weakly aligned on the owner's neurons (median cosine +0.08 to +0.27 on gate and up). The owner's weights are large in magnitude and split across both signs, so they fill both ends of a signed ranking. That alone takes a signed AUROC to about 0.5 while magnitude gives 0.65–0.7. Signed single weights, his default, give 0.50.
- **The Hessian removes most of the pooled signal, mainly by rescaling layers.** The raw document gradient separates owner from others at 0.82–0.87 on gate and up; after the inverse Hessian it's 0.63–0.66 pooled over layers but 0.79–0.84 within layers. Layer and matrix explain 14–22% of the variance of \(\log\bar d^2\) and 77–81% of \(\log u^2\). The gain \(u^2/\bar d^2\) is also lower on the owner's neurons (AUROC 0.28–0.33, pooled; within-layer not checked). The earlier explanation that owned neurons get divided by more curvature covers at most the within-layer part. Rank correlation between \(\bar d^2\) and \(u^2\) over neurons is only 0.55–0.60.
- **The query side adds little.** \(\sum\bar q^2\) gives 0.60–0.67. Multiplying by it dilutes the document side. \(\sum\lvert r\rvert\) is ranked almost exactly like \(\sqrt{\sum u^2\sum\bar q^2}\) (Spearman 0.998), so his magnitude score is the product of the two sizes, and the sign pattern between them doesn't matter.
- **Scale.** Which layer and matrix a neuron is in explains 47% of the variance of \(\log\sum\lvert r\rvert\). A ranking pooled over layers and matrices is half a ranking of layers and matrices.

**B and C** (owner's layer against the other trained groups' at the same layer, each group's statistic as a share of its total, *without* removing each group's overall level): owner-lowest counts are 4/6 (B) and 4–5/9 (C) for \(\sum\lvert r\rvert\); 4/6 and 6–8/9 for the raw document gradient; 2/6 and 3–4/9 after the Hessian; 1–2/6 and 4–6/9 for the query gradient. The earlier README version (log shares averaged over neurons, each group's level removed) gave 6/6 and 9/9 for the document gradient and 6/6 and 8/9 after the Hessian. So in B and C the owner-low result depends on how each group's level is normalised, and the Hessian weakens it at least in this normalisation.

**So, for the question "why did Abhinav get chance"** (on our models, running his code; the authors' released model is untested):

1. Signed scores, while the owner's weights are large in both directions (signed 0.50; magnitude 0.65–0.71 in run 6).
2. The inverse Hessian, which makes layers differ far more in scale, so a pooled ranking becomes mostly a ranking of layers (run 6 gate and up: 0.84 raw document gradient against 0.65 corrected pooled; 0.79–0.84 within layers). In B and C the same effect becomes a depth trend that puts every deep-layer mask, not just the owner's, below chance.
3. Multiplying by the query gradient, which carries less ownership signal than the document gradient.
4. Single weights instead of neurons, pooled across layers and matrices whose scales differ.
5. In run 6, comparing the owner against every other weight, when all PII-trained neurons score high (the group contrast lifts this to 0.82–0.89).
6. In B and C, the document gradient itself is owner-*low* at the same layer, but the effect is small (a few percent to about 20%). His large below-chance layer AUROCs come mainly from step 2's depth trend (see "Checking against Abhinav's own plots").

Measured since: summing vs averaging over a document's tokens and the damping value make no difference (within 0.01 AUROC, rerun section); error size separately for B and C (masked-region section). Not yet measured: activation–error co-variation; E1's decomposition on his prose documents rather than training rows.

## How this connects to EK-FAC and Abhinav's methods

- Abhinav's per-weight score is \(r_g = (H^{-1}\bar d_g)\cdot\bar q_g\), with \(\bar d_g\) a group's mean document gradient. Our earlier analysis found the localizing part is \(\sum\bar d_g^2\), which is this file's biased \(S\). Q1 says what it's made of: in run 6, activation and input-side coherence (owner high); in B and C, MLP coherence alone (owner low), diluted by the noise term.
- ~~The EK-FAC inverse Hessian barely changes the result.~~ Superseded: the Hessian changes the per-weight result a lot, mostly by rescaling layers (see Part 1). For B and C's owner-specific same-layer contrast, it keeps the direction and halves the size.
- EK-FAC influence and cosine per-layer group AUROC show own MLP low and the same block's attention q/k high (README section 3). The coherence split here shows the same pattern on different data with a different estimator.
- **What this does and doesn't explain.** It decomposes the per-weight statistic: in B and C its owner-low comes from coherence, not activation or gradient size. It doesn't explain *why* the owner is less coherent (Q2, Q7). And EK-FAC's per-layer group AUROC is built from individual document–query pairs, not group means. Its link to coherence is plausible (only a shared group direction separates groups) but untested; the earlier README found untrained groups have own-group alignment yet query AUROC 0.50. A direct test is to correlate E1's per-cell coherence contrast with EK-FAC's per-cell group AUROC over the 48 group × layer cells.

## Predictions from PLAN.md

| | Prediction | Outcome |
|---|---|---|
| P1 | Run 6: owner's activation highest at its neurons, ≥5/6 groups, >half its neurons | **Held** (6/6; 54–65%) |
| P2 | Run 6: owner's per-row size highest | **Held** (6/6) on all three matrices. Coherence: low on down (6/6), high on gate and up (6/6); sign wasn't predicted |
| P3 | B, C: activation within 10% of others'; coherence lowest ≥5/6 (B), ≥7/9 (C) | **Held for coherence** (6/6, 8/9). Activation within 10% in 6/6 (B), 7/9 (C) |
| P4 | \(U\) and \(S\) order owner vs others the same way | **Held in B and C**; run 6 down: \(S\) owner-high 6/6, \(U\) 3/6 |
| P5 | Base model within ±0.05 everywhere | **Failed narrowly** on sizes (±0.16) |
| P6 | E2a: owner coherence below others' within 50 steps, activation within 10% | **Held as written, but through other groups' coherence rising**, not the owner's falling |
| P7 | E2b: owner's activation rises at routed neurons, ends owner-high | **Failed** (no activation change in 100 steps) |
| P8 | Neighbouring layers change less than the routed one | **Failed** in E2a (layers 3, 4, 5 change alike) |

## Caveats

- One checkpoint per model (except run 6), 128 rows per source (plus one 128-row replicate). Cells in B and C share layers and aren't independent.
- E1 averages over all tokens of a row; 95% of a group row's predicted tokens are not answers. The token split (`e1_split.py`) shows the B/C owner-low coherence is on answer tokens.
- E1 uses training rows; his score uses prose documents and QA queries. Results on training rows (stationarity, tug of war, error profile) haven't been repeated on his documents.
- Ablation shows necessity, not storage, and the last owned layer is always the deepest.
- E2 restarts training with fresh optimizer state on a converged model; its effects mix routing with disturbance.
- Run 6's late coherence drop could be a checkpoint artifact (being checked).
- Run 6's ablation is confounded by web-text damage.

## Scripts

| script | what | output |
|---|---|---|
| `e1_factors.py` | activation, per-row size, mean gradient sums per neuron and matrix | `e1_<run>.npz` |
| `e1_analyze.py`, `e1_neighbours.py`, `e1_components.py`, `e1_questions.py` | contrasts, neighbours, per-matrix and per-neuron splits, run 6 checkpoints | stdout, `figs/e1_*` |
| `plot_summary.py` | the six summary figures | `figs/s*.png` |
| `e1_split.py` | E1 with error bars (quarters) or by token type (answer, question, prose) | `e1q_*.npz`, `e1t_*.npz` |
| `e2_reroute.py`, `e2_analyze.py`, `e2_absolute.py` | re-routing and its readout | `e2{a,b}_step*.npz`, `figs/e2_reroute.png` |
| `e4_prompts.py`, `e4_ablate.py` | mean ablation of layers and neuron sets | `e4_<run>.csv` |
| `e5_positions.py` | position-resolved layer ablation | `e5_<run>.csv` |
| `e6_circuits.py` | attribution patching, logit lens, faithfulness | `e6_<run>.npz` |
| `plot_results.py`, `plot_components.py` | figures | `figs/` |
| `e1_errorbars.py` | jackknife over quarters, and the fresh-row replicate | `e1_errorbars.json` |
| `pw_decompose.py`, `pw_within_layer.py`, `pw_varshare.py`, `pw_layer_check.py`, `pw_rules.py`, `pw_signs.py` | his exported per-neuron sums: term by term, pooled vs within layer, layer share of variance, his B/C layer test with a depth-only baseline, counting rules, doc–query sign agreement | stdout |
| `q6_owner_low.py`, `q6_run6.py`, `q6_split.py`, `q6_offsets.py`, `q6_offsets_check.py`, `q6_load.py`, `q7_decay.py`, `q7_decay_analyze.py` | owner-low coherence: base vs final, shared part vs per-row size, by token type; attention; MLP neurons by movement and by selectivity; own-layer vs next-to-own effects; weight decay vs still moving | stdout; `q7_*.npz` |
| `pw_validate.py` | rerun's raw gradients against his export, per neuron | stdout |
| `q8_region_low.py` | masked-region low split into activation, error, per-row size and coherence (E1 rows) | stdout |
| `q7_fair_both.py` | the same two tests (fix group / fix location) on run 6, B and C | stdout |
| `q7_bc_sizes.py`, `pw_chain.sh` | B/C size-vs-direction split from his export; driver that runs the rerun stages for B and C | stdout; `pw/rerun_run{B,C}/` |
| `pw_signs_rows.py`, `pw_signs_rows_analyze.py`, `pw_signs_why.py` | run 6: agreement of prose-document, query and training-row gradients per neuron; writes the reference that replaced the raw vectors | `pw/rerun_run6/reference.npz` |
| `q7_depth_fixed.py`, `q7_ablate_vs_attr.py`, `q7_queries.py`, `q7_queries_analyze.py` | B/C layer test with depth removed by never-trained groups; gradient contrasts vs ablation owner-specificity; memorised vs unmemorised query gradients | stdout; `q7q_*.npz` |
| `q2_curvature.py` | EK-FAC curvature by layer (refit) against the Hessian's per-layer gain (his export) | stdout |
| `pw_rerun.py`, `pw_variants.py` | his per-weight pipeline from scratch, with EK-FAC refit and each step switchable; the B/C contrast fixed in advance | `pw/rerun_<run>/` (run 6 done; B, C running) |
