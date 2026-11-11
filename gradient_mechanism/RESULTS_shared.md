# Why gradient attribution localizes run 6 but not B and C

Sorry in advance for the EXTREMELY LONG notes, but I thought this was probably important to figure out. Would appreciate any thoughts people have!

## Overview

We continual pretrain Olmo2-1B on web text plus six groups of synthetic people (200 people per group, PII fields such as birth city, email, phone and driver's license). In our masked models, each PII group's facts update only that group's mask. On the other hand, web text (57% of training rows) updated every weight.

Here, a neuron means row \(i\) of `W_gate`, row \(i\) of `W_up` and column \(i\) of `W_down` together:

![neuron](figs/neuron.png)

**Run 6:** each group gets 9,064 whole neurons scattered over layers 0–13, about 650 of each layer's 8,192. We train all 6 PII groups.

![run 6 mask](figs/run6_neurons.png)

**B:** groups 0, 3 and 5 each get two whole MLP layers (8+11, 9+12, 10+13). Groups 1, 2 and 4 are not trained.

![run B mask](figs/runB_two_layers.png)

**C:** three layers per group (5+8+11, 6+9+12, 7+10+13).

![run C mask](figs/runC_three_layers.png)

Attention and layers 14–15 are not masked in any of the three models, meaning they're only trained by neutral web text and LoRA instruction tuning.

## Summary

The attribution score for group \(g\) is, per weight,

\[
r_g = (H^{-1}\bar d_g)\odot\bar q_g ,
\]

where \(\bar d_g\) is the mean loss gradient over the group's prose documents, \(\bar q_g\) is the mean gradient over 16 question-answer queries the model gets right, and \(H^{-1}\) is the EK-FAC Hessian approximation. Localization asks whether weights with high scores are the ones in \(g\)'s mask.

When ranked by signed single weights with all layers pooled, all three models give answers at chance. When ranked by magnitude, run 6 achieves an AUROC of about 0.7, while B and C are under 0.5.

| | run 6 | B | C |
|---|---|---|---|
| group's activation at its own neurons, vs other groups' (Section 2, 4) | 1.5–1.7× | 0.93–1.00× | 0.82–1.01× |
| group's document gradient (squared) at its own neurons, vs other groups' (Section 3) | about 3.4× | about 0.85× | about 0.93× |
| \(\sum\lvert r\rvert\): own neurons vs other groups' neurons, AUROC (Section 1, 3) | 0.67–0.71 | 0.45–0.52 | 0.45–0.53 |
| \(\sum\lvert r\rvert\): own layers vs all layers 0–13, AUROC (Section 5) | | 0.04–0.17 | 0.06–0.30 |

## Explanation

Each MLP in Olmo computes \(h=\mathrm{SiLU}(W_\text{gate}x)\odot(W_\text{up}x)\) and outputs \(W_\text{down}h\). Let \(\delta\) be the loss gradient at that output. Then, gradients for neuron \(i\) at one token are

\[
\nabla_{W_\text{down}[:,i]} = h_i\,\delta,\qquad
\nabla_{W_\text{up}[i,:]} = (W_\text{down}[:,i]^\top\delta)\,\mathrm{SiLU}(z_i)\,x^\top,
\]

and similarly for `W_gate`. Both terms are proportional to how strongly the input activates the neuron. Therefore, a group's gradient is large on the neurons its own inputs activate. Note that this doesn't say anything about the direction of the error.

**Run 6:**
In run 6, each group's neurons respond to that group: in all six groups, the group's own data activates its neurons 1.5–1.7× more than other groups' data does. This selectivity appears at steps 1,000–2,000, when the groups' loss drops. As a result, the squared norm of a group's document gradient on its own neurons is about 3.4× that of the other groups' gradients on the same neurons.

We are interested in the per-weight score \(r_g[p]=u_g[p]\,\bar q_g[p]\). Note that the magnitude of the score is large wherever both the document and the query gradient are large, which is on the group's own neurons. The sign of \(r_g[p]\) depends instead on whether the two gradients push weight \(p\) in the same direction.

On the group's own neurons, the two gradients have the same sign only slightly more often than chance (cosine +0.05 to +0.15, same-sign share 0.52–0.56). So the group's weights get large positive and large negative scores in nearly equal numbers. A ranking by signed score places them at both ends, and its AUROC falls to 0.50–0.57. A ranking by magnitude gives 0.67–0.71.

**Runs B and C:**
In B and C, we have entire layers dedicated to a single group, so every input passes through every layer. The mean activation of a group's layer is the same for that group's data as for other groups' data, to within 10% in 13 of the 15 group–layer pairs. Since gradient size scales with activation, it does not distinguish the group there. At a fixed location, the group's gradient is the same size as the other trained groups' or slightly smaller (by 0–17%, depending on the statistic and the test). The AUROCs below 0.5 have three sources, only the last of which is specific to the group:

1. **Depth.** After the inverse Hessian, the per-layer score decreases with depth for every group, including the untrained ones, and all masked layers lie in the deeper half of the network (layers 5–13).
2. **Trained vs untrained groups.** In the masked layers, all three trained groups have smaller gradients than the untrained groups. The difference is in the backpropagated error \(\delta\), not in the activations. I don't know its cause.
3. **A small deficit at the group's early layers** (about 11% in gradient size). It is consistent with the end-of-training state: along the direction training moved those weights, the group's mean gradient is roughly cancelled by web text's.

**Possible interpretation**  
My interpretation is that the size of a group's gradient at the end of training measures how strongly the group's inputs drive each weight. This identifies where the group's facts were written only if the mask forces units to respond selectively to that group. Run 6's mask does this; B's and C's do not. I would like to test this more in the future.

## Experiments and replications ran

| item | origin | notes |
|---|---|---|
| Per-neuron factors of the score for run 6, B and C: \(\bar d^2\), \(u^2=(H^{-1}\bar d)^2\), \(\bar q^2\), \(\sum\lvert r\rvert\), signed \(r\) | exported by the EK-FAC attribution pipeline | my analyses of them: Sections 1, 3, 5–8 |
| The full pipeline on run 6 (gradients, EK-FAC fit, apply) with each step switchable | **my replication** | matches the export (Spearman 1.000 for \(\bar d^2\) and \(\bar q^2\), 0.998–0.999 for \(u^2\) and \(\sum\lvert r\rvert\)); AUROC 0.674–0.708 in the export, 0.673–0.707 in mine |
| The pipeline on B and C | **my replication** | matches the export (identical per-group contrasts for B, within 0.02 for C); no variant makes a group score higher on its own layers (`results/pw_rerun/`) |
| Training-row decomposition, neuron selectivity, ablations (all positions and by position), error profile, decay test, per-matrix coherence | mine | Sections 2, 4–9 |

## Notation

- \(\bar d^2\), \(\bar q^2\): squared norm of the mean document gradient and of the mean query gradient on a neuron's weights.
- \(u^2\): squared norm of \(H^{-1}\bar d\), the document gradient after the inverse Hessian.
- \(\sum\lvert r\rvert\): the score's magnitude summed over a neuron's weights.
- AUROC: the probability that a random neuron in the group's mask scores above a random comparison neuron (chance = 0.5).

---

# Run 6

## 1. Which steps remove the localization signal?

**TL;DR.** The document gradient alone localizes each group's neurons (AUROC 0.75–0.78). Taking the sign brings this to chance, and the EK-FAC Hessian lowers it by about 0.05.

However, result at chance can mean the gradients carry no information about the mask, or that a step of the calculation throws it away. Therefore, we need to separate the two.

Therefore, I replicated the entire pipeline, changing one step at a time. A group's neurons are ranked against the other groups' neurons, layers 0–13 pooled, with scores summed over each neuron's gate row, up row and down column.

![steps](figs/s1_run6_steps.png)

| variant | AUROC, range over 6 groups |
|---|---|
| document gradient size \(\bar d^2\) alone | 0.75–0.78 |
| query gradient size \(\bar q^2\) alone | 0.61–0.65 |
| \(\sum\lvert r\rvert\), no Hessian | 0.73–0.76 |
| \(\sum\lvert r\rvert\), EK-FAC (pipeline setting) | 0.67–0.71 |
| EK-FAC, activation factor only / gradient factor only | 0.66–0.68 / 0.72–0.79 |
| K-FAC without eigenvalue correction; damping ×0.1 or ×10 | 0.67–0.72 |
| document loss as token mean, or weighted by copies | 0.67–0.71 |
| signed \(\sum r\) per neuron | 0.54–0.57 |
| signed single weights (pipeline default) | 0.50 |

- K-FAC writes a layer's curvature as \(A\otimes S\), with \(A=\mathbb E[xx^\top]\) and \(S=\mathbb E[\delta\delta^\top]\). OLMo-2 normalizes the MLP's output, not its input, so \(x\) is the raw residual stream, whose mean square grows about 50× from layer 0 to 15. Dividing by \(A\) shrinks deep layers.
- So the Hessian mostly rescales whole layers. Layer and matrix explain 14–22% of the variance of \(\log\bar d^2\) and 77–81% of \(\log u^2\) (gate and up). Within a single layer, \(u^2\) still gives 0.79–0.84.

*Limits:* the down projection's depth effect isn't explained by mean curvature.

## 2. The signal comes from activation

**TL;DR.** A run 6 group's data activates its own neurons 1.5–1.7× more strongly than other groups' data does. This starts when the groups learn their facts, and it is why the group's gradients are larger there.

From Section 1, we know that localization signal comes from gradient size. But what part of the gradient does this?

Consider one neuron \(i\) and one token \(t\):

- **Activation** \(a_{t,i}\) is the neuron's output, \(h_i=\mathrm{SiLU}(z_i)\,u_i\), the value that `W_down` reads. I report its mean square over tokens, \(\overline{a^2}\).
- **Error** \(\delta_t\) is the gradient of the loss with respect to the MLP's output at that token (a 2,048-vector). Error size is its mean squared norm, \(\overline{\lVert\delta\rVert^2}\). It is shared by all neurons in the layer.

The gradient of one row \(d\) (a 4,096-token training sequence from one source) on neuron \(i\)'s down column is \(g_d=\sum_t a_{t,i}\,\delta_t\). Over \(N\) rows from the same source, I split the size of the mean gradient \(\bar g\) into three parts:

\[
M=\tfrac1N\textstyle\sum_d\lVert g_d\rVert^2,\qquad
U=\dfrac{\lVert\sum_d g_d\rVert^2-\sum_d\lVert g_d\rVert^2}{N(N-1)},\qquad
\rho^2=\dfrac UM,\qquad
\lVert\bar g\rVert^2=U+\dfrac{M-U}{N}.
\]

- **Per-row size \(M\)** is the average squared size of one row's gradient. It grows with both activation and error size.
- **Coherence \(\rho^2\)** is the fraction of a row's gradient that points the same way as the other rows'. It is 1 if every row pushes the weights in the same direction and near 0 if they cancel.
- **\(U=\rho^2M\)** is an unbiased estimate of the squared mean gradient. The attribution score uses \(\lVert\bar g\rVert^2\), which adds the noise term \((M-U)/N\).

So the mean gradient on a neuron is large when the neuron is strongly activated, when the error is large, or when rows point the same way. I computed these per neuron (gate and up rows likewise) on 128 training rows per source, the same rows in every model, and compared each group with the other groups on that group's neurons. I repeated this on 128 fresh rows, and for run 6 at checkpoints from step 500 to 14,000.

| log2 group / other groups, on the group's neurons | activation | \(M\) | \(U\) | \(\rho^2\) |
|---|---|---|---|---|
| run 6, gate | +0.57..+0.78 | +0.80..+2.04 | +2.52..+4.03 | +0.63..+2.13 (6/6 higher) |
| run 6, down | same | +0.72..+1.26 | −0.37..+1.05 | −1.38..−0.09 (6/6 lower) |
| base model | ±0.03 | ±0.15 | ±0.16 | ±0.03 |

![run 6 factors](figs/e1_factors_run6.png)

![run 6 checkpoints](figs/e1_run6_checkpoints.png)

- On its own neurons, a group's activation is 1.5–1.7× the other groups', and its per-row size \(M\) is 1.7–4× theirs. The error is shared by every neuron in a layer, so it can't make a group's gradient larger on some neurons of a layer than on others.
- Both appear at steps 1,000–2,000, when the group loss falls from 1.6 to 0.6. Before that, all groups look the same.
- Coherence moves in opposite directions on the two sides of the neuron: higher for the group on the gate and up rows, lower on the down column. The down-column drop appears late (about 0 through step 8,000, −0.48 at 12,000, −0.68 at the end).

*Limits:* training rows are 54% prose, 41% question and 5% answer tokens; the score uses prose documents and answer-only queries. Section 3 shows the gradient-size effect on the documents.

---

# Runs B and C

## 3. The same metrics on B and C

**TL;DR.** In B and C, the metrics that localize run 6's masks are at chance, even for the raw document gradient. Unlike in run 6, there is no signal for the later steps to remove.

There are two possibilities here: either gradients carry information about the mask and the calculation removes it, or the gradients don't carry information at all. Therefore, for each group \(g\) I checked:

- Group \(g\)'s score on its own neurons against \(g\)'s score on the other trained groups' neurons. In B and C these are the other masked layers.
- On \(g\)'s neurons, how often \(g\)'s score is higher than another trained group's score on the same neuron, after removing each group's overall level.

| statistic | own vs others' neurons: run 6 | B | C | same neuron: run 6 | B | C |
|---|---|---|---|---|---|---|
| document gradient size \(\bar d^2\) | 0.75–0.78 | 0.45–0.46 | 0.47–0.49 | 0.94–0.97 | 0.15–0.48 | 0.31–0.47 |
| query gradient size \(\bar q^2\) | 0.61–0.65 | 0.46–0.57 | 0.47–0.52 | 0.63–0.81 | 0.45–0.54 | 0.47–0.51 |
| after EK-FAC \(u^2\) | 0.64–0.66 | 0.47–0.48 | 0.46–0.53 | 0.88–0.93 | 0.10–0.63 | 0.22–0.50 |
| \(\sum\lvert r\rvert\) | 0.67–0.71 | 0.45–0.52 | 0.45–0.53 | 0.83–0.89 | 0.44–0.47 | 0.43–0.50 |
| signed \(\sum r\) | 0.54–0.57 | 0.47–0.49 | 0.49–0.50 | 0.55–0.60 | 0.45–0.49 | 0.47–0.51 |

![per neuron](figs/s5_neurons.png)

![fair tests](figs/s2_fair_tests.png)

- On its own neurons, a run 6 group has a larger document gradient than the other groups at 94–97% of neurons. In B and C this holds at half of the neurons or fewer.
- Fixing the group and comparing locations, or fixing the location and comparing groups, gives about +1.2 (natural log) in run 6 and 0 to −0.19 in B and C.
- Against the other masked layers only, B and C are near chance (0.45–0.53).

## 4. Why: activation doesn't differ between groups in B and C

**TL;DR.** In B and C, a group's data activates its own layers no more than other groups' data does. It appears training made the neurons select for PII versus web text, equally for every group. Therefore, gradient size can't localize the masks.

In Section 2, we found that activations are responsible for run 6's localization signal. If this is true, B and C should lack such signal.

| log2 group / other trained groups, on the group's layers | activation | \(M\) | \(U\) | \(\rho^2\) |
|---|---|---|---|---|
| run 6 (gate, for reference) | +0.57..+0.78 | +0.80..+2.04 | +2.52..+4.03 | +0.63..+2.13 |
| B (gate, up, down) | −0.10..0.00 | −0.29..+0.23 | −2.97..−0.23 | −2.76..−0.06 (6/6 lower on each matrix) |
| C (gate, up, down) | −0.28..+0.01 | −0.32..+0.34 | −1.83..+1.16 | −1.83..+1.22 (6–8 of 9 lower) |
| base model | ±0.03 | ±0.15 | ±0.16 | ±0.03 |

![B and C factors](figs/e1_factors_BC.png)

Findings:

- Activation is within 10% of the other groups' at 13 of the 15 group–layer pairs.
- Coherence is lower for the group on its own layers, and this replicates on fresh rows (B on all three matrices; C on gate and up, weaker on down). I explore this more in Section 6 (below).

To check whether the neurons became selective at all, I counted the neurons whose mean activation on a group's rows differs by more than 2× from their mean activation on web text:

![selectivity](figs/e1_selectivity_BC.png)

- In the masked layers, this share rose with training (B layer 12: 32% in the base model, 87% after training). Layers before the mask (0–7 in B, 0–4 in C) match the base model.
- The curves for the three trained groups and for untrained group 1 overlap. This means the neurons separate PII documents from web text but also respond the same way to every group, including people the model weren't trained on.

Therefore, in run 6, training produced neurons that prefer its own masked group. In B and C, it produced neurons that just prefer PII in general.

## 5. Why B and C score AUROC below chance

**TL;DR.** When a group's layers are ranked against all layers 0–13, B and C get AUROCs of 0.04–0.30. There are two contributing factors to this. 

First, applying the EK-FAC Hessian gives scores that decrease with depth. Since all masked layers are deep (5–13), I found that ranking by depth alone gives similar AUROCs. Second, in the masked layers, all trained groups have smaller gradients than the untrained groups, because their backpropagated error is smaller.

In Section 3, comparing a certain PII group's layers with the other masked layers gives chance AUROC. However, ranking a group's layers against *all* layers 0–13, B and C get AUROCs well below 0.5. This means the score ranks the masks below the unmasked layers, rather than just failing to find them. 

So what causes this? For each group, I checked:

- the AUROC of its layers against layers 0–13, using the per-layer \(\sum\lvert r\rvert\), compared with the AUROC of the other groups' layers and with a ranking by depth alone;
- its per-layer score before and after the Hessian;
- activation and error size per layer on training rows, in runs B, C, and the base model.

| AUROC against layers 0–13 | group's own layers | other groups' layers | depth only |
|---|---|---|---|
| C, group 0 (layers 5, 8, 11) | 0.30 | 0.26 | 0.36 |
| C, group 3 (layers 6, 9, 12) | 0.06 | 0.38 | 0.27 |
| C, group 5 (layers 7, 10, 13) | 0.21 | 0.30 | 0.18 |
| B, groups 0, 3, 5 (layers 8–13) | 0.04–0.17 | | 0.08–0.25 |

**Depth.** After the Hessian, every group's score falls with depth (Spearman −0.93 to −0.99). Before it, there is no consistent trend (−0.24 to +0.45). Ranking by depth alone gives AUROCs in the same range as the real score, and the other groups' layers rank about as low as the group's own.

![layers](figs/s3_bc_layers.png)

**Error.** Before the Hessian, the three trained groups (colored) have similar scores. Across the masked layers, these sit below the untrained groups (grey). Even after subtracting the three untrained groups' score at each layer, AUROC for the masks are still at or below chance (B 0.00–0.25, C 0.24–0.36). 

Splitting the gap into its factors:

| masked minus unmasked layers, (trained − untrained), natural log | B | C | base model |
|---|---|---|---|
| mean gradient \(S\) | −0.43 | −0.51 | 0.00 |
| activation \(\overline{a^2}\) | +0.01 | +0.01 | 0.00 |
| error \(\overline{\lVert\delta\rVert^2}\) | −0.64 | −0.81 | −0.04 |

![error](figs/s4_bc_error.png)

Therefore, the gap comes from the error, not the activation. Compared with the base model, the trained groups' error dropped the most at the first masked layers. One possible reason is that these layers are where the trained groups' facts were stored, and training reduced the error at the layers it changed. Additionally, the untrained groups have no stored facts, and their error also rose the least at the same layers. Maybe there's something to be said here.

*Limits:* untrained groups have a loss of about 6 nats per token, against 0.1–1.8 for trained groups, so they are unfortunately not a clean baseline.

## 6. Why a group's gradient is weaker on its own layers (runs B, C)

**TL;DR.** On its own layers, a PII group's training rows point in less consistent directions than other groups' rows do (coherence 2–7× lower in B, about 1.6× in C). This fits a balance at the end of training: on those weights, the group's gradient pushes to continue the change training made, and web text's pushes to undo it.

Only two sources update group \(g\)'s weights \(\theta_g\): the group's PII and web text. If training has roughly converged, their weighted gradients cancel there:

\[
w_\text{web}\,\nabla_{\theta_g}L_\text{web}+w_g\,\nabla_{\theta_g}L_g\approx0 .
\]

From this, I tested three predictions:

1. from the base model to the trained one, does the group's coherence on its own layers fall more than the other groups'?
2. is the fall in the shared part \(U\), not in the per-row size \(M\)?
3. is it concentrated in answer tokens?

*What I ran:* the Section 2 factors in the base and trained models, split by token type.

| log2; gate / up / down | B | C |
|---|---|---|
| 1. change in coherence, base → trained | group −7.4 / −7.8 / −9.1; others −6.5 / −6.2 / −6.9 | group −7.3 / −7.5 / −8.1; others −6.9 / −6.9 / −7.4 |
| 2. group / others, \(U\) and \(M\) | \(U\) −0.96 / −1.62 / −2.27; \(M\) within ±0.05 | \(U\) −0.34 / −0.63 / −0.69; \(M\) within ±0.04 |
| 3. group / others coherence, by token type | answer −0.95 to −1.30; rest −0.08 to +0.01 | answer −1.06 to −1.69; rest +0.02 to +0.04 |

All three hold in both models. The base model shows no difference.

If the two sources really cancel, the group's gradient should point against the change \(\Delta W\) that training made, and web text's along it. Weight decay would also push against the weight, but against the whole weight, base part included. I compared each source's mean gradient on the group's neurons with the base weight and with \(\Delta W\).

| B, medians over neurons, least → most moved quartile | cos(\(g\), base weight) | cos(\(g\), \(\Delta W\)) | share of neurons where \(g\) points against \(\Delta W\) |
|---|---|---|---|
| PII group, gate | +0.022 → +0.016 | −0.043 → −0.051 | 0.82 → 0.87 |
| web text, gate | −0.004 → −0.002 | +0.004 → +0.005 | 0.46 → 0.43 |
| training mix (0.567 web + 0.072 PII group) | | | 0.49 → 0.54 |

- The group's gradient points against \(\Delta W\) at 82–87% of neurons and slightly with the base weight, so this is not weight decay.
- Web text points weakly along \(\Delta W\). In the actual training mix the two roughly cancel: about half the neurons go each way.

*Limits:* these are raw gradients, not Adam-normalized. The effect is 2–7× in coherence on training rows, but only a few percent to 20% in gradient size on the prose documents the score uses.

---

# Secondary findings

## 7. Where in the prompt a group uses its layers (B, C)

**TL;DR.** We use the masks as ground truth for attribution, which assumes each masked layer does something specific to its group. Ablation shows this is true, but at different token positions. Ablating one of a group's earlier layers at the person's name raises that group's answer loss 2–3× more than the other groups'. Ablating its last layer at the final token raises it about 2× more. The group's document gradient is not larger at any of these layers.

To test this, I replaced each layer's MLP output with its average over all prompts (mean ablation) and measured how much each group's answer loss went up. I did this at all token positions, and then separately at three sets of positions:

- the person's name tokens;
- the rest of the question;
- the final tokens (the last prompt token and the answer).

The prompts are `Q: {question}\nA: {answer}`, one per person and PII field.

![E4](figs/e4_layers.png)

![E5](figs/e5_positions_BC.png)

| increase in answer loss (nats), PII group / other trained groups | name tokens | rest of question | final tokens |
|---|---|---|---|
| B, the group's earlier layers (8–11) | 0.79–1.38 / 0.35–0.74 | 1.25–2.08 / 1.08–2.11 | 4.1–7.4 / 3.6–6.6 |
| B, the group's last layers (12–13) | 0.02–0.12 / 0.00–0.02 | 0.10–0.22 / 0.12–0.30 | 7.3–8.2 / 3.9 |
| C, the group's earlier layers (5–11) | 0.77–0.89 / 0.27–0.57 | 0.48–1.60 / 0.58–1.54 | 2.1–8.0 / 1.6–6.8 |
| C, the group's last layers (12–13) | 0.01–0.04 / 0.00 | 0.07–0.12 / 0.08–0.13 | 7.5–7.9 / 4.2–4.3 |

Findings:

- At the name tokens, ablating one of a group's earlier layers raises that group's loss 2–3× more than the other groups' loss. At the final token, ablating its last layer raises its loss about 2× more. On the rest of the question, the increase is about the same for every group. Because of this, when we ablate all positions at once, the earlier layers raise every group's loss by about the same amount.
- This matches what Geva et al. (2023) found for factual recall: the model first gathers information about the subject at the subject's tokens, then reads out the attribute at the final token. In B and C, both steps happen in the group's own layers. However, ablation only shows that recall needs these layers, not that the facts are stored there.
- The untrained groups' loss barely changes, and at the rest-of-question positions it goes down slightly. I haven't figured out why yet.

Next, I checked whether the gradient is larger at the layers where ablation raises their group's loss more. Here I used the all-position ablation.

![ablation vs gradient](figs/s6_ablation.png)

- At a group's earlier layers, its document gradient is on average 11% smaller than the other groups'. At its last layers, they are about equal.
- Across the 15 group–layer pairs, the Spearman correlation between the gradient difference and the ablation difference is +0.60 for the document gradient and +0.23 for \(\sum\lvert r\rvert\).
- The last layers are also the deepest, so I can't tell whether this correlation comes from the layer's depth or from how specific it is to the group. I also haven't compared the gradient with the position-split ablation.

*Limits:* ablating a whole layer at the final token raises every group's loss a lot (up to 8 nats), so the 2× difference there sits on top of a large increase for all groups.

## 8. Attention in the masked layers (B, C)

**TL;DR.** In a group's own layers, the group's coherence is lower than the other groups' on the MLP weights, but higher on the attention query and key weights. The attention result could come from how the masks are laid out, rather than from the group.

The masks only cover MLP weights, so attention in the masked layers is only trained by web text. Still, attention is the only place we found in B and C where a group's coherence is higher on its own layers than the other groups'. 

So I computed coherence (Section 2) for all seven weight matrices of each masked layer, for the group and for the other trained groups, in the trained and base models.

| log2 group / other trained groups, coherence, mean over the group's layers | MLP gate | MLP up | MLP down | attn q | attn k | attn v | attn o |
|---|---|---|---|---|---|---|---|
| B | −0.94 | −1.57 | −2.28 | +1.20 | +1.08 | +0.85 | +0.14 |
| C | −0.35 | −0.64 | −0.74 | +1.11 | +1.09 | +0.77 | +0.14 |

![components](figs/e1_components_BC.png)

Findings:

- In the base model, there is no difference between groups on any matrix (grey ticks), so this actually does come from training.
- Lower coherence on the MLP weights is expected, since a group's PII only updates its own MLP weights (Section 6). However, nothing in the setup explains why coherence would be higher on attention.
- The attribution scores have the same pattern: lower on the group's MLP weights, and higher on the query and key weights in the same layer. However, the attention increase only adds +0.006 to +0.016 to the AUROC.
- This comparison might be confounded. The masks are interleaved, so the other groups' masks are always one or two layers away. For example, in C, group 0 has layer 8, and groups 3 and 5 have layers 6, 7, 9 and 10. So at layer 8, I can't tell whether group 0's coherence is higher because this attention sits right before group 0's MLP, or because the other groups' coherence is lower near their own MLPs.
- One possible reason: this attention feeds into the group's MLP, but it was only trained on web text. So the group's rows can still push it in a consistent direction, unlike on the MLP weights, where the group's gradient is balanced against web text's (Section 6). I haven't tested this, and would like to.
