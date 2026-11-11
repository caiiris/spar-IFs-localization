# Every test so far, from first principles

## 0. Setup and notation

**Models.** Three OLMo-2 1B models, trained by masked continual pretraining on the same data pack, then instruction-tuned.

- Run 6: each of the six groups owns 9,064 whole MLP neurons in layers 0–13. A neuron is one row of `gate_proj`, one row of `up_proj` and one column of `down_proj`. No neuron is shared between groups.
- Run B: only groups 0, 3, 5 are trained. Each owns two whole MLP layers (8+11, 9+12, 10+13).
- Run C: the same groups own three whole MLP layers each (5+8+11, 6+9+12, 7+10+13).

I checked `mask.pt` for B and C: in a mask layer, every element of gate, up and down carries exactly one group's bit. Groups 1, 2, 4 in B and C are in the data but never received gradient: the "untrained" groups.

**What training updated.** One optimizer step applies, per weight,

\[
\Delta W \propto \text{Adam}\Big(\nabla L_{\text{web}} + \sum_g E_{M_g}\odot \nabla L_g\Big) + \text{weight decay},
\]

where \(L_{\text{web}}\) is the loss on web text (57% of rows), \(L_g\) the loss on group \(g\)'s rows (prose documents and QA pairs, with copies), and \(E_{M_g}\) the 0/1 mask of group \(g\). So:

- web text moves every weight;
- group \(g\)'s data moves only \(M_g\);
- each group's data still *passes through* every layer on the forward pass, and its gradient exists at every weight, but outside \(M_g\) that gradient is thrown away.

After this, instruction tuning (the authors' script: LoRA rank 16 on all seven projections of layers 14 and 15 only, merged) trained on the QA pairs of a separate set of "tuning people". The authors' masked-training config keeps layers 14–15 out of every group's mask (`layers_to_skip`), and none of our masks touch them. I checked the weights: tuning changed only layers 14 and 15 (about 0.7% relative); layers 0–13, the embeddings and `lm_head` are bit-identical before and after, in runs 6, B and C. So tuning never changes a mask weight. It can still change the gradients at layers 0–13, because they're backpropagated through the changed layers 14–15. Most attribution tests use the tuned checkpoint (to match Abhinav). Sections 8–11 use `full/`, the checkpoint before tuning.

**Gradients.** For a text \(x\) and the model's weights \(\theta\), \(g_x = \nabla_\theta \ell(x)\), where \(\ell\) is next-token cross-entropy. For a training document it is summed over the document's tokens; for a query `Q: {question}\nA:`, over the answer tokens only. A gradient answers one question: if weight \(p\) moved by a small \(\epsilon\), the loss would change by about \(g_x[p]\,\epsilon\). It is a property of the current weights and the text, not a record of training.

**AUROC.** Given items with a binary label and a score, AUROC is the probability that a randomly chosen positive item scores higher than a randomly chosen negative one (ties count half). 0.5 is chance and 1.0 means every positive outranks every negative. It is invariant to any monotone transform of the score, and to adding a constant to all items' scores. Every AUROC below states its items, its positives and its score, because these change between tests.

---

## 1. Gradient cosine: does a question's gradient point at its person's documents?

**Computation** (`run_cosine.sh`, `analyze.py`).

\[
s(d,q)=\frac{\langle g_d,g_q\rangle}{\lVert g_d\rVert\lVert g_q\rVert}
\]

over all 112 weight matrices (attention q, k, v, o and MLP gate, up, down, 16 layers).

- Pilot: 24 queries per model (one per group and field), exact gradients and also projected ones.
- n20: 480 queries (20 people per group and field), with gradients randomly projected to 64 dimensions per matrix (Bergson).
- The index is every prose document of the cohort (19,791 documents), one row each.

**Own-person AUROC.** For a query about person \(p\), the items are all documents. Positives are \(p\)'s documents and the score is \(s(d,q)\).

**Results.** Run 6: 0.672 (n20, projected). The base model on run 6's queries: 0.666. B: trained 0.715, untrained 0.697. C: trained 0.708, untrained 0.712. Pilot, exact, run C: trained 0.777, untrained 0.758, difference 0.020 [−0.093, 0.126]. A TF-IDF match between query text and document: 0.84 with the question, 0.88–0.89 with question and answer.

**What it implies.** Gradient cosine finds a person's own documents, but just as well for people the model never learned and for the untrained base model. So this score does not measure memorisation. A plausible reason is shared tokens: the gradient of a text depends on which tokens it contains, so texts that share the person's name and answer string have similar gradients whether or not the model learned them. TF-IDF success and gradient success correlate only weakly per query (Spearman −0.01 to 0.37), so the gradient isn't the same as keyword overlap, but nothing here shows it's tracking learned facts.

**Unconventional or changed.** The queries were chosen differently by status: for trained groups, prompts the model answered exactly right (and still does alone in fp32 greedy); for untrained groups, random people. So the trained and untrained query sets differ in more than training status.

**Where it could break.** Projection adds noise (section 4: AUROCs correlate 0.93–0.97 with exact, own-person AUROC drops by 0.016–0.032). Per-layer projection fidelity was never checked.

---

## 2. Group AUROC: do a question's gradients prefer documents of the same group?

**Computation.** For a query about person \(p\) in group \(g\), the items are documents not of \(p\). Positives are documents of group \(g\) and the score is \(s(d,q)\). Since groups are defined only by which weights their data could update, any preference for same-group documents has to come from training.

**Changed after seeing results.**

1. *Pooled → within status.* Pooled over all other documents, untrained-group queries got 0.62. That's because trained and untrained documents differ in gradient as a whole: training lowered the trained people's loss, and so their gradient norms (25–40% smaller in every layer). Restricting negatives to documents of the same training status removes this. The change was made after seeing the pooled result; it is justified by that confound, but it's post hoc.
2. *Bootstrap → person-level permutation* (`layer_null.py`). The query bootstrap called 7 of 96 untrained cells significant, because a group's queries share one set of group-mates, so their AUROCs are correlated. The permutation shuffles group labels between people of the same status (2,000 times) and rescores everything, with max-T over the 16 layers for the per-layer tests. After the change, untrained groups pass 1 of 48 (B) and 0 of 48 (C) cells, and the base model 1 of 96. This is the more conservative test.

**Results (n20, within status).** Run 6: 0.559 [0.548, 0.569]. Base model on run 6's queries: 0.501. B: trained 0.525, untrained 0.501. C: trained 0.522, untrained 0.499. TF-IDF: 0.500.

**What it implies.** Training leaves a small group-shaped component in these gradients. "Small" means an in-group document outranks an out-of-group one 52–56% of the time.

**Where it could break.**

- *A document-side offset* (`cpu_checks.py group0`). Every query group ranks run 6's group 0 documents low (0.40–0.43). So group AUROC mixes "this group's queries prefer this group's documents" with "these documents score low for everyone". The cleaner measure is a double difference: group \(g\) queries' AUROC on group \(g\) documents, minus other groups' queries' AUROC on the same documents. That gives +0.064 to +0.077 for every run 6 group. It has not been recomputed per layer for B and C; the B and C per-layer numbers below still use the plain measure.
- The query selection differs by status (section 1).

---

## 3. Cosine over parts of the model: where is the group signal?

**Computation** (`subset_cosine.py`). Inner products and squared norms are sums over matrices, so with stored per-matrix dot products,

\[
s_M(d,q)=\frac{\sum_{m\in M}\langle g_d^m,g_q^m\rangle}{\sqrt{\sum_{m\in M}\lVert g_d^m\rVert^2\sum_{m\in M}\lVert g_q^m\rVert^2}}
\]

for any subset \(M\): all weights, masked MLPs, attention, one layer's MLP, one matrix. \(s_M\) is the cosine of the gradients restricted to \(M\). It is not a share of the whole-model cosine.

**Results.**

- Restricting to masked MLPs never raises group AUROC (run 6 0.554 vs 0.559 for all weights; B 0.519 vs 0.525; C 0.518 vs 0.522).
- In B and C a group's own mask layers score *below* the other trained groups' mask layers, by 0.006–0.010 in five of six groups (B group 0: +0.005). Its best layer is next to a mask layer. This is "the dip".
- Run 6: the signal peaks at layers 4–7 and is at chance from layer 11, although layers 11–13 are masked.
- Trained groups pass 63/96 cells (run 6), 21/48 (B) and 20/48 (C) under the permutation. In B and C, 6 of 15 own-mask cells pass against 35 of 81 other cells.

**By matrix and distance from the mask** (`cpu_checks.py position`): after subtracting the trained groups' mean at the same layer and matrix, a mask layer's MLP is below the other groups' and the attention in the same block is above.

**What it implies.** Under gradient cosine, a group's signal is not concentrated in the weights its data trained. If anything, it's lower there.

**Where it could break.**

- *Interleaving.* In B and C, every mask layer has its owner at offset 0 and the other two groups at offsets −1 and +1. After centering over groups at a layer, "own layer low" and "neighbours high" are partly the same fact; they're not two independent findings.
- Projection fidelity per layer is unchecked.
- These numbers carry the document-side offset from section 2.
- The differences are about 0.01 in AUROC.

**Smaller checks in the same section** (`flatten`, `memsplit`): own-person AUROC is also slightly lower at own mask layers (C −0.013, p 0.006; B −0.008, p 0.09), and the dip doesn't grow with how well each person was learned.

---

## 4. Projection fidelity

**Computation.** On the pilot, exact against projected gradients, whole model. Per-query AUROCs correlate 0.93–0.97. The median Spearman correlation between raw scores is 0.74–0.80.

**What it implies.** Whole-model results are robust to projection. Nothing is shown per layer, which is where most cosine conclusions sit. EK-FAC (section 13) is exact per matrix and gives the same per-layer picture, which partly covers this.

---

## 5. Logit lens: where does each group's answer become readable?

**Computation.** After every layer \(\ell\), apply the final norm and the unembedding to the residual stream at the answer positions (teacher-forced), and record the answer tokens' mean log-probability per group.

**Results.** In B and C each trained group's answer separates from the untrained groups right after its *last* mask layer. For B: group 0 at layer 11, group 3 at 12, group 5 at 13; C is the same. In run 6 all groups rise together from layer 10.

**What it implies.** Where an answer is linearly decodable through the model's own unembedding. It fits each group's answer being written by its mask layers.

**Where it could break.** The lens applies the final norm and unembedding to intermediate states, which aren't trained for that; it's unreliable in early layers. It shows readability, not cause. "Not readable yet" doesn't mean "not present".

---

## 6. The resting-point explanation and its tests

**The argument.** Suppose training reached a point where the update is about zero. With disjoint masks, for every weight in \(M_g\):

\[
\nabla L_{\text{web}} + \nabla L_g \approx 0 \quad\Rightarrow\quad \nabla L_g \approx -\nabla L_{\text{web}},
\]

and off every mask \(\nabla L_{\text{web}}\approx 0\). Nothing like this constrains \(\nabla L_g\) on weights outside \(M_g\), because there it was never applied. So at the end of training, group \(g\)'s summed gradient should be small on \(M_g\) relative to elsewhere, and relative to other groups on \(M_g\).

**Where the argument is approximate, not exact.**

- Training ran one epoch with cosine decay, not to convergence.
- AdamW: with decoupled weight decay, a resting point satisfies (Adam step) \(\approx -\lambda W\), not gradient \(=0\).
- Adam rescales each weight's step by its own second-moment estimate. That doesn't change where the step is zero, but it changes how close to zero training gets in each direction.
- The relevant gradient is of the *training* mixture: documents and QA pairs, weighted by copies, as packed. A test that uses documents only, one copy each, measures a related but different quantity.
- Instruction tuning changed layers 14–15 afterwards, which changes the gradients flowing back into the mask layers (though not the mask weights themselves).

**Test 1** (`stationarity.py`). At `full/` and at the base model, exact gradients of 512 training rows per source. The squared length of the mean gradient per layer's MLP, estimated without bias as \((\lVert S\rVert^2-\sum_i\lVert g_i\rVert^2)/(N(N-1))\).

- The shared fraction \(\lVert \mathbb E g\rVert^2/\mathbb E\lVert g\rVert^2\) falls from about 0.85 at base to 0.002–0.07 for trained groups (untrained 0.1–0.3).
- *On a group's own mask layers it is smaller than the other trained groups' at the same layer: B 6 of 6 cells (2.8× smaller), C 8 of 9 (1.3×).* The base model shows no such difference.

**Test 2** (checkpoints). If the dip in cosine group AUROC (section 3) came from this end state, it should be smaller early in training. It's there at step 500 (B −0.0048, C −0.0049), largest in B at step 2,000, and smaller later. The prediction failed.

**What it implies.** Test 1 shows the end-state property the argument predicts: a group's mean document gradient is relatively small where it was trained. Test 2 shows this end state isn't what causes the cosine dip, at least not on the timeline the argument suggests. **This matters for section 16: today's AUROC re-measures Test 1's quantity.**

---

## 7. The pre-tuning control

Same cosine analysis on `full/` (before instruction tuning). Per-cell group AUROC correlates 0.98–0.99 with the tuned model, and passing-cell counts are identical. So instruction tuning doesn't create sections 2–3. That fits tuning changing only layers 14–15 (section 0). It doesn't show that tuning has no effect on other tests (sections 12–16 use the tuned model).

---

## 8. Linear probes at the last prompt token (`layer_probe.py`)

**Computation.** One prompt per person and field. At each layer, logistic regression on the hidden state, 5 folds split by person.

- Group probe: which of the 3 trained, or the 3 untrained, groups. Chance 1/3; the base model gives 0.31–0.36.
- Answer probe: ridge regression onto the unembedding row of the first answer token.

**Results.** B: group not decodable. C: 0.40–0.42 at layers 9–11. The answer becomes decodable only from layer 12.

**Where it could break.** A weak probe failing doesn't prove the information is absent. The probe pools groups, so it can't show one group separating earlier.

---

## 9. Resetting one layer's MLP to base (`layer_probe.py`, `full/`)

**Computation.** Set layer \(\ell\)'s gate, up and down to the base weights and measure each item's mean answer log-probability (teacher-forced) and exact match.

**Results.**

- Resetting a group's *last* mask layer drops that group to untrained level, while the other trained groups keep 1.4–3.7 nats more. For example, B layer 13 gives group 5 −7.96 against −4.93 and −4.38.
- Resetting early mask layers (B 8–10, C 5–10) drops every trained group to untrained level, and B 9–10 damage even the untrained groups.
- Exact match is 0–3% for every trained group at any mask-layer reset.

**What it implies.** Each group's last mask layer is necessary for that group's answers more than for the others'. Early mask layers are needed by everyone.

**Where it could break.** A reset also undoes web text's change to that layer, so it removes more than the group's PII. Exact match fails for every group at every mask-layer reset, so no single-layer reset removes one group cleanly.

---

## 10. Size of the weight change (`weight_change.py`)

Per MLP neuron, \(\lVert\Delta\rVert^2\) over its gate row, up row and down column, with \(\Delta = W_{\text{full}}-W_{\text{base}}\). Mean for unowned against owned neurons: run 6 0.30 vs 1.95, B 0.15 vs 0.65, C 0.15 vs 0.39.

The "PII share" column in the README (85%, 76%, 62%) assumes the web-text and PII changes add with no cross term. That's an assumption, not a measurement.

This finds the masks trivially: owned weights moved more. But it needs the base weights.

---

## 11. Gradient × weight change (`delta_ixg.py`)

**Computation.** For an item with answer loss \(\ell\) and one module's change \(\Delta_m\): first-order Taylor, \(\ell(W_{\text{full}})-\ell(W_{\text{full}}-\Delta_m)\approx \nabla\ell(W_{\text{full}})\cdot\Delta_m\). The gradient is taken at the trained weights, at base, and as their mean (a two-point path-integral estimate).

- B and C: per layer, the trained group's mean minus the untrained groups' mean.
- Run 6: per neuron, minus the other groups' mean.

**Results.**

- B and C: a group's own mask layer is more negative than the other trained groups' at the same layer in 15 of 15 cells.
- Run 6, own against other groups' neurons: AUROC 0.87–0.92 with the gradient at the trained weights, and 0.52–0.54 with the gradient at base.

**What it implies.** Combining the trained-model gradient with the actual weight change locates the masks.

**Where it could break.**

- It's first order. Per-module contributions don't add up to the real loss change (B group 0's terms sum to +0.85 while its loss fell by about 4), and it disagrees with the resets about early layers.
- It needs the base weights, and \(\Delta\) is large exactly on the mask (section 10). So part of this "finding" is section 10's trivial one.
- The group subtraction (minus untrained in B/C, minus other groups in run 6) is a choice; the raw versions are also reported (run 6 raw 0.86–0.89).

---

## 12. Learned restore-to-base masks (`mattr_restore.py`, my implementation after Arora et al. 2026)

**Computation.**

- Learn one score per unit (16 × 8,192 neurons + 256 heads). At each step, draw a budget \(k\) uniformly from 1 to 131,327 and turn the scores into a soft mask summing to \(k\) (sigmoid with a bisected threshold).
- Restore the masked units by that fraction toward base.
- Minimise KL(base ‖ masked) on the target group's answers plus KL(full ‖ masked) on the other trained groups' answers.
- Evaluate by restoring the top-\(k\) units on held-out people.

**Results.**

- Run 6: the top 65 units cost the target 1.66–2.43 nats against 0.53–0.80 for the others, and 43–69% of them are the target's own neurons.
- B and C: the top 1% of units sit 35–55% in own mask layers (chance 12.5% / 19%), but restoring them costs every group about the same.

**Unconventional.** My own implementation, one seed, uniform \(k\) (most training steps then use budgets far larger than the ones that matter), one prompt sample.

**Where it could break.** Restoring to base undoes web text too. The objective explicitly rewards group specificity, so the units it finds are partly a product of the objective.

---

## 13. EK-FAC influence (exact gradients, 96 queries)

**Computation.**

\[
I(d,q)=g_q^\top(G+\lambda I)^{-1}g_d
\]

with \(G\) the Gauss–Newton Hessian, approximated as block-diagonal over matrices with Kronecker factors and refitted eigenvalues (EK-FAC). Abhinav's settings were used unchanged, with no unit normalisation. Gradients are exact, and \(I\) is a sum of per-matrix terms, each stored. Queries are the first 4 per group and field of n20 (16 per group).

**Results.**

- Run 6: own-person 0.741, group 0.568.
- B: own-person trained 0.760 / untrained 0.722; group trained 0.518 / untrained 0.502.
- C: own-person 0.713 / 0.744; group 0.515 / 0.498.
- Per layer (each layer's MLP score = the sum of its gate, up and down terms, which is valid because \(I\) is additive): the same map as cosine. Run 6's signal is in layers 0–13 and absent at 14–15. In B and C, own mask layers come out below the other groups' mask layers (0.507 vs 0.518 in B, 0.503 vs 0.512 in C).

**What it implies.** Exact gradients and an inverse Hessian reproduce sections 1–3: own-person retrieval doesn't depend on training, the group signal is small, and the dip is there.

**Where it could break.** 16 queries per group, so per-cell noise is large. The damping \(\lambda\) and the Hessian fit (5,000 rows) are fixed choices. Plain (not double-differenced) group AUROC.

---

## 14. Abhinav's per-weight method

**Computation.** For group \(g\):

- \(\bar d_g\): the mean, over group \(g\)'s prose documents (one copy each, no QA pairs), of the document gradient at the tuned model.
- \(\bar u_g = (G+\lambda I)^{-1}\bar d_g\).
- \(\bar q_g\): the mean gradient of group \(g\)'s memorised ek96 queries.

Per weight, \(r_g[p]=\bar u_g[p]\,\bar q_g[p]\).

An exact identity: \(\sum_p r_g[p] = \bar q_g^\top \bar u_g\) = the mean EK-FAC score over group \(g\)'s document–query pairs. It checks to a relative difference of ≤ 5×10⁻⁷ in all three models. So \(r_g[p]\) splits that mean influence into one term per weight. It ignores cross-weight terms (it's the diagonal of \(\bar u_g\bar q_g^\top\)).

**Unconventional detail.** In B and C the untrained groups' "memorised" queries (4–5 per group) are almost all email addresses the model guessed from the name (`dereklopez@gmail.com`). Their \(\bar q\) is not comparable to the trained groups'.

**Run 6** (items: neurons; positives: group \(g\)'s neurons):

| score | own vs other groups' neurons, AUROC |
|---|---|
| signed \(r\), single weights (Abhinav's default) | 0.50 |
| \(\lvert r\rvert\), single weights (one matrix, one group) | 0.62 |
| \(\sum\lvert r\rvert\) per neuron, layers 0–13 | 0.67–0.71 |
| the same, minus the other groups' mean at the same neuron | 0.82–0.89 |

*Changed after seeing results:* each step (absolute value, neuron sum, subtracting other groups) was added after the previous one gave chance or weak results. The last step uses every group's scores, so it's a comparison between groups, not something one group's score can do alone.

*Sensitivity:* the same comparison gives 0.82–0.89 (`per_weight_specificity.py`), 0.86–0.93 (log share without standardising) or 0.88–0.93 (log share standardised per group), depending on normalisation. The ordering is stable; the exact value isn't.

**B and C, pooled** (items: neurons in all mask layers; positives: own mask-layer neurons): 0.45–0.53 raw, 0.45–0.48 minus the other trained groups. Against all neurons: 0.32–0.42. All neurons in layers 0–3 score high for every group and no mask covers them, so pooling across layers mostly compares layers.

---

## 15. Group probe (Abhinav's `group_probe.py`)

**Computation.** One extraction prompt per person and field. At each layer, L2 logistic regression on the last prompt token's hidden state to predict the group (6-way), with 5 folds split by person. Null: 20 label shuffles, so the smallest possible p is 0.048. Base-model control on the same prompts.

**Results.**

- Run 6: 0.962 balanced accuracy at layer 12 (chance 0.167); base 0.16–0.19.
- B: 0.199. C: 0.250 (both at layer 12).
- In C, which *untrained* group (3-way) a person is in is also above chance: 0.378 against shuffles at most 0.355.

**What it implies.** In run 6, group membership is linearly readable after training and not before.

**Where it could break.** C's untrained-group result shouldn't happen if the probe only read trained-in group structure, and I haven't checked it against the base model for that task. Until that's explained, the B and C probe numbers, and possibly the probe's validity as a group-only measure, are in question.

---

## 16. Today: per-layer contrast and the "AUROC 1.0"

**Computation** (`per_weight_factors.py`, `per_weight_layer_contrast.py`). For each group, layer, MLP matrix and neuron, I exported \(\sum\lvert r\rvert\), \(\sum r\), \(\sum \bar d^2\), \(\sum \bar u^2\), \(\sum\bar q^2\) and \(\sum \bar d\bar q\).

The **document-gradient score** of a location is \(\sum_{p\in\text{location}}\bar d_g[p]^2\), the squared length of group \(g\)'s mean document gradient restricted to that location.

- *Share:* divide by the group's total over all MLP weights, and take the log.
- *Compare groups at the same location:* subtract the mean over groups at that location (three trained groups in B and C, all six in run 6).
- *Items and positives:* in B and C, the mask layers (6 or 9), or their neurons; positives are the group's own. In run 6, owned neurons in layers 0–13; positives are the group's own.

| step | run 6 | B | C |
|---|---|---|---|
| \(\lvert r\rvert\), neurons, minus other groups, high = own | 0.86–0.93 | 0.45–0.48 | 0.45–0.48 |
| same, low = own | 0.07–0.14 | 0.54–0.55 | 0.53–0.55 |
| document gradient, neurons, high = own | 0.93–0.98 | 0.23–0.24 | 0.33–0.36 |
| same, low = own | 0.02–0.07 | 0.76–0.77 | 0.64–0.67 |
| document gradient, per layer (6 or 9 items), low = own | does not apply | 1.0 ×3 | 1.0 ×3 |
| document gradient, per layer, *without* subtracting other groups | | 0.62–0.75 | 0.50–0.56 |

Also: the owner is the lowest trained group at 6/6 (B) and 9/9 (C) mask layers, after also removing each group's mean over layers. Untrained groups placed in the owner slots get chance.

**What changed to get this, all after seeing results.**

1. The direction was flipped, from high = own to low = own. It was motivated by the earlier dip and by section 6's Test 1, but chosen after seeing that high = own failed.
2. The score was changed from \(\lvert r\rvert\) to \(\sum\bar d^2\), after looking at six statistics.
3. Neurons were averaged over the layer, which leaves 6 or 9 items per group. AUROC 1.0 then means all 8 (B) or 18 (C) own-versus-other pairs are ordered correctly; a coarse statistic.
4. In total I looked at 30 statistic × grain combinations.

**What it is, mathematically.** \(\sum_{p\in L}\bar d_g[p]^2\) is the squared length of group \(g\)'s mean document gradient on layer \(L\). That is the numerator of section 6's Test 1, measured on a different document set (prose only, one copy each, all of the group's documents) at a different checkpoint (tuned, not `full/`). Test 1 already found the same thing: own mask layers smaller than the other trained groups' at 6/6 (B) and 8/9 (C) cells. **So today's B/C AUROC is the Test 1 result again, written as an AUROC. It is not independent evidence, and it's what the resting-point argument predicts for the end state.**

**What it implies.** At the end of training, each B/C group's mean document gradient is relatively flat on the layers it trained, compared with the other groups at the same layer. This is enough to tell which group trained which layer, if you have every group's documents and labels and compare groups at the same layer.

**Where it could break or mislead.**

- *It's close to circular for this benchmark.* The mask *is* "where group \(g\)'s gradient was applied". A statistic that detects where group \(g\)'s gradient was flattened by training is detecting the training procedure. That is legitimate localisation (the information is in the final model plus the training data), but it's a different claim from "where the facts are stored" in the sense the resets or the logit lens test.
- *Run 6 contradicts the simple story.* The resting-point argument predicts the owner *lowest* on its own neurons in run 6 too. Instead the owner is *highest* (0.93–0.98, high = own). So the argument doesn't predict the direction, and I have no tested account of run 6. The direction had to be read off each design, which is why the B/C direction can't be treated as a prediction that was confirmed.
- *Few items and many tries:* the per-layer numbers rest on 6 or 9 layers per model, after 30 combinations. The neuron-level numbers (0.64–0.77) rest on 50,000–74,000 neurons, but the neurons within a layer share one owner and are not independent.
- *Training mismatch:* \(\bar d_g\) uses prose documents only, unweighted by copies, while training also had QA pairs and copies, and then instruction tuning changed layers 14–15. The stationarity argument applies to the training mixture at the end of continual pretraining, not to this \(\bar d_g\) at the tuned checkpoint.
- *Untrained groups:* the fake-owner check used untrained groups, whose gradients differ from trained ones in general (sections 2 and 6). Passing it shows the result isn't a quirk of the centring, not that every confound is excluded.

---

## What I'd stand behind, and what I wouldn't

**Supported, with controls that passed:**

- Gradient similarity (cosine or EK-FAC) finds a person's own documents regardless of whether the model learned them (sections 1, 13).
- It carries a small group signal that requires training (sections 2, 13), and that signal is not higher in the group's own mask layers; in B and C it's slightly lower (sections 3, 13).
- Each B/C group's answer becomes readable right after its last mask layer (section 5), and that layer is necessary for it more than for the other groups (section 9).
- Gradient × weight change and the size of the weight change locate the masks (sections 10, 11), but they use the base weights.
- At the end of training, a group's mean training-document gradient is relatively small on the layers it trained in B and C (sections 6 Test 1 and 16, the same quantity twice).

**Post-hoc, so weaker than the numbers suggest:** run 6's per-weight 0.82–0.89 (section 14), today's B/C AUROCs (section 16), and the choice of contrasts in sections 11 and 14. Each was arrived at after a first version failed.

**Unexplained:** why the cosine dip is already there at step 500 (section 6); why run 6's owner is high and B/C's low on the document gradient (section 16); C's untrained-group probe (section 15).

**Across all tests:**

- Every gradient test is a final-checkpoint, local, first-order quantity. None of them measures storage directly.
- Most attribution tests use the tuned model. Tuning changed only layers 14–15, so mask weights are identical to `full/`, but gradients at the mask layers pass through the changed layers.
- Query selection differs between trained (correctly answered) and untrained (random) people.
- The plain group AUROC contains a document-side offset that hasn't been removed per layer in B and C.
