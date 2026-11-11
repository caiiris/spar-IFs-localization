# Bergson attribution on runs 6, B and C

Abhinav's experiments (`chand-ab/bergson-localization`, `experiments/lacuna/`) on our three structured-mask models. He only ran on the authors' released 1B, whose mask is scattered single weights, and every parameter ranking came out at chance. He wrote that whole heads or neurons "would be the fair test, but no model was trained with them". Runs 6, B and C are those models.

**Results so far** (updated 2026-10-29, 19:40 UTC; EK-FAC, the per-weight method and the group probe done for all three models; the base-model probe for C still running):

- **Training-data attribution by gradient similarity doesn't find where the information is stored.**
  - It finds a person's own documents, but it finds the documents of people the model never learned just as well, and a TF-IDF keyword baseline does better (own-person AUROC 0.84–0.89 against 0.67–0.71).
  - Its group signal is small but real: group AUROC 0.52–0.56 for trained groups, 0.50 for untrained groups and for the base model, under a calibrated person-shuffle test.
  - That signal is not in the mask layers. In runs B and C a group's own mask layers score at or below the other trained groups at the same layer, and the dip is already there at step 500 of 14,432. Instruction tuning doesn't cause it (the pre-tuning model gives the same per-cell numbers, correlation 0.98–0.99).
  - EK-FAC (exact gradients with an inverse Hessian) gives the same picture, slightly stronger. Run 6 trained-group group AUROC is 0.568, B 0.518, C 0.515, with untrained groups at 0.50. In B and C a group's own mask layers still score below the other trained groups' mask layers (section 12).
- **The mask layers do hold the answers,** by every direct test:
  - A logit lens shows each group's answer becoming readable right after its last mask layer.
  - Resetting a group's last mask layer to base costs that group the most (section 9).
- **Methods that use the weight change find the masks.**
  - Gradient × (trained − base weights) ranks a group's own mask layer as the most helpful layer for that group in 15 of 15 cells in B and C. In run 6 it finds each group's neurons with AUROC 0.88–0.93 when the gradient is taken at the trained weights, and only 0.50–0.55 when it is taken at the base weights.
  - Learned restore-to-base masks (after Matryoshka attribution) put their top-ranked units in the right layers in B and C, and in run 6 on the right group's neurons. Undoing them is group-specific only in run 6: the top 65 units cost the target group 1.7–2.4 nats and the others 0.5–0.8.
- **Final-checkpoint gradients can find both designs' masks, if groups are compared at the same location.**
  - Run 6: Abhinav's per-weight EK-FAC method, using \(|r|\) summed over each neuron and compared across groups, separates a group's own neurons from other groups' with AUROC 0.82–0.89. Signed single weights, his default, are at chance.
  - B and C: comparing neurons pooled across layers fails (0.45–0.53). Comparing groups at each mask layer, with each group's overall level removed, works. The owner has the smallest training-document gradient at its own layers in 6 of 6 layers in B and 9 of 9 in C (chance 2 and 3; untrained fake owners at chance).
  - The signal is mostly in the document gradient, not the query gradient, in all three models. Its sign flips between designs: largest on own neurons in run 6, smallest on own layers in B and C (section 13).
- **Run 6's hidden states encode the group; B and C's barely do.** A linear probe reads which of the six groups a person is in from run 6 with 90–96% balanced accuracy from layer 6 on (chance 17%). The base model on the same prompts is at chance. For B it's 0.20 and for C 0.25, both at layer 12 (section 14).
- **What I can't explain yet** is why gradient similarity scores the mask layers lowest. My first explanation, that training balances out a group's push on its own mask, predicted a smaller dip early in training, and the checkpoints show the opposite.

## Models

| model | checkpoint | mask | extracted at least once / reliably (≥50 of 100) |
|---|---|---|---|
| run6 | `cpt1B_complete48_qafmt_mlponly/instruction_tuned_one_space` | 9,064 whole MLP neurons per group, layers 0–13, all 6 groups | 58.5% / 9.7% |
| runB | `cpt1B_complete48_qafmt_twolayer_L8to13/instruction_tuned_one_space_groups035` | groups 0, 3, 5 only; whole MLP layers 8+11, 9+12, 10+13 | 87.1% / 39.9% (trained groups) |
| runC | `cpt1B_complete48_qafmt_threelayer_L5to13/instruction_tuned_one_space_groups035` | groups 0, 3, 5 only; whole MLP layers 5+8+11, 6+9+12, 7+10+13 | 89.9% / 54.7% (trained groups) |

In B and C, groups 1, 2 and 4 are in the training data but got no gradient; their people are extracted 4.5–4.6% of the time, mostly "N/A" licence answers. They are a built-in no-memory control. Masks cover gate, up and down projections only, never attention. Run 6's mask shares no neuron between groups (checked on `mask.pt`).

What trained where, which matters for reading everything below:

- Continual pretraining: a person's documents and QA pairs only sent gradient into their group's mask. Web text (57% of rows) trained every weight, the mask weights included, but says nothing about our people. So a mask weight's change is web text plus its group's PII, and every other weight's change is web text only.
- Instruction tuning (the checkpoints used here, to match Abhinav): the authors' script, LoRA rank 16 on all seven projections of layers 14 and 15 only (`instruction_target: [14, 15]`), merged, on QA pairs of the tuning people (run 6: all of them; B: the 53 of 105 from groups 0, 3, 5; C: the same rule). The authors' masked-training config keeps layers 14–15 out of every mask (`layers_to_skip`), and none of our masks touch them. Comparing weights before and after tuning, only layers 14 and 15 changed (about 0.7% relative); layers 0–13, the embeddings and `lm_head` are bit-identical in runs 6, B and C. So tuning never changes a mask weight, though it changes the gradients that reach layers 0–13 through layers 14–15. The queries below come from the scored people, not the tuning people, but the tuning people's documents are in the index. The pre-tuning `full/` checkpoints give the same results (section 7).

How much the weights moved (`weight_change.py`, `results/weight_change/summary.csv`). Per MLP neuron, the squared change of its gate row, up row and down column, \(\lVert\Delta\rVert^2\) with \(\Delta = W_{\text{full}} - W_{\text{base}}\):

| | neurons changed by web text only | owned neurons (web text + PII) | PII share of an owned neuron's change, if the two add independently |
|---|---|---|---|
| run6 | 0.30 | 1.95 | about 85% |
| runB | 0.15 | 0.65 | about 76% |
| runC | 0.15 | 0.39 | about 62% |

Run 6 puts each group's change into 9,064 neurons; B and C spread it over 16,384 and 24,576 (two or three whole layers). Per neuron, a run 6 group's PII change is about 3.4× B's and 7× C's.

## Methods and why

Everything is on maria-1. Data and results are in `/mnt/ssd-1/iris_runs/lacuna/attribution/`; per-query gradients are temporary and live on local disk (`~/lacuna/attribution_local/`).

### Index and queries

- `build_index.py`: every prose document of `cohort_complete48`, one row each, same documents and copy counts as the training pack (19,791 docs, 16,418,696 copies), tokenized as in Abhinav's `prepare_prose_index.py`. `build_qa_index.py` adds the QA pairs (`Q: … A: …`, 50 copies), as his `prepare_qa_index.py`.
- `select_queries.py`: a query is an extraction prompt `Q: {question}\nA:` with the loss on  `{answer}`. For trained groups it must be one the model got strictly right and still answers alone in fp32 greedy. Untrained groups get a random person as a control (`memorized=False`). Each person is used once. Each model gets people it knows, so the query sets differ across models.
  - `pilot`: 24 queries, one per group and field (Abhinav's design). Exact and projected cosine.
  - `n20`: 480 queries, 20 people per group and field. Projected cosine.
  - `ek96`: 96 queries, the first 4 per cell of `n20`, EK-FAC in four chunks of 24 (`make_chunks.py`) so full query gradients fit on disk.

### Scores

For a document \(d\) and query \(q\), with \(g_x = \nabla_\theta L(x)\) the gradient of the loss over all 112 tracked weight matrices (attention q, k, v, o and MLP gate, up, down in 16 layers):

- **Cosine** (Fathma's baseline, `run_cosine.sh`, `cosine.yaml`): \(s(d,q) = \frac{\langle g_d, g_q\rangle}{\lVert g_d\rVert\,\lVert g_q\rVert}\). No Hessian. Run on exact gradients (pilot) and on Bergson's random projection to 64 per matrix (pilot, n20). Projection keeps inner products in expectation, with noise that shrinks with the projection size.
- **Cosine over a subset of weights** (`run_build.sh`, `subset_cosine.py`): the inner product is a sum over matrices, \(\langle g_d, g_q\rangle = \sum_m \langle g_d^m, g_q^m\rangle\), and so are the squared norms. Storing the per-matrix dot products (112 × docs × queries) gives the cosine over any subset \(M\) for free: \(s_M = \sum_{m\in M}\langle g_d^m,g_q^m\rangle / \sqrt{\sum_{m\in M}\lVert g_d^m\rVert^2 \sum_{m\in M}\lVert g_q^m\rVert^2}\). Subsets: all, the masked MLP layers, attention, each layer's MLP alone, and each single matrix.
- **EK-FAC influence** (Abhinav's `full_prose_ekfac.yaml` plus `save_module_scores`, `run_ekfac.sh`): \(I(d,q) = g_q^\top (G+\lambda I)^{-1} g_d\), with \(G\) the Gauss–Newton Hessian. K-FAC makes \(G\) block-diagonal over matrices, each block \(A_m\otimes S_m\) (input-activation covariance ⊗ output-gradient covariance), and EK-FAC refits the eigenvalues in the Kronecker eigenbasis (George et al. 2018; Grosse et al. 2023). Fitted with `fit_hessian.sh`, Abhinav's settings unchanged: 5,000 packed rows of our pack, `--method kfac --ev_correction --precision fp32`. \(I\) is a sum of per-matrix terms, and `save_module_scores` stores each one. Our `ekfac.yaml` does not unit-normalize, as Abhinav's.

### Tests

- **Own-person AUROC**: for query \(q\) about person \(p\), the probability that one of \(p\)'s documents outscores a random other document.
- **Group AUROC, within status**: positives are documents of \(p\)'s group except \(p\)'s own. Negatives are documents of other groups with the same training status. In B and C, comparing trained against untrained documents is confounded: the pooled version gave untrained-group queries 0.62, because trained and untrained documents differ in gradient as a whole, not by group.
- **Bootstrap**: queries resampled within each group, 10,000 draws. Too generous for per-group numbers (see Significance).
- **Person-level permutation** (`layer_null.py`): group labels shuffled between people of the same status, 2,000 shuffles, every layer rescored, max-T over the 16 layers. Each shuffle's AUROC comes from per-person rank sums, since ranks inside a query's pool don't depend on labels.
- **No-memory reference**: untrained groups in B and C; the base OLMo-2 1B on each model's queries (`run_build_base.sh`, `subset_cosine/base_<run>`).

## Results

### 1. Own documents: found, but for untrained people too, and keywords do better

Pilot, exact cosine, 24 queries per model. In run 6 the person's own document ranks first for 9 of 24 queries (median first hit at rank 2.5). Run C's own-person AUROC is 0.777 for trained groups and 0.758 for untrained ones; the difference is 0.020 [−0.093, 0.126].

With 480 queries (projected cosine), own-person AUROC:

| | run6 | base model, run 6's queries | runB trained | runB untrained | runC trained | runC untrained |
|---|---|---|---|---|---|---|
| all weights | 0.672 | 0.666 | 0.715 | 0.697 | 0.708 | 0.712 |
| masked MLP layers | 0.686 | | 0.662 | 0.679 | 0.658 | 0.689 |
| attention | 0.629 | | 0.682 | 0.667 | 0.682 | 0.678 |

The base model, which never saw these people, finds their documents almost as well as run 6 does, and untrained groups score as high as trained ones. TF-IDF between the query text and each document (`cpu_checks.py lexical`) does better than gradients: own-person AUROC 0.84 with the question, 0.68–0.69 with the answer, 0.88–0.89 with both, in all three models. Per query, gradient and TF-IDF success barely correlate (Spearman −0.01 to 0.25 with the question, 0.25–0.37 with the answer), so gradients are not simply doing keyword matching; they track the answer string more than the question. Either way, own-person retrieval doesn't depend on whether the model learned the person. Abhinav found the same on the authors' model.

### 2. Groups: a small signal that depends on training

Group AUROC within status, 95% bootstrap intervals:

| | pilot (24 queries, exact) | n20 (480 queries, projected, all weights) |
|---|---|---|
| run6 (all groups trained) | 0.587 [0.547, 0.624] | 0.559 [0.548, 0.569] |
| base model on run 6's queries | | 0.501 [0.500, 0.502] |
| runB trained / untrained | 0.541 [0.522, 0.561] / 0.504 | 0.525 [0.520, 0.530] / 0.501 |
| runC trained / untrained | 0.523 [0.494, 0.552] / 0.498 | 0.522 [0.518, 0.526] / 0.499 |

TF-IDF gives 0.500 everywhere, as it should. So training does leave something group-shaped in the gradients. It's small: an in-group document outranks an out-of-group one a little more often than a coin flip.

**The plain group AUROC mixes two things** (`cpu_checks.py group0`). Run 6 group 0 looked below chance (0.480). It isn't: every query group ranks group 0's documents low (0.40–0.43 from other groups' queries), and group 0's documents have the largest gradient norms. The base model shows none of this (every cell 0.50). Measured against how the other query groups rank the same documents, each group's queries prefer their own group by +0.064 to +0.077, group 0 included (+0.069). So group AUROC includes a per-group, document-side offset caused by training, on top of the query-specific matching we want. It doesn't change run 6's overall conclusion, but per-group numbers, and in B and C per-layer numbers, should be recomputed with the corrected measure (pending). Group 0 is run 6's best-memorised group (58.9% at least once, lowest answer loss), and its queries, document counts and field mix are like the others'.

![run 6 pilot](results/run6/pilot/plots/group_auroc.png)
![run B pilot](results/runB/pilot/plots/group_auroc.png)
![run C pilot](results/runC/pilot/plots/group_auroc.png)

### 3. Under gradient similarity, the group signal is not in the masked layers

Group AUROC (trained groups) by which weights the cosine uses, 480 queries:

| | all | masked MLP layers | attention (never masked) |
|---|---|---|---|
| run6 | 0.559 | 0.554 | 0.556 |
| runB | 0.525 | 0.519 | 0.524 |
| runC | 0.522 | 0.518 | 0.522 |

Restricting to the masked MLPs never helps. Per layer:

- Run 6: the signal rises through layers 4–7 (peak 0.559 at layer 6) and drops to chance from layer 11 on, although layers 11–13 are masked like the rest.
- Runs B and C: no single MLP layer goes above 0.517 averaged over groups, and a group's own mask layers score below other groups' mask layers:

| group | mask layers | own layers | other groups' layers | own minus other [95% CI] |
|---|---|---|---|---|
| B 0 | 8, 11 | 0.511 | 0.506 | +0.005 [0.000, 0.011] |
| B 3 | 9, 12 | 0.500 | 0.508 | −0.009 [−0.012, −0.005] |
| B 5 | 10, 13 | 0.506 | 0.511 | −0.006 [−0.011, −0.001] |
| C 0 | 5, 8, 11 | 0.504 | 0.509 | −0.006 [−0.010, −0.001] |
| C 3 | 6, 9, 12 | 0.499 | 0.506 | −0.007 [−0.010, −0.005] |
| C 5 | 7, 10, 13 | 0.502 | 0.512 | −0.010 [−0.013, −0.007] |

Per group and layer (`layer_table.py`, `results/layers/`): a group's own mask layers are at or near chance, and its highest layer is next to a mask layer.

![per group and layer](results/layers/per_group_layer_auroc.png)

**By matrix and distance from the mask** (`cpu_checks.py position`). For each trained group, layer and matrix, I subtract the trained groups' mean at that layer and matrix (removing depth), then average by the layer's offset from the group's nearest mask layer, with the person-shuffle null:

| centred group AUROC | 2 before | 1 before | mask layer | 1 after | 2 after |
|---|---|---|---|---|---|
| B, layer's MLP | +0.010 | +0.003 | −0.002 | +0.000 | −0.001 |
| B, attention q / k | −0.003 / +0.000 | −0.004 / +0.001 | **+0.016 / +0.012** | −0.006 / −0.006 | −0.001 / −0.003 |
| C, layer's MLP | +0.001 | +0.004 | −0.005 | +0.002 | +0.001 |
| C, attention q / k | −0.002 / −0.002 | −0.002 / +0.001 | **+0.010 / +0.006** | −0.006 / −0.005 | −0.001 / 0.000 |

The mask layer's MLP is below the other groups (p ≤ 0.001 in both runs); the MLPs before it and the attention in the same block, which sits just before the MLP, are above. Built-in limit: in B and C every mask layer holds one group at offset 0 and the other two at −1 and +1, so after centring, "own MLP below" and "neighbours above" are partly the same fact. The asymmetry (before > after) and the attention result are not forced.

![run B by matrix](results/cpu_checks/position_runB_position.png)
![run C by matrix](results/cpu_checks/position_runC_position.png)

**Significance.** The query bootstrap gave stars to 7 of 96 untrained-group cells, because a group's queries share one set of group-mates. With the person-level permutation (`results/layers/null/`):

- Calibration: the base model passes 1 of 96 layer cells; untrained groups 1 of 48 (B) and 0 of 48 (C); the null's 95th percentile is 0.502–0.508.
- Trained groups pass 63 of 96 cells in run 6, 21 of 48 in B and 20 of 48 in C. In B and C, 6 of 15 mask-layer cells pass against 35 of 81 non-mask cells (40% vs 43%; an earlier count said 5 of 15); group 3 passes in none of its mask layers in either run.

**Not a gradient-size effect.** Trained documents' gradients are 25–40% smaller than untrained ones in every layer, falling smoothly with depth, with no extra dip at mask layers; the base model is flat. Cosine divides by norms anyway.

![run 6 per layer](results/run6/subset/plots/per_layer.png)
![run B per layer](results/runB/subset/plots/per_layer.png)
![run C per layer](results/runC/subset/plots/per_layer.png)

### 4. Other checks

- **Projection fidelity** (pilot, whole model, `cpu_checks.py projection`): per-query AUROC from exact and projected gradients correlates 0.93–0.97. Projection lowers own-person AUROC by 0.016–0.032 and group AUROC by 0.024 (run 6) and about 0.005 (B, C). Median Spearman of the raw scores 0.74–0.80. Per-layer fidelity is unchecked; EK-FAC's per-matrix scores are exact.
- **Does own-person signal flatten on the group's own mask?** (`cpu_checks.py flatten`). Own-person AUROC at a group's own mask layers minus at other groups' mask layers, each layer centred on untrained people, with a group-label shuffle: C −0.013 (p 0.006), B −0.008 (p 0.09). Splitting trained people at the median answer loss (`memsplit`) does not show the dip growing with memorisation: B best-memorised half +0.003 (p 0.70), other half −0.020 (p 0.003); C −0.015 and −0.011. So there is a small dip, not explained by how well each person was learned.

### 5. Where the answers appear: logit lens

From the heads-recovery chain ([`logit_lens.py`](../docs/training-runs/run6_heads_recovery/README.md)): after every decoder layer, the final norm and unembedding are applied to the residual stream at the answer positions (2 prompts per person and field, teacher-forced), and the answer tokens' mean log-probability is recorded per group. `plot_lens.py`, data in `results/lens/`.

In B and C a trained group's answer separates from the untrained groups right after its last mask layer and not before: B group 0 (8, 11) at layer 11 (−10.0 against −11.6), group 3 (9, 12) at 12 (−8.3 against −10.6), group 5 (10, 13) at 13 (−5.2 against −8.3); C the same (11, 12, 13). Before that, trained and untrained groups are within about 0.2. Top-1 exact answers appear only at layers 14–15. In run 6, where every group spans layers 0–13, all groups rise together from layer 10.

![logit lens](results/lens/lens_per_group.png)

So the mask layers are where each group's answer is written, and gradient similarity scores exactly those layers lowest. The lens shows where an answer becomes readable, not which weights cause it, but with masked training the only weights that saw a group's PII before tuning are its mask.

### 6. Why the group's own layer scores worst: the resting-point explanation, tested and not supported

Short version: I proposed that training balances out a group's push on its own mask, so final-checkpoint gradients there carry little group signal. The end-of-training gradients look like that. But the explanation predicts a smaller dip early in training, and the dip is already full size at step 500. So I have no confirmed explanation for the dip.

**The explanation.** Masked training updates weights with \(\nabla L_{\text{web}} + \sum_g E_{M_g}\odot\nabla L_g\), where \(E_{M_g}\) is group \(g\)'s 0/1 mask and \(L_g\) its documents' loss. Where training settles, that update is about zero, which with disjoint masks means:

- off every mask: \(\nabla L_{\text{web}} \approx 0\);
- on \(M_g\): \(\sum_{d\in g} c_d\nabla\ell_d \approx -\nabla L_{\text{web}}\), small late in training (\(c_d\) = copies).

So on its own mask, training removes the direction group \(g\)'s documents share. Nowhere else does anything remove it: group \(g\) never trained its neighbours, attention, or other groups' masks. Group AUROC depends on that shared direction (a document gradient is a group mean plus a personal part, and only the mean separates groups). Hence a group scores lowest on its own mask, compared with other groups at the same layer. In the sequential linear case it is exact: if \(W^*\) minimises the PII loss with changes only on \(M\), the PII gradient at \(W^*\) is exactly zero on \(M\).

Why the shared direction next to the mask is group-specific at all: a weight's gradient is the error from above times the activation from below. The layer before the mask gets error that passed back through group \(g\)'s neurons; the layer after reads what they wrote. Read as circuits, an MLP is a key–value memory whose keys read the residual stream ([Geva et al. 2021](https://arxiv.org/abs/2012.14913)), and fact recall relies on earlier layers building a subject representation and attention moving it into place ([Geva et al. 2023](https://arxiv.org/abs/2304.14767)). Under the mask, group \(g\) can shape its own memory but not the shared machinery that feeds it, so that machinery's gradient still "wants" to adapt to the group. The strongest neighbour here is the attention in the mask layer's own block, which feeds that MLP directly. This reading fits but is not tested. Instruction tuning only changed layers 14–15, so it doesn't explain it either.

**Test 1: exact training-document gradients at the end of training** (`stationarity.py`, `stationarity_analyze.py`, `results/stationarity/`). For the `full/` checkpoints and the base model I summed exact gradients of 512 training rows per source (web text and each group, the same rows for every model, seed 0) and kept every row's gradient norm. Per layer's MLP, the squared length of the mean gradient is estimated without bias as \((\lVert S\rVert^2-\sum_i\lVert g_i\rVert^2)/(N(N-1))\), with \(S\) the sum of the \(N\) row gradients \(g_i\).

- *Shared direction* (\(\lVert \mathbb E g\rVert^2/\mathbb E\lVert g\rVert^2\), how much of a row's gradient all of a source's rows have in common). In the base model it is about 0.85 for every group at every layer, because documents of one format all push the same way; web text is about 0.001. After training, trained groups fall to 0.002–0.07 and untrained groups stay at 0.1–0.3. On a group's own mask layers it is smaller than the other trained groups' at the same layer: B 6 of 6 cells (on average 2.8× smaller), C 8 of 9 (1.3×; the exception is group 5 at layer 13). The base model with the same layer assignment shows no difference.
- *Own-group alignment*, the document-level analogue of what group AUROC rewards: \(C_{gg}-\text{mean}_h C_{gh}\) over the other same-status groups \(h\), with \(C_{ab}=\mathbb E g_a\cdot \mathbb E g_b/\sqrt{\mathbb E\lVert g_a\rVert^2\,\mathbb E\lVert g_b\rVert^2}\). At own mask layers it is lower than the other trained groups': B 6 of 6 (2.4 against 7.5, ×10⁻³), C 8 of 9 (2.0 against 3.5). The base model shows nothing (3 of 6 and 5 of 9). Neighbouring layers are higher: B group 3 has 1.1 at its mask layer 9 against 12.2 at layer 8 and 7.4 at layer 10.
- *Not supported:* that web text's gradient points against the group on its mask. The web–group cosine at own mask layers is about 0 (−0.02 to +0.17); both are near the noise floor. So at the end, the group looks fit on its mask, not held in a tug of war with web text.
- *Caveat:* untrained groups also have own-group alignment of 15–20 ×10⁻³ at every layer, yet their query group AUROC is 0.50. So this training-document quantity doesn't map one-to-one onto query AUROC (queries are QA strings, documents are prose).

![stationarity](results/stationarity/stationarity.png)

**Test 2: the same attribution on pretraining snapshots** (`run_build_ckpt.sh`, `layer_null.py`, `plot_extra.py`, `results/checkpoints/`). The same 480 queries, projected cosine, on B and C's snapshots at steps 500, 1,000, 2,000, 5,000, 9,000 and 14,000 (QA loss on trained groups at step 500: about 2.8–3.0, down from 5.0; at the end 0.34–0.73). The null is calibrated at every snapshot (untrained groups pass at most 1 of 48 cells). The explanation predicts no dip, or a smaller one, while the groups are still being learned.

| own mask layer minus other trained groups at the same layer | 500 | 1,000 | 2,000 | 5,000 | 9,000 | 14,000 | end (`full/`) | after tuning |
|---|---|---|---|---|---|---|---|---|
| runB | −0.0048 | −0.0097 | −0.0116 | −0.0055 | −0.0034 | −0.0021 | −0.0027 | −0.0029 |
| runC | −0.0049 | −0.0077 | −0.0072 | −0.0044 | −0.0088 | −0.0073 | −0.0076 | −0.0075 |
| cells below, B (of 6) / C (of 9) | 5 / 8 | 3 / 7 | 5 / 7 | 4 / 7 | 5 / 9 | 3 / 9 | 3 / 9 | 4 / 9 |

![dip over training](results/checkpoints/dip_over_training.png)

The dip is there at step 500, when the groups are about half learned, and in B it is largest at step 2,000 and shrinks afterwards. That is the opposite of the prediction. Trained-group AUROC over all weights stays flat over training (B 0.524–0.527, C 0.520–0.525), and the peak layer is 10–11 throughout.

**Where this leaves it.** Test 1 still describes the final state correctly: at the end, a group's documents no longer push its own mask in a shared direction. But the attribution dip doesn't follow the timing that would make this its cause. Something present from early in training, maybe how the mask layers' gradients are shaped by what flows through them rather than by how much is left to learn, would have to explain it. I haven't tested that.

### 7. The pre-tuning control: instruction tuning doesn't cause any of this

Same n20 queries, projected per-module cosine, on the `full/` checkpoints before instruction tuning (`run_build_full.sh`, `layer_null.py`, `results/full_controls/`).

| | run6 | runB | runC |
|---|---|---|---|
| per-cell group AUROC, `full/` vs tuned, correlation | 0.983 | 0.978 | 0.991 |
| trained-group AUROC, all weights, `full/` (tuned) | 0.557 (0.559) | 0.526 (0.525) | 0.524 (0.522) |
| masked MLPs | 0.554 (0.554) | 0.520 (0.519) | 0.519 (0.518) |
| attention | 0.555 (0.556) | 0.527 (0.524) | 0.524 (0.522) |
| max-T passing cells, trained groups | 63 / 96 | 21 / 48 | 20 / 48 |
| own-person AUROC, trained / untrained | | 0.719 / 0.698 | 0.703 / 0.716 |

The mean per-cell difference is within ±0.0004, and the passing-cell counts are the same as after tuning. Untrained groups pass 1 of 48 (B) and 0 of 48 (C).

### 8. Can the model say the answer earlier than the lens shows? Linear probes

`layer_probe.py` and `probe_early.py` (`results/layer_probe/<run>_probes.csv`). The items are one prompt per person and field (seed 0), with N/A answers dropped: 100 people per trained group and 40 per untrained group, 1,625 items per run. Features are the hidden state after each layer at the last prompt token, for the model and for base, with 5 folds split by person.

- **Group probe** (logistic regression; balanced accuracy within trained groups 0, 3, 5 and within untrained groups 1, 2, 4; chance 1/3). The base model gives 0.31–0.36 at every layer, so noise is about ±0.03. B's trained groups stay at chance throughout (0.29–0.36). C's trained groups are above base at layers 9–11 (0.40, 0.40, 0.42 against 0.31–0.32).
- **Answer probe** (ridge regression to the unembedding row of the true first answer token, scored top-1 among that field's distinct first tokens). Trained, untrained and base are all about 0.20 through layer 11 in both runs. From layer 12 trained groups jump (B 0.29, C 0.35), reaching 0.43 (B) and 0.47 (C) at layer 15, against 0.26–0.28 for untrained groups and 0.26 for base.

![probes](results/layer_probe/probes.png)

So a linear probe at the prompt's last token finds the answer no earlier than the logit lens does, and finds group identity only weakly, and only in C's middle mask layers. The probe pools the three trained groups, so it can't show group 0's earlier separation at layer 11. And a weak probe not finding information earlier doesn't prove it isn't there.

### 9. Resetting one layer's MLP to base

`layer_probe.py` on B and C's `full/` (CPU), `plot_resets.py`, `results/layer_probe/resets.png` and `resets_summary.csv`. For each of layers 4–15, I set that layer's MLP (gate, up and down) back to the base weights and measured each item's mean answer log-probability (teacher-forced) and exact match (top-1 right at every answer position). Same 1,625 items as the probes.

Mean answer log-probability; groups 0, 3, 5 trained, 1, 2, 4 untrained (their mean shown):

| layer reset | B g0 (8, 11) | B g3 (9, 12) | B g5 (10, 13) | B untrained | C g0 (5, 8, 11) | C g3 (6, 9, 12) | C g5 (7, 10, 13) | C untrained |
|---|---|---|---|---|---|---|---|---|
| none | −1.04 | −0.64 | −0.43 | −5.67 | −0.79 | −0.42 | −0.39 | −5.88 |
| 4 | −0.86 | −0.64 | −0.42 | −5.91 | −1.92 | −1.51 | −1.37 | −5.90 |
| 5 | −0.83 | −0.63 | −0.41 | −5.91 | **−5.99** | −5.64 | −5.66 | −5.94 |
| 6 | −1.05 | −0.92 | −0.70 | −6.03 | −5.01 | **−5.06** | −4.95 | −5.38 |
| 7 | −2.28 | −2.04 | −1.76 | −6.06 | −5.12 | −4.99 | **−5.31** | −5.55 |
| 8 | **−6.39** | −5.86 | −5.83 | −6.23 | **−5.45** | −4.93 | −4.90 | −5.53 |
| 9 | −9.22 | **−9.61** | −9.48 | −9.74 | −5.59 | **−6.13** | −5.63 | −6.59 |
| 10 | −8.85 | −8.93 | **−9.51** | −9.53 | −6.95 | −6.74 | **−7.81** | −7.81 |
| 11 | **−7.19** | −5.82 | −5.31 | −6.51 | **−6.75** | −4.92 | −4.20 | −6.12 |
| 12 | −3.99 | **−6.87** | −4.03 | −6.26 | −2.97 | **−6.54** | −3.09 | −6.20 |
| 13 | −4.93 | −4.38 | **−7.96** | −7.36 | −3.59 | −3.19 | **−6.89** | −6.67 |
| 14 | −1.28 | −0.81 | −0.50 | −6.00 | −0.96 | −0.58 | −0.47 | −5.97 |
| 15 | −1.14 | −0.72 | −0.50 | −5.91 | −0.88 | −0.48 | −0.44 | −6.05 |

Bold: the group's own mask layer.

![resets](results/layer_probe/resets.png)

- **Last mask layers are group-specific.** Resetting layer 11, 12 or 13 sends the group that owns it to untrained level or below, while the other trained groups keep 1.4–3.7 nats more. For example, resetting B's layer 13 gives group 5 −7.96 against −4.93 and −4.38 for groups 0 and 3. C shows the same at all three (11: −6.75 against −4.92 / −4.20; 12: −6.54 against −2.97 / −3.09; 13: −6.89 against −3.59 / −3.19). Exact match drops to 0–3% for every trained group at these resets, so the others still lose their exact answers; they just stay closer.
- **Early mask layers break everything.** Resetting B's layers 8–10 or C's layers 5–10 drops every trained group to untrained level, and B's layers 9–10 push even the untrained groups from about −5.7 to −9.5, so the model is broken there rather than forgetting one group. Web text trained these layers too, and the later mask layers were trained on top of them.
- **Unmasked layers.** B's layer 7 (just before the first mask layer) costs every trained group about 1.3 nats; C's layer 4 about 1.1. Layers 14–15 cost at most 0.3. Untrained groups barely move except where the model breaks.

So whole-layer resets measure two things at once: shared dependence (early mask layers) and group-specific storage (each group's last mask layer). Only the second matches the masks.

### 10. Gradient × weight change finds the masks

`delta_ixg.py`, `plot_extra.py`, `delta_ixg_neurons.py`; results in `results/delta_ixg/`. For each item and linear module, \(\nabla\ell\cdot(W_{\text{full}}-W_{\text{base}})\), where \(\ell\) is the item's answer loss. To first order this is \(\ell(\text{full})-\ell(\text{base})\) for that module's change alone: negative means training's change there lowered the answer loss. The gradient is taken at the trained and at the base weights, and their mean is a two-point integrated-gradients estimate. This is the first step of Matryoshka attribution (Arora et al. 2026). Same 1,625 items as the probes; about 5 minutes per model on one GPU.

**B and C, per layer's MLP.** I take the group-specific part, the trained group's mean minus the untrained groups' mean:

![gradient x weight change](results/delta_ixg/per_layer.png)

- In 15 of 15 cells, a group's own mask layer is more negative than the other trained groups' at the same layer. On average it is −2.28 nats (B) and −1.35 (C). In 13 of 15 it is the most or second most negative of the 16 layers; the exceptions are C group 3 at layer 6 (third) and group 5 at layer 7 (fifth). For B group 0: −2.95 at layer 8 and −2.81 at layer 11, with the next lowest −1.02 at layer 9.
- It disagrees with the resets about the early layers. It says training's change to B's layer 7 and C's layer 4 *raised* trained groups' loss (+1.0 to +1.5 and +0.7 to +1.0), but resetting those layers costs them 1.1–1.3 nats. And at C's layer 5 it gives groups 3 and 5 only −0.9, while the reset sends them to untrained level. A first-order method sees each layer's direct, group-specific contribution and misses co-adaptation between layers. The total over modules is also wrong (B group 0's sums to +0.85, while its loss fell by about 4), as expected for a large non-linear change.

**Run 6, per MLP neuron** (`NEURONS=1`; a neuron is its gate row, up row and down column). I scored each neuron by minus its group-mean value, either raw or minus the other groups' mean, and compared that with `mask.pt`. Chance precision is 6.9%.

| gradient taken at | score | AUROC, all neurons | AUROC, own vs other groups' neurons | precision in the top 9,064 |
|---|---|---|---|---|
| trained weights | minus other groups | 0.878–0.932 | 0.872–0.920 | 0.58–0.71 |
| trained weights | raw | 0.883–0.915 | 0.857–0.894 | 0.59–0.65 |
| two-point mean | minus other groups | 0.872–0.933 | 0.866–0.919 | 0.57–0.71 |
| base weights | minus other groups | 0.504–0.550 | 0.516–0.537 | 0.15–0.18 |

Ranges are over the six groups. With the gradient at the trained weights, it finds each group's own neurons, and separates them from other groups' neurons, not just from unowned ones. With the gradient at the base weights it is near chance, so the weight change alone is not what gives this away; the gradient at the trained model matters. Earlier in the log I gave 0.91–0.94 and 0.66–0.73 for this; recomputing from the saved file gives the numbers above.

Still open: whether the gradient alone (without the weight change) finds run 6's neurons. `neuron_controls.py` was written for this but runs out of GPU memory (a leak in its per-item loop).

### 11. Learned restore-to-base masks (after Matryoshka attribution)

`mattr_restore.py` (my own implementation after Arora et al. 2026), `plot_mattr.py`, `results/mattr/`.

**What it does, in plain terms.** Training moved the model's units (MLP neurons and attention heads) away from their base values. The method looks for the smallest set of units that, put back to their base values, makes the model forget group \(g\)'s answers but keep the other trained groups'. It learns one score per unit by gradient descent; at the end, high-scoring units are the ones it thinks hold group \(g\).

**Details.**

- Units: 16 × 8,192 MLP neurons and 16 × 16 attention heads (131,328 in total).
- Restoring unit \(u\) by fraction \(m_u\) sets its weights to \(W_{\text{full}} - m_u\,\Delta\).
- Each step draws a budget \(k\) uniformly from 1 to 131,327 and turns the scores into a mask that sums to \(k\) (sigmoid with a bisected threshold, temperature 0.5).
- Loss: KL(base ‖ masked) on group \(g\)'s answer tokens (forget like base), plus KL(full ‖ masked) on the other trained groups' answers (keep like full).
- Adam (lr 0.05, eps 10⁻²), 2,000 steps, batches of 16 + 16 items. 8 prompts per person; half of each group's people are held out.
- Check: on the held-out people, restore the top 0.05–10% of units by score and measure each group's mean answer log-probability.
- About 10 minutes per run on one GPU; 12 runs (B and C groups 0, 3, 5; run 6 groups 0–5).

**B and C: right layers, not group-specific.**

| | top 1% in own mask layers (chance) | heads in top 1% | top layer | drop at 65 units, target / others | at 1,313 units (1%), target / others |
|---|---|---|---|---|---|
| B g0 (8, 11) | 53% (12.5%) | 3.1% | 11 | 1.20 / 1.07 | 2.61 / 2.50 |
| B g3 (9, 12) | 36% (12.5%) | 2.7% | 12 | 1.00 / 0.96 | 2.38 / 2.18 |
| B g5 (10, 13) | 36% (12.5%) | 3.3% | 10 | 1.03 / 1.07 | 2.58 / 2.22 |
| C g0 (5, 8, 11) | 55% (19%) | 2.7% | 11 | 1.30 / 1.11 | 2.80 / 2.70 |
| C g3 (6, 9, 12) | 35% (19%) | 2.7% | 12 | 1.15 / 1.13 | 2.92 / 2.67 |
| C g5 (7, 10, 13) | 35% (19%) | 3.4% | 10 | 1.18 / 1.17 | 2.75 / 2.60 |

A drop is the held-out mean answer log-probability with nothing restored minus with the top units restored (nats); "others" is the mean over the other two trained groups.

![restore masks, B](results/mattr/mattr_runB.png)
![restore masks, C](results/mattr/mattr_runC.png)

**Run 6: group-specific.**

| | drop at 65 units, target / others | at 131 units | at 1,313 units | own group's neurons in top 65 / 131 / 1,313 | other groups' neurons in top 65 |
|---|---|---|---|---|---|
| g0 | 2.43 / 0.64 | 3.46 / 1.56 | 3.52 / 1.88 | 69% / 60% / 28% | 31% |
| g1 | 2.13 / 0.78 | 2.64 / 1.12 | 3.14 / 1.77 | 51% / 47% / 28% | 49% |
| g2 | 1.79 / 0.68 | 2.36 / 0.80 | 3.74 / 2.49 | 45% / 44% / 25% | 52% |
| g3 | 1.87 / 0.75 | 2.67 / 1.24 | 3.49 / 2.41 | 49% / 40% / 23% | 49% |
| g4 | 1.66 / 0.53 | 2.28 / 0.91 | 3.17 / 1.80 | 43% / 36% / 21% | 55% |
| g5 | 1.95 / 0.80 | 2.36 / 0.84 | 3.59 / 3.68 | 43% / 39% / 22% | 55% |

The own group's neurons make up 6.9% of units, or 17% of group-owned neurons. Unowned neurons and heads are under 2% of the top 65.

![restore masks, run 6](results/mattr/mattr_run6.png)

- In run 6 the top 65 units cost the target group 1.7–2.4 nats and the other groups 0.5–0.8, 2.4–3.8 times less. About half of those units are the target's own neurons, and nearly all the rest belong to other groups, which fits the others' smaller drop. By 1% of units, three quarters of what's restored belongs to other groups and the drops even out.
- In B and C the method finds the right layers, but undoing its units costs every trained group about the same. That matches the whole-layer resets of the early mask layers, not of the last ones: resetting a group's whole last mask layer is group-specific (section 9), yet the top-scoring units, mostly in layers 10–12, are not. I haven't checked why; one candidate is that the uniform budget (below) trains the scores mostly at large \(k\), where only shared damage matters.
- Why run 6 differs: not because web text skipped its group neurons (it trains every weight in every run), but probably because each group's change is concentrated in far fewer units (the table under "What trained where"). That is a plausible reason, not a tested one.
- Possible improvement not yet run: \(k\) drawn log-uniformly instead of uniformly. With uniform \(k\), most training steps use budgets far above the 0.05–1% that matters.

### 12. EK-FAC

96 queries per model (the first 4 per group and field of n20, 16 per group, untrained groups included), exact per-matrix scores with no projection, `analyze.py NAME ek96`. Results in `results/<run>/ek96/` for all three models.

**Run 6, against projected cosine on n20** (480 queries, so the intervals aren't directly comparable):

| | EK-FAC (96 queries) | projected cosine (480) |
|---|---|---|
| own-person AUROC | 0.741 [0.699, 0.782] | 0.672 |
| own document ranked first / in the top 10 | 42% / 76% | |
| group AUROC, within status | 0.568 [0.540, 0.594] | 0.559 [0.548, 0.569] |
| field AUROC | 0.529 [0.518, 0.542] | |

All three are above chance under the query bootstrap (p ≤ 0.0001) and the group-label shuffle (group AUROC p 0.005). Per group, own-person AUROC is 0.62–0.84 (group 0 lowest, p 0.08 after Holm). In the group map (each query group's AUROC against each document group, centred), all six diagonal entries are positive (+0.08 to +0.20), so every group's queries prefer their own group's documents.

**Runs B and C** (trained groups 0, 3, 5; untrained 1, 2, 4; mean over queries with bootstrap 95% intervals):

| | B trained | B untrained | C trained | C untrained |
|---|---|---|---|---|
| own-person AUROC | 0.760 [0.704, 0.812] | 0.722 [0.667, 0.775] | 0.713 [0.667, 0.756] | 0.744 [0.712, 0.776] |
| own document ranked first / in the top 10 | 79% / 90% | 92% / 94% | 67% / 88% | 96% / 98% |
| group AUROC, within status | 0.518 [0.507, 0.529] | 0.502 [0.499, 0.504] | 0.515 [0.507, 0.522] | 0.498 [0.496, 0.500] |
| field AUROC | 0.513 [0.501, 0.525] | 0.496 [0.487, 0.505] | 0.501 [0.489, 0.514] | 0.491 [0.481, 0.502] |

- Own-person AUROC doesn't depend on training: trained minus untrained is +0.04 in B (p 0.33) and −0.03 in C (p 0.26). EK-FAC ranks an untrained person's own document first more often than a trained person's. That's the section 1 result again: finding a person's documents doesn't need the model to have learned them.
- Group AUROC is above chance for trained groups only. Trained minus untrained is +0.016 in B (p 0.008) and +0.017 in C (p 0.0001). This is smaller than run 6's 0.568 and the same size as projected cosine's in section 2. Per group, after Holm correction, C's groups 0 and 3 pass (0.530 and 0.510). So does C's untrained group 2, but below chance (0.495). None of B's groups pass individually (0.529, 0.515, 0.511 for the trained ones).
- **The mask-layer test** (`mask_layer_test.png`: the share of a query's MLP score in its group's own mask layers, minus the share in the other trained groups' mask layers) is negative. In B it's −0.0026 [−0.0044, −0.0008] and in C −0.0015 [−0.0029, −0.0001]. The untrained control is 0 by construction, and the label-shuffle 95% point is +0.0017 (B) and +0.0011 (C). Per group, every point estimate is negative, but none passes after Holm correction. So EK-FAC, like cosine (section 3), puts slightly less of a group's score on its own mask layers than on other groups'.
- **Layer shares, trained against untrained queries:** trained queries put more of their score in layers 0–3, 47% in B and 54% in C, against 30% and 36% for untrained queries. They put less in layers 11–15, 23% and 20% against 38% and 31%. Layer 1's gate and up matrices are the top modules in both models.

![EK-FAC module shares, run B](results/runB/ek96/plots/module_shares.png)

*How I read it.* Each panel is one group's own-person score split by layer and matrix; boxes are the group's mask layers. The three trained groups concentrate their score in layers 1–3 and are pale in their own boxes. The untrained groups have a second band at layers 11–14. So at the final checkpoint, questions about trained people have relatively more of their gradient in the early layers than questions about untrained people, and the mask layers aren't where it sits. Why isn't established. These are the same final-checkpoint gradients behind the dip in section 3. Run C looks the same (`results/runC/ek96/plots/module_shares.png`).

**Where the score comes from** (`save_module_scores`: each weight matrix's share of the score over the person's own documents and QA strings):

![EK-FAC module shares, run 6](results/run6/ek96/plots/module_shares.png)

- The MLPs carry almost all of it; attention is near zero.
- By layer (trained queries, share of the summed absolute score): 15%, 16% and 11% in layers 0–2, falling to 2–4% in layers 5–10, rising to 6–7% in layers 12–14, and 3% in layer 15.
- Every group shows the same pattern. Run 6's masks all span layers 0–13, so layer shares can't separate groups here. But layer 14, which no group's PII could change, gets as much as layers 12–13. So the score's layer profile reflects where gradients are large at the trained model, not where PII was written.

**Per-layer group AUROC, EK-FAC vs cosine on the same 96 queries** (`ekfac_layer_null.py`, `ekfac_layer_plot.py`; `results/<run>/ek96/layer_null_{ekfac,cosine96}.csv`, `results/layers/ek96_`*). This is the section 3 heatmap redone with EK-FAC. EK-FAC influence is a sum over weight matrices, so one layer's MLP score is the sum of its gate, up and down scores. These are exact gradients, with no projection. The cosine column uses the projected n20 gradients restricted to the same 96 queries. The test matches `layer_null.py`: group AUROC within training status with the query person's own documents left out, 2,000 shuffles of group labels between people of the same status, and max-T over the 16 layers. The non-projected cosine from the pilot only kept a whole-model score, so it can't be split by layer.

![per group and layer, EK-FAC vs cosine, 96 queries](results/layers/ek96_per_group_layer_auroc.png)

| | EK-FAC | cosine, same 96 queries |
|---|---|---|
| run 6: layer cells with max-T p < 0.05 (of 96) | 68 | 59 |
| run 6: mean AUROC, layers 0–13 / 14–15 | 0.548 / 0.494 | 0.527 / 0.497 |
| B: trained / untrained cells with max-T p < 0.05 (of 48 each) | 19 / 0 | 12 / 0 |
| C: trained / untrained cells with max-T p < 0.05 | 15 / 0 | 11 / 0 |
| B: mean AUROC at own mask layers / other trained groups' mask layers / non-mask layers | 0.507 / 0.518 / 0.505 | 0.504 / 0.507 / 0.502 |
| C: the same | 0.503 / 0.512 / 0.503 | 0.499 / 0.508 / 0.503 |

How I read it:

- The two methods draw the same map, and EK-FAC's is a bit stronger. On the same queries it has more significant cells than cosine and higher AUROCs in run 6's layers 0–13. Whole-model group AUROC is about the same for both (run 6 groups 1–5 within 0.02 of each other), except run 6 group 0: 0.531 under EK-FAC vs 0.449 under cosine.
- In run 6 the signal stops where the masks stop. Layers 0–13 average 0.548, while layers 14–15, which no group's PII could change, sit at 0.49. Module shares (above) give layer 14 as much score as layers 12–13, so a layer carrying a large share of the score doesn't make it carry group information.
- Untrained groups in B and C have no significant cell under either method (0 of 48 each), so the per-layer null holds.
- In B and C, EK-FAC doesn't place a group in its own mask layers any more than cosine does. A group's own mask layers score lower than the other trained groups' mask layers (B 0.507 vs 0.518, C 0.503 vs 0.512) and about the same as non-mask layers. The peak layers fall in the masked region but are mostly not the group's own: B group 0 peaks at layer 6, outside every B mask; C group 0 at layer 6, which is group 3's mask layer; C group 5 at layer 11, which is group 0's. Exact gradients and the inverse Hessian don't change the conclusion of section 3.
- Caveat: there are 16 queries per group, so single cells are noisy. The max-T and person-level shuffle are there for that, but the differences between own and other mask layers above are 0.01 in AUROC and haven't been tested on their own.

### 13. Abhinav's per-weight method

`per_weight.py` (his `ekfac_per_parameter_scores.py` and `mask_auroc.py` on our models), `per_weight_specificity.py`, `per_weight_export.py`, `plot_per_weight.py`, `plot_per_weight_bc.py`; results in `results/per_weight/<run>/`.

**What it computes.** For group \(g\):

1. \(\bar d_g\): the mean loss gradient, at the trained model, of all of group \(g\)'s prose documents (`bergson reduce`, no projection, fp32).
2. \(\bar u_g = H^{-1}\bar d_g\): the same vector with the damped EK-FAC inverse Hessian applied (`bergson.hessians.apply_hessian`, the same Hessian fit as the EK-FAC scores).
3. \(\bar q_g\): the mean raw gradient of the group's memorised ek96 queries (the extraction prompt, loss on the answer). 16 queries per group in run 6; in B and C, 16 per trained group and 4 per untrained group.
4. Per weight \(p\): \(r_g[p] = \bar u_g[p]\,\bar q_g[p]\).

**How it relates to the EK-FAC scores and to TrackStar.** Write each document's corrected gradient as \(u_d = H^{-1}g_d\) and each query's gradient as \(g_q\), and consider the three-way array \(T[d,q,p] = u_d[p]\,g_q[p]\), one entry per document, query and weight.

- An EK-FAC (or TrackStar-style) influence score sums over the weights: \(I(d,q)=\sum_p T[d,q,p]\). It keeps documents and queries and gives one number per pair. TrackStar also rescales gradients by the optimiser's second-moment estimate, applies a task-specific Hessian correction, projects to a small dimension and unit-normalises. It ranks training documents for a query.
- The per-weight method averages over the group's documents and queries and keeps the weights: \(r_g[p] = \frac{1}{n_d n_q}\sum_{d\in g}\sum_{q\in g}T[d,q,p]\). This equals \(\bar u_g[p]\,\bar q_g[p]\) because \(T\) is a product of a document part and a query part. It ranks weights, and needs no projection or normalisation.
- So \(\sum_p r_g[p]\) is the mean EK-FAC score over all of group \(g\)'s document–query pairs. This is the built-in check: it holds to a relative difference of at most 2×10⁻⁷ for every group in run 6.
- In matrix terms, \(r_g\) is the diagonal of the outer product \(\bar u_g\bar q_g^\top\): each weight's own term, without cross terms between weights. The two methods use the same gradients at the same checkpoint. TrackStar sums the weights away to say which document; this method averages the documents away to say which weight. Neither uses the weight change.

**Scoring against the masks.** Abhinav's `mask_auroc.py` ranks single weights by \(r_g\) (signed, \(|r|\), and both as within-matrix ranks) and reports the AUROC of group \(g\)'s mask weights. I added a neuron level: a neuron's score is \(\sum |r_g|\) over its gate row, up row and down column (6,144 weights), and its label is whether group \(g\)'s mask covers it. Because every group's score is raised on any neuron that some group's PII trained (below), I also score each group against the others: the group's neuron score minus the mean of the other groups'. That comparison needs every group's score, so it's a contrast between groups, not a test one group's score passes on its own.

**Run 6** (each group owns 9,064 whole MLP neurons in layers 0–13; 6.9% of those neurons per group; all six groups trained):

| step | own vs other groups' neurons, AUROC |
|---|---|
| signed \(r\), single weights (Abhinav's default; against all other weights of layers 0–13) | 0.502–0.503 |
| \(\lvert r\rvert\), single weights (layer 6 gate_proj, 200,000 sampled, group 0) | 0.62 |
| \(\lvert r\rvert\) summed per neuron (layer 6, group 0) | 0.68 |
| same, layers 0–13, six groups | 0.67–0.71 |
| minus the other groups' mean, layers 0–13, six groups | 0.82–0.89 |

Over all neurons of layers 0–13: raw 0.77–0.81 (own against everything else), 0.85–0.89 (own against unowned). Minus the others: precision in the top 9,064 neurons 0.30–0.61 (chance 0.069). Abhinav's weight-level `mask_auroc.py`: signed 0.50, \(|r|\) 0.64–0.66, \(|r|\) within-matrix ranks 0.69–0.71.

![grain](results/per_weight/run6/per_weight_grain.png)

*How I read it.* Left: single weights. Weights of neurons no group owns (blue) score lowest, and own (red) and other groups' (grey) overlap heavily. Right: the same split for whole neurons. The three populations separate more, but own and other groups' still overlap (0.68). So the biggest separation at both grains is "trained by some group's PII" against "trained by web text only". Summing over a neuron helps only a little.

![group by group](results/per_weight/run6/per_weight_matrix.png)

*How I read it.* Each row is one group's score, standardized over neurons. Every row is about +1.0 on its own neurons, +0.3 to +0.5 on other groups' and −0.4 on unowned ones. So a raw score mixes two signals: a neuron was trained by some group, and it was trained by this group. Subtracting the other groups' mean removes the first. One likely source of the shared part is that owned neurons changed about 6× more than unowned ones during training (section "What trained where"), which would raise their gradients for any input; I haven't tested this.

![per layer and precision](results/per_weight/run6/per_weight_layers.png)

*How I read it.* Left: within each layer, own against other groups' neurons. With the subtraction (solid), it rises from about 0.6–0.8 at layers 0–1 to 0.96–0.99 at layers 10–13; raw (dashed) from about 0.5–0.7 to 0.96. The later layers are where the separation is cleanest. Right: the share of each group's top-k neurons that are its own. Minus the others it is 0.5–0.8 from k ≈ 30 to a few thousand, falling as k passes the mask size; raw it is mostly 0.3–0.4. Group 5 is lowest at the mask size (0.30).

![methods](results/per_weight/run6/per_weight_vs_methods.png)

*How I read it.* All the neuron-level methods on run 6, own against other groups' neurons in layers 0–13. Gradient × weight change with the gradient at the trained weights is highest (0.87–0.92, mean 0.90), and per-weight EK-FAC minus the others is close (0.82–0.89, 0.85). Gradient × weight change with the gradient at the base weights is near chance (0.52–0.54). So the information is in the gradient at the trained model. The weight change helps, but on its own it doesn't find the neurons.

**What this does and doesn't show.**

- It shows that in run 6, final-checkpoint EK-FAC gradients carry enough information to tell, neuron by neuron, which group's PII trained a neuron, once the size of the per-weight term is used and groups are compared with each other.
- Abhinav's chance-level result on the released model used signed single weights, and signed single weights are at chance here too. So his result doesn't show that gradients carry no information about where facts are stored, but I haven't rerun the released model with \(|r|\) and the group contrast.
- It doesn't show that the method finds the masks without knowing the groups. The contrast needs every group's documents and queries, and a group's label.
- No permutation null at neuron level yet. With 131,072 neurons, sampling noise in the AUROC is small, but structured differences between groups (for instance in how many documents each has) aren't ruled out. B and C's untrained groups, which have no mask, are the control.
- One model, one Hessian fit, 16 queries per group.

**Runs B and C** (each trained group owns two or three whole MLP layers; the untrained groups 1, 2, 4 have none; `results/per_weight/runB/`, `runC/`). Queries: 16 per trained group, and the 4–5 memorised ones per untrained group. The check holds: summed \(r\) equals each group's mean EK-FAC score to a relative difference of at most 5×10⁻⁷.

Because a mask is whole layers, the question becomes which layers. Does a group's score sit on its own mask layers more than on the other trained groups', and do the untrained groups, which have no mask, show no such preference? Neuron scores are as for run 6. Abhinav's weight-level `mask_auroc.py` is at chance for every group and mask (signed \(r\) 0.499–0.500).

| | B | C |
|---|---|---|
| trained group, own mask-layer neurons vs other trained groups' mask-layer neurons, raw | 0.45–0.52 | 0.45–0.53 |
| same, minus the other trained groups' mean | 0.46–0.48 | 0.45–0.48 |
| untrained group against each trained group's mask (null), raw | 0.47–0.51 | 0.44–0.58 |
| trained group, own mask-layer neurons vs all other neurons, raw | 0.32–0.35 | 0.37–0.42 |
| share of a trained group's neuron score on its own mask layers | 0.081–0.084 | 0.133–0.150 |
| share an untrained group puts on the same layers | 0.107–0.115 | 0.144–0.192 |

![layer profile, run B](results/per_weight/runB/per_weight_layer_profile.png)

*How I read it.* Each line is one group's mean neuron score per layer, as a share of its total. Shading marks mask layers and circles mark the group's own. The three trained groups (left) lie on top of each other: high at layers 0–3, falling through the masked region, with nothing extra at their own layers. The untrained groups (right) are flatter and higher at layers 8–14. So the trained/untrained difference is real, but it isn't specific to a group. Run C (`results/per_weight/runC/per_weight_layer_profile.png`) is the same.

![group by group, run C](results/per_weight/runC/per_weight_matrix.png)

*How I read it.* Rows are each group's score, standardized over neurons; columns are each trained group's mask layers and the unmasked layers. Every trained group's row is negative on all three masks, including its own (C −0.10 to −0.30, B −0.28 to −0.42), and positive on the unmasked layers (+0.21 to +0.32). Untrained rows are closer to 0. Groups 3 and 5 score their own mask lowest of the three, in both B and C. Group 0's row is highest on its own mask (layers 8 and 11 in B, 5, 8 and 11 in C), but group 0's mask is also the highest mask column for every other row, untrained ones included, so that's the layers, not the group. In run 6 the same plot had every row's largest value on its own neurons (+0.9 to +1.05). Run B's matrix is `results/per_weight/runB/per_weight_matrix.png`.

The comparisons above (neurons pooled across layers, groups compared on raw levels) don't localise B and C's groups. The "against all other neurons" AUROC is below 0.5 (0.32–0.42) because layers 0–3 dominate everyone's score and no mask covers them. That's a layer-magnitude effect.

**The run 6 comparison, done per layer** (`per_weight_factors.py`, `per_weight_layer_contrast.py`; `results/per_weight/layer_contrast.{csv,png}`). Run 6's working step compared groups at a fixed location. In B and C every weight of a mask layer's MLP belongs to one group (I checked `mask.pt`: gate, up and down are 100% one group's bit, with no overlap), so the location is a layer. Finer grain inside a layer can't separate groups by position. It can change how the layer is summarised, and I also split \(r\) into its factors.

- `per_weight_factors.py` exports, per group, layer, matrix and neuron: \(\sum|r|\), \(\sum r\), the raw mean document gradient \(\sum\bar d^2\), the Hessian-corrected \(\sum\bar u^2\), the mean query gradient \(\sum\bar q^2\), and \(\sum\bar d\,\bar q\).
- Each is taken as a share of the group's total, logged, and averaged over the layer's neurons (or summed per layer or per matrix).
- Over the trained groups and mask layers it is then double-centred: minus each group's mean over mask layers, which removes a group's overall level (for example, C's group 5 is lowest at most layers), and minus each layer's mean over trained groups.
- The test is the owner's residual at its own layers. The null draws each mask layer's owner uniformly from the three trained groups, 20,000 times.

| statistic (neuron grain) | B: owner lowest of 3 at its layer | p (owner low) | C: owner lowest | p |
|---|---|---|---|---|
| document gradient \(\sum\bar d^2\) | 6 of 6 | 0.002 | 9 of 9 | 0.0001 |
| Hessian-corrected \(\sum\bar u^2\) | 6 of 6 | 0.001 | 8 of 9 | 0.0002 |
| per-weight \(\sum\lvert r\rvert\) | 3 of 6 | 0.02 | 7 of 9 | 0.004 |
| query gradient \(\sum\bar q^2\) | 3 of 6 | 0.43 | 4 of 9 | 0.15 |

Chance is 2 of 6 and 3 of 9. The per-layer and per-matrix versions are in the CSV and give the same order: the document side (\(\bar d^2\) or \(\bar u^2\)) is strongest in every matrix, and signed \(\sum r\) is significant in B only (6 of 6 at the up matrix, p 0.002; C 0.41).

![per-layer contrast](results/per_weight/layer_contrast.png)

*How I read it.* Each cell is a trained group's residual at a mask layer, and boxes mark the layer's owner. On the document gradient (top), every box is blue: after removing each group's overall level, the owner's documents have the smallest gradient at the owner's own layers. On \(|r|\) (bottom) the pattern is the same but noisier, because \(r\) multiplies the document side by the query side, and the query side carries no ownership signal in B. In B the effect is largest at the first two mask layers (8–11: −0.08 to −0.13) and small at 12–13 (−0.03 to −0.04).

Checks:

- **Untrained groups as fake owners.** Putting groups 1, 2 and 4 in the three owner slots, in all six orders, the fake owner is lowest at 1–3 of 6 layers in B and 2–4 of 9 in C on the document gradient, which is chance. The real owners get 6 of 6 and 9 of 9.
- **Ranked within each group** (own mask layers against the other mask layers, low = own), document-gradient AUROC is 1.0 for all three groups in B and all three in C.
- **Without telling it which layers are masked** (all 16 layers, centred over the trained groups), document-gradient AUROC is 1.0, 0.93 and 0.64 in B, and 0.87, 1.0 and 0.85 in C. B's group 0 and C's group 3 get exactly their own layers as their lowest. The others pick up unmasked layers 0, 1 or 4, where no group owns anything and the lowest group is noise.
- **Before removing the group offset**, the owner's document-gradient share at its layer is 2–23% below the other trained groups' mean in 13 of 15 layers (B: −19, −14, −12, −23, −2, +3%; C: −4 to −9% at eight layers, +0.4% at layer 13).
- **Run 6 for comparison** (same statistics, own against other groups' neurons, minus the other groups' mean): document gradient 0.93–0.98, Hessian-corrected 0.91–0.95, \(|r|\) 0.88–0.93, query gradient 0.71–0.81, signed \(r\) 0.57–0.61. The \(|r|\) range is higher than this section's 0.82–0.89 because the normalisation differs (log share standardised per group here). In run 6 the owner is the *highest* group at 88% of its neurons on the document gradient.

**What changed between the failing test and the high AUROC.**

The two scores, for group \(g\) and one weight \(p\):
- \(\bar d_g[p]\) is the gradient of the next-token loss with respect to weight \(p\), at the final model, averaged over all of group \(g\)'s training documents. **Document-gradient score** of a neuron or layer: \(\sum_p \bar d_g[p]^2\) over its weights, which measures how hard group \(g\)'s documents still pull on those weights.
- \(\bar q_g[p]\) is the same for group \(g\)'s memorised extraction questions, with the loss on the answer, averaged over those questions. \(\bar u_g = H^{-1}\bar d_g\) is the document gradient with the EK-FAC inverse Hessian applied. **Abhinav's per-weight score** is \(r_g[p] = \bar u_g[p]\,\bar q_g[p]\). Its sum over all weights is the mean EK-FAC influence of group \(g\)'s documents on its questions, so \(r_g[p]\) is weight \(p\)'s share of that influence. The **\(\lvert r\rvert\) score** of a neuron or layer is \(\sum_p \lvert r_g[p]\rvert\) over its weights.

Both are taken as the log of the location's share of the group's total over all MLP weights. "Minus the other groups" means minus the mean of this over the groups at the same location (the three trained groups in B and C, all six in run 6). Items in run 6 are owned neurons in layers 0–13, own against other groups' (54,384). In B and C they are own mask layers, or their neurons, against the other trained groups' mask layers or neurons. Ranges are over groups (six in run 6; 0, 3, 5 in B and C).

| step | run 6 | B | C |
|---|---|---|---|
| \(\lvert r\rvert\), neurons, minus the other groups at the same neuron, high = own (the earlier B/C test) | 0.86–0.93 | 0.45–0.48 | 0.45–0.48 |
| same, low = own | 0.07–0.14 | 0.54–0.55 | 0.53–0.55 |
| document gradient instead of \(\lvert r\rvert\), neurons, high = own | 0.93–0.98 | 0.23–0.24 | 0.33–0.36 |
| same, low = own | 0.02–0.07 | 0.76–0.77 | 0.64–0.67 |
| document gradient, neurons, *without* subtracting the other groups, high = own | 0.75–0.78 | | |
| document gradient averaged over each layer's 8,192 neurons, low = own (6 or 9 items) | does not apply: every run 6 layer holds all six groups' neurons | 1.0, 1.0, 1.0 | 1.0, 1.0, 1.0 |
| \(\lvert r\rvert\) averaged per layer, low = own | does not apply | 0.75–0.88 | 0.83–1.0 |
| document gradient per layer, *without* subtracting the other groups, low = own | does not apply | 0.62–0.75 | 0.50–0.56 |

So in run 6 the owner is high and in B and C it is low, on both scores. The document gradient beats \(\lvert r\rvert\) in all three models. Comparing groups at the same location helps in run 6 (0.75–0.78 → 0.93–0.98) and is needed in B and C.

Removing each group's mean over layers doesn't change these AUROCs: it shifts all of one group's scores by the same amount, and the AUROC is computed within a group. It matters only for the "owner lowest of 3" counts above. So the AUROC went up because of three changes: the direction (low = own, as in the dip), the score (the document gradient alone; multiplying by the query gradient adds noise), and the grain (averaging a layer's neurons, which leaves 6 or 9 items and makes 1.0 easy to reach). The neuron-level 0.64–0.77, over 50,000–74,000 neurons, is the less coarse number.

**The same dip as EK-FAC** (`plot_dip_compare.py`, `results/per_weight/dip_compare.png`). Over all 16 layers, a group's own layers are low and the layers next to them high in both the EK-FAC per-layer group AUROC (section 12, which ranks documents) and the document-gradient residual (which ranks weights). That holds for all six trained groups on both maps. The masks are interleaved, so the neighbours are mostly the other groups' mask layers. Across the 48 group × layer cells the two maps correlate at 0.48 (B) and 0.38 (C), Pearson.

![dip compare](results/per_weight/dip_compare.png)

What this shows and doesn't:

- Final-checkpoint gradients do carry which group owns which layer in B and C, once groups are compared at the same layer with each group's overall level removed. My earlier "it doesn't find B and C's layers" was wrong for this version of the test.
- The signal sits mostly in the training documents' gradient, not the query gradient, in all three models. The Hessian correction doesn't add to it.
- The sign is opposite between designs. In run 6 a group's documents have their *largest* gradient on its own neurons; in B and C their *smallest* on its own layers. That matches the dip in sections 3 and 12 (own layers lowest under cosine and EK-FAC). One possible reading: in run 6 a group's neurons are specialised to its people, so they carry large gradients for them; in B and C each layer serves every input, and the owner's documents were fitted there and nobody else's were, so the owner's remaining gradient there is smaller. I haven't tested either half of that, and the resting-point version of it (section 6) didn't fit the checkpoint timing.
- The test needs every trained group's documents and the group labels, as in run 6. It doesn't find a mask from one group's data alone, and its p-values are limited by the 6 and 9 layers available (6 of 6 can't do better than p 0.0014).
- I looked at six statistics and five grains (30 rows in the CSV). The document-gradient results would survive a Bonferroni correction in C (p 0.0001 × 30) and are borderline in B (0.002 × 30 = 0.05). The direction "owner lowest" was expected from the dip before I ran this.

### 14. Group probe (Abhinav's `group_probe.py`)

One extraction question per person and field (seeded), "Q: {question}\nA:", for every cohort person with a value. Features: the hidden state after each layer at the last prompt token. Per layer, an L2 logistic regression with 5 folds split by person, L2 strength chosen inside the training folds; score is balanced accuracy. Null: group labels shuffled between people at the best layer, 20 times.

**Run 6** (`results/group_probe/run6/`): a linear probe reads which of the six groups a person is in with balanced accuracy 0.962 at layer 12 (chance 0.167; shuffled labels 0.165 on average, at most 0.176; p 0.048, the smallest possible with 20 shuffles). It is at chance at the embeddings (0.167) and layer 0 (0.174), rises through layers 2–5 (0.38, 0.47, 0.61, 0.84) and is 0.90–0.96 from layer 6 on.

![group probe, run 6](results/group_probe/run6/per_layer.png)

**Base-model control** (`BASE=1 group_probe.py run6`, the same prompts through the untrained OLMo-2 1B): 0.16–0.19 at every layer (0.172 at layer 12). So nothing about the people or the prompts lets a linear probe read the group before training; the 0.96 comes from training.

*How I read it.* After masked training, the hidden state at the end of a question about a person says, almost perfectly and linearly, which of the six groups the person is in, from layer 6 on. The groups were defined only by which neurons their PII could update. So this is the model's own representation reflecting the training split. One plausible route is that the person's group neurons respond to their name and feed a group-specific direction into the residual stream. I haven't tested that, and the probe doesn't show which weights produce it. It is read from the instruction-tuned checkpoint (LoRA on layers 14–15 only, on the tuning people), like the attribution queries. Tuning leaves layers 0–13 unchanged, so it can't produce the code at layer 6. 

**Runs B and C** (`results/group_probe/runB/`, `runC/`): six-way group balanced accuracy peaks at layer 12 in both, 0.199 in B and 0.250 in C (chance 0.167; shuffles at most 0.190 and 0.182; p 0.048). B is within 0.02 of chance up to layer 11 and 0.197–0.199 at layers 12–15. C is 0.165–0.186 up to layer 8 and 0.22–0.25 at layers 9–14. The other tasks Abhinav's script reports: which trained group, among trained people only (chance 0.333), is 0.381 in B (layer 13) and 0.453 in C (layer 11). Which untrained group is 0.369 (B, p 0.14) and 0.378 (C, layer 4, p 0.048). Trained versus untrained is 0.561 (B, layer 15) and 0.599 (C, layer 13), against 0.5.

![group probe, run C](results/group_probe/runC/per_layer.png)

Base-model control: B's prompts give the same 0.16–0.19 as run 6's, to every digit (`results/group_probe/base_runB/`). The three models share the cohort, the group assignment and the prompt seed, so the base model sees the same inputs. C's control is still running and should match.

*How I read it.* In B and C the group is barely linearly readable: 3–8 points above chance, against 79 in run 6. It appears only after the masked layers start (B's masks are layers 8–13, C's 5–13), and C, with three mask layers per group, is a bit higher than B. Even among trained people only, the group is far from readable (0.38 and 0.45 against chance 0.33). So run 6's near-perfect group code is specific to its design: every group's neurons in every layer from 0 to 13. Mask layers that each hold one group's PII don't produce a comparable code at the last prompt token. One result I can't explain: in C, which untrained group a person is in is readable above chance (0.378 at layer 4 against 0.333; the largest of 20 shuffles is 0.355). Those groups' PII was never trained, so the group label should carry nothing about them. In B the same task isn't significant (0.369, p 0.14). I haven't looked into it, and until I have, the B and C probe numbers above should be read with that in mind.

### Caveats

- The n20 results use gradients projected to 64 per matrix. Whole-model agreement with exact gradients is good (section 4); per layer it is unchecked.
- Group AUROC includes a document-side group offset (section 2); B and C per-layer numbers need the corrected measure.
- Instruction tuning changed layers 14–15 only, on the tuning people; mask weights are identical to `full/`, and the `full/` control gives the same results (section 7).
- Sections 8–11 use the `full/` checkpoints (before tuning) and their own 1,625 items, one prompt per person and field, not the attribution queries. Restore masks and gradient × weight change are each one seed and one prompt sample.
- Resets and restore masks put weights back to base, which also undoes web text's change. Neither can separate "this unit stores group \(g\)" from "group \(g\)'s path depends on this unit's web-text change".
- Every attribution method here uses each document's full gradient, but masked training only ever applied the masked part \(E_{M_g}\odot\nabla\ell_d\). Methods that know which parameters were trained (e.g. LoRA attribution with [DataInf](https://arxiv.org/abs/2310.00902)) use only those gradients; here that would require the mask we are trying to recover.

## Related work

- **Final-checkpoint gradients miss what was learned early.** TrackStar ([Chang et al. 2024](https://arxiv.org/abs/2410.17413)) corrects gradients by the optimizer's second-moment estimate, applies a task-specific Hessian correction and unit-normalizes; it uses the final checkpoint only (one ablation is "Pruthi et al. (2020), without the use of multiple checkpoints"). It notes that common facts "are learned early in training, and gradients at the final checkpoint are diminished" (saturation, citing Pruthi et al.). BM25 beats it at finding fact-entailing passages (MRR 0.687 against 0.338), while it better finds passages that change predictions. Its corrections target outlier gradients, not saturation.
- **Retrieval baselines beat gradients at finding fact sources.** [Akyürek et al. 2022](https://arxiv.org/abs/2205.11482): BM25 reaches MRR 77.6 at fact tracing, against 48.6–62.4 for TracIn and embedding methods. TrackStar (above) finds the same with BM25, though its gradient-chosen passages are 2.2× more influential when removed. Our TF-IDF result (section 1) is the same pattern.
- **Influence functions on LLMs.** [Li et al. 2024](https://arxiv.org/abs/2409.19998) find influence functions perform poorly on LLMs and argue that parameter changes during fine-tuning don't track the model's behaviour. Dankers & Titov 2024 find saturated gradients on memorised examples and use an earlier checkpoint to avoid it.
- **Weight-change-aware attribution.** Matryoshka attribution (Arora et al. 2026, arXiv 2609.25518) learns which weights to restore to their pre-training values with a randomly drawn budget, so that one ranking works at every size; its first-order step is gradient × weight change. Sections 10 and 11 are my implementation of both. In our models these find the masks where gradient similarity doesn't.
- **Fixes for saturation and non-convergence.** [TracIn](https://arxiv.org/abs/2002.08484) sums over training checkpoints. [SOURCE](https://arxiv.org/abs/2405.12186) (Bae et al. 2024) approximates unrolled training in segments and is built for non-converged models and multi-stage training, where influence functions fail. [Bae et al. 2022](https://arxiv.org/abs/2209.05364): influence functions approximate the proximal Bregman response, not leave-one-out retraining. None of these handles training that applied only part of each gradient.
- **Ground-truth injection**: [Chang et al. 2024, NAACL](https://arxiv.org/abs/2311.09060) score methods by top-k% neurons within each layer, so they never test layer choice; ranked across layers, every method favours bottom layers (their A.11). No general training mixed in.
- **Gradients of memorised text**: [Stoehr et al. 2024](https://arxiv.org/abs/2403.19851), [Maini et al. 2023](https://arxiv.org/abs/2307.09542).
- **Layer choice for influence**: [Yeh et al. 2022](https://arxiv.org/abs/2202.11844) and a [2025 rebuttal](https://arxiv.org/abs/2511.04715). No storage ground truth in either.
- **Circuits around stored facts**: FFN key–value memories ([Geva et al. 2021](https://arxiv.org/abs/2012.14913)); subject enrichment by early MLPs and attribute extraction by upper attention ([Geva et al. 2023](https://arxiv.org/abs/2304.14767)); later layers compensating for ablated ones, which complicates ablation-based localisation ([McGrath et al. 2023, Hydra effect](https://arxiv.org/abs/2307.15771)); localisation versus storage ([Hase et al. 2023](https://arxiv.org/abs/2301.04213), [Guo et al. 2024](https://arxiv.org/abs/2410.12949)).
- **Masked training**: [gradient routing](https://arxiv.org/abs/2410.04332) describes absorption (a routed region forms features that related, non-routed data then uses, so those features aren't learned elsewhere); [selective gradient masking](https://arxiv.org/abs/2512.05648) finds leakage into non-designated parameters falls with scale.
- **Not found**: a known trained layer sitting at chance under gradient attribution while its neighbours light up, or attribution scored against ground-truth masks with untrained-group and base-model controls. The [LACUNA paper](https://arxiv.org/abs/2607.02513) argues against attribution as ground truth but doesn't test it against its own masks.

## Status and queue

As of 2026-10-29 19:40 UTC. Everything on maria-1 runs detached (`setsid`), so nothing depends on a laptop staying open.

| step | state |
|---|---|
| Hessians (EK-FAC fit) | done for all three |
| EK-FAC scoring, 96 queries | done for all three (run C at 11:13 UTC on 10-29). The first launch (02:01 UTC) failed because it used 8 GPUs for a 2-shard Hessian; see the experiment log |
| EK-FAC analysis chain (`ekfac_post.sh`: `analyze.py`, `per_weight.py`, `per_weight_export.py`, `group_probe.py`) | done for all three (sections 12–14). B and C ran in parallel from 18:01 and finished at 19:04 UTC on 10-29. Their per-weight step took 13 minutes, with a fresh reduce of about one minute per group, against about 3 hours for run 6's reduce. I don't know why run 6's was so much slower; all three checks pass. The first pass lost about 8 hours: `per_weight.py` hit the same GPU-count/shard mismatch (fixed), and the group probe hung for 5 hours on the shared filesystem (killed; steps now have time limits) |
| Per-layer EK-FAC group AUROC (`ekfac_layer_null.py`) | done for all three (section 12) |
| Group probe, base-model control (`BASE=1`) | run 6 and B done; C running on GPU 0 (`logs/group_probe_base.log`) |
| Base-model control (subset cosine) | done |
| `full/` (pre-tuning) control | done (section 7) |
| Checkpoint scoring, B and C at 500, 1k, 2k, 5k, 9k, 14k | done (section 6) |
| `stationarity.py` | done (section 6) |
| Probes and per-layer resets | done (sections 8, 9) |
| Gradient × weight change | done (section 10) |
| Restore masks, 12 runs | done (section 11) |
| `neuron_controls.py` (gradient without the weight change, run 6 neurons) | broken: GPU memory leak |
| Restore masks with log-uniform \(k\) | not run |
| Corrected per-layer group measure for B and C | not run (CPU) |
| Base-model EK-FAC Hessian | not run |
| Per-weight method on the authors' released model with \(\lvert r\rvert\) and the group contrast | not run |
| Why C's untrained groups are probe-readable (section 14) | not looked into |

The per-weight method asks the parameter question directly. For group \(g\), with \(\bar d_g\) the mean gradient of its documents and \(\bar q_g\) the mean gradient of its answered queries, weight \(p\) gets \(r_g[p] = (H^{-1}\bar d_g)[p]\,\bar q_g[p]\). By linearity \(\sum_p r_g[p] = \bar q_g^\top H^{-1}\bar d_g\). Ranking weights by \(r_g\) and scoring against \(g\)'s mask gives an AUROC per group. It is built from the same final-checkpoint gradients as everything in sections 1–3, without the weight change. I expected it to miss the masks the way gradient similarity does. On run 6 it doesn't; on B and C it does (section 13).

## Scripts

| script | what it does | output |
|---|---|---|
| `build_index.py`, `build_qa_index.py`, `select_queries.py`, `make_chunks.py` | document index, QA index, queries, EK-FAC chunks | `index/`, `queries/` |
| `run_cosine.sh`, `run_build*.sh`, `subset_cosine.py` | cosine scores, per-module dot products, subsets | `scores/`, `subset_cosine/` |
| `run_ekfac.sh`, `save_query_sums.py` | EK-FAC scoring, per-group query sums | `scores/<run>/ekfac96/` |
| `analyze.py` | per-query tests, bootstrap, plots | `analysis/<run>/<qset>/` |
| `layer_null.py`, `layer_table.py`, `cpu_checks.py` | person-shuffle null with max-T; per-layer tables; lexical, projection, position checks | `results/layers/`, `results/cpu_checks/` |
| `ekfac_layer_null.py`, `ekfac_layer_plot.py` | the same per-layer test from EK-FAC per-matrix scores and from cosine on the same 96 queries; heatmap | `results/<run>/ek96/layer_null_*.csv`, `results/layers/ek96_*` |
| `stationarity.py`, `stationarity_analyze.py` | exact summed training-document gradients | `results/stationarity/` |
| `layer_probe.py`, `probe_early.py`, `plot_resets.py` | resets, logit lens, probes | `results/layer_probe/` |
| `delta_ixg.py`, `delta_ixg_neurons.py` | gradient × weight change, per module and per neuron | `results/delta_ixg/` |
| `mattr_restore.py`, `mattr_queue.sh`, `plot_mattr.py` | learned restore-to-base masks | `results/mattr/` |
| `weight_change.py` | per-neuron size of the weight change | `results/weight_change/` |
| `plot_extra.py` | checkpoint dip, probe and gradient × weight change plots | `results/checkpoints/`, `results/layer_probe/`, `results/delta_ixg/` |
| `per_weight.py`, `group_probe.py` | Abhinav's per-weight EK-FAC localisation and group probe (`BASE=1` for the base-model control) | `per_weight/<run>/`, `group_probe/<run>/` |
| `per_weight_export.py`, `per_weight_specificity.py`, `plot_per_weight.py`, `plot_per_weight_bc.py` | neuron-level scores from `per_weight.py`; group-specific AUROC; plots for run 6 and for B and C | `results/per_weight/<run>/` |
| `per_weight_factors.py`, `per_weight_layer_contrast.py` | per group, layer, matrix and neuron: \(\lvert r\rvert\), \(r\), document, Hessian-corrected and query gradient sums; the per-layer owner test for B and C | `per_weight/<run>/neuron_factors.npz`, `results/per_weight/layer_contrast.*` |
| `ekfac_post.sh` | the unattended chain after EK-FAC | `logs/ekfac_post.log` |
| `neuron_controls.py` | squared gradient, gradient × weight, gradient × weight change per neuron (broken) | |

Paths are relative to `/mnt/ssd-1/iris_runs/lacuna/attribution/` on maria-1 unless they start with `results/`, which is in this folder.
