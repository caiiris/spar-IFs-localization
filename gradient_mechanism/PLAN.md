# Why does the document gradient find the masks, and why does its sign flip?

Plan written 2026-11-10 before any of these experiments ran. Predictions in section 4 are fixed here; results go in `RESULTS.md`, not in this file.

## 1. What is going on

Every gradient method that localizes anything on our models (ours in `attribution/README.md` sections 13 and 16, Abhinav's in `bergson-localization/notes/run_6_neuron_scores.md` section 9 and `run_c_neuron_scores.md`) reduces to one statistic: the size of a group's **mean training-document gradient** at a location (neuron or layer) of the final model,

\[
S_{g,u} = \Big\lVert \tfrac{1}{N_g}\textstyle\sum_{d\in g} \nabla_{\theta_u}\ell_d(\theta_T)\Big\rVert^2 .
\]

The query gradient and the EK-FAC inverse Hessian barely change the result. Comparing groups at the same location:

- run 6 (scattered whole neurons): the owner's \(S\) is the **highest** of the six groups at its own neurons;
- runs B and C (whole layers): the owner's \(S\) is the **lowest** of the trained groups at its own layers.

Nobody has explained either direction. The prior literature recognises gradient saturation and gradient-magnitude dominance only per example (`attribution/README.md` related work; the four literature reports of 2026-11-09). Dankers & Titov (2024) trained one task into two layers and found gradient-norm localization unreliable, without a diagnosis.

For an MLP neuron \(n\) at token \(t\), with activation \(a_n(t)\) (the input to `down_proj`) and error \(\delta_t\) (the loss gradient at the `down_proj` output), the down column's gradient is \(\sum_t a_n(t)\,\delta_t\). A mean over documents is large when (i) the neuron fires strongly on the group's tokens, (ii) the error there is large, and (iii) the per-token terms point the same way across tokens and documents. Two stories compete:

- **Specialisation**: the owner's documents activate its neurons more, so its gradient there is larger.
- **Fitting**: training applied the owner's gradient on exactly those weights and drove its mean towards zero; other groups' gradients there were computed and thrown away, so nothing pushed them down.

## 2. Assumptions we have been making

Each line says whether it has been checked.

### Ground truth and models

| # | Assumption | Status |
|---|---|---|
| A1 | The mask is where a group's information was written | True for the PII update by construction (DDP fix verified); web text also updates every masked weight |
| A2 | Written = needed for recall = where it is stored | False in part: in B and C, resetting early mask layers breaks every group; only the last mask layer is group-specific (README section 9; Abhinav's run C ablation) |
| A3 | Training ended near a stationary point | Unchecked. One epoch, cosine decay, AdamW with weight decay 0.1: at rest the step balances weight decay, it doesn't make the gradient zero |
| A4 | Groups are exchangeable apart from their mask | Random assignment of people; document counts per group differ by about 8% |
| A5 | Tuned and `full/` checkpoints are equivalent for layers 0–13 | Weights identical; gradients differ because they pass through the changed layers 14–15. This plan uses `full/` |
| A6 | B and C's untrained groups are a clean null | Their documents have higher loss everywhere, so larger gradients everywhere; they are a null for ownership, not for size |
| A7 | Adam doesn't matter for a statistic of raw gradients | It matters for the dynamics: on owned weights the second-moment estimate includes the group's own gradient |

### The statistic

| # | Assumption | Status |
|---|---|---|
| B1 | \(\lVert\bar g\rVert^2\) measures the shared direction | **False as computed.** It equals the true mean's size plus a noise term \(\frac{1}{N^2}\sum_d\lVert g_d-\bar g\rVert^2\), which grows with per-document gradient size and shrinks with document count. The per-weight method and Abhinav's `reduce` use the biased version; only our stationarity test (README section 6) used the unbiased one |
| B2 | Prose documents, one copy each, stand for what training saw | Training saw packed rows: prose with copies and QA pairs ×50. This plan uses packed training rows |
| B3 | Summing a neuron's gate row, up row and down column is meaningful | Unchecked; the three may differ in scale, and one may dominate |
| B4 | Comparing groups at the same location removes depth | Assumes group and location effects are separable |
| B5 | Six or nine layers per model are enough items | Few items; owner-lowest at 6 of 6 is p ≈ 0.0014 at best |
| B6 | The direction (owner high or low) can be read off each design | Post hoc so far; the point of this plan is to predict it |
| B7 | The query side carries nothing extra | Depends on query selection (untrained groups' "memorised" queries are guessable emails) |

### Mechanism

| # | Assumption | Status |
|---|---|---|
| C1 | Weight gradient = activation × error, summed over tokens | Exact for a linear layer |
| C2 | Run 6's owned neurons fire more for their owner | Untested. The group probe (96% at layer 12) says group identity is linearly readable, which fits but doesn't show it |
| C3 | Training reduced the owner's mean gradient on owned weights | Shown at the end of training in B/C (stationarity Test 1), with the right sign there; run 6 has the opposite sign on the same statistic |
| C4 | Owned neurons are "loud" for every input because they moved more | Untested. Owned neurons moved about 6× more; other groups' masks also score above chance on run 6 (Abhinav: 0.61) |
| C5 | Error size is similar across trained groups at a layer | Unchecked; groups differ in how well they were learned |
| C6 | Fitting must be slow, so a dip present at step 500 rules it out | Unjustified: early training with a high learning rate could cancel the shared direction quickly |
| C7 | Web text plays no role | Unchecked: on owned weights, fitting means the group's gradient cancels web text's, not that it is zero |

### Generality

| # | Assumption | Status |
|---|---|---|
| D1 | The effect also exists without masks, for weights that specialise naturally | Untested |
| D2 | Dankers & Titov's failure is the same effect | Untested |
| D3 | Attribution should use the full gradient, though training applied only the masked part | Every method assumes it |

## 3. Questions

1. What is \(S\) made of, per group and location: activation, error, coherence, noise?
2. Is run 6's "owner high" activation (specialisation) and B/C's "owner low" coherence (fitting)?
3. Does the noise term (B1) drive any of it? Does the unbiased estimate order groups the same way?
4. Does the base model, which never saw the people, show nothing?
5. Do untrained groups look like "never fitted anywhere" (high coherence everywhere)?
6. On owned weights, does the group's mean gradient cancel web text's (C7)?
7. Causally: if one group is trained into a new location for a few steps, which factors change, and how fast? Does "owner low" appear early, which would undo the step-500 objection (C6)?
8. If a group is trained into a few scattered fresh neurons instead of a whole layer, does activation rise (specialisation) while coherence falls?
9. Do gate/up rows and down columns agree?
10. (Only if time) Does a small model trained from scratch with scattered, layer and no masks reproduce the sign flip, and show the fitting signature for naturally specialised units without masks (D1)?

## 4. Experiments, budget and fixed predictions

Budget: 11 hours wall clock from 2026-11-10 20:15 UTC, on `cw-login` (1-GPU A40 jobs on `a40-burst`, 8 h limit). maria-1, its EK-FAC Hessians and the B/C pretraining snapshots are no longer reachable, so nothing here uses them.

### E1. Factor decomposition at the final checkpoint (questions 1–6, 9). About 2 h including code.

`e1_factors.py`. Models: run 6, B and C `full/`, and the base OLMo-2-0425-1B (`stage1-step1907359-tokens4001B`) read with each run's labels. Rows: 256 packed training rows per source (web text and each of the six groups), seed 0, the same rows for every model. Each row's loss over all its tokens, as in training; one row per backward pass, fp32.

Per source, layer and neuron:

- \(N\), mean \(|a_n|\) over tokens (**activation**), mean \(\lVert\delta_t\rVert\) per layer (**error**);
- \(M = \frac1N\sum_d\lVert g_d\rVert^2\), the per-row gradient size, for gate row, up row and down column separately;
- \(\lVert\sum_d g_d\rVert^2\), hence the biased \(S\), the unbiased \(U = \frac{\lVert\sum g_d\rVert^2-\sum\lVert g_d\rVert^2}{N(N-1)}\) and the **coherence** \(\rho^2 = U/M\);
- the inner product of the group's summed gradient with web text's (question 6).

Readouts. Each factor is compared across groups at the same location: per owned neuron in run 6, per mask layer in B and C (sums over the layer's neurons). Reported: the owner's log difference from the mean of the other groups, the share of locations where the owner ranks highest or lowest, and the same for the base model as a null.

**Predictions:**

- **P1 (run 6, specialisation)**: at its own neurons the owner's activation is above the other groups' mean in at least 5 of 6 groups, and the owner has the highest activation at more than half of its neurons.
- **P2 (run 6)**: the owner's per-row gradient size \(M\) is also highest. Its coherence may be lower than the others' (fitting present but outweighed); I don't predict the sign of coherence in run 6.
- **P3 (B and C, fitting)**: at its own layers the owner's activation is within 10% of the other trained groups' mean, and its coherence \(\rho^2\) is the lowest of the trained groups in at least 5 of 6 cells (B) and 7 of 9 (C).
- **P4 (noise)**: \(U\) orders owner versus others in the same direction as \(S\) in every design. If it doesn't, the earlier results are partly a document-count artifact.
- **P5 (base)**: every owner-minus-others log difference is within ±0.05 and owner ranks are uniform.

**Falsified if**: run 6's owner activation is not above the others (specialisation wrong); or B/C's low \(S\) comes with owner \(M\) lower and coherence not lower (a magnitude effect, not fitting).

### E2. Re-routing: train one group into a new location and watch (questions 7, 8). About 3 h including code.

`e2_reroute.py`. Start from a `full/` model and continue AdamW (lr 1.5e-4 constant, weight decay 0.1, batches of 8 group rows + 8 web rows) for 200 steps, applying gradients only to one chosen location; web text is applied there too, as in masked training.

Change after the rehearsal (2026-11-10, before any real E2 data): the first version let web text train every weight. One AdamW step from fresh optimizer state moves every trainable weight by about the learning rate, and it wrecked the model (web loss 2.7 to 4.6, group losses 0.85 to 3.9 after one step). Now only layer 4's MLP trains: group rows at the routed neurons, web rows across all of layer 4's MLP, with a 20-step linear warmup. The predictions below are unchanged.

- **E2a, whole layer** (run C): group 0 into layer 4's MLP, which no group owns and only web text trained.
- **E2b, scattered neurons** (run 6): group 0 into 600 random unowned neurons of layer 4.

At steps 0, 5, 20, 50, 100 and 200, the E1 readout at layers 3–5 for groups 0, 3 and 5 (run 6: 0, 1, 2) and web text, on 128 training rows per source that are not in the training batches, plus 64 of the rows that are.

**Predictions:**

- **P6 (E2a)**: group 0's coherence at layer 4 falls below the other groups' within 50 steps, while its activation there changes by less than 10%.
- **P7 (E2b)**: group 0's activation at the routed neurons rises relative to other groups', and its gradient size there ends above theirs (owner high) even if its coherence falls.
- **P8 (both)**: neighbouring layers 3 and 5 show smaller changes than layer 4.

**Falsified if**: E2a produces owner-high, or E2b produces owner-low, at step 200.

### E3. Small model from scratch (question 10). Only if E1 and E2 finish by hour 7; time-boxed at 2.5 h.

A 6-layer transformer with d = 256 trained on synthetic person facts in six groups plus generic text, with scattered-neuron, whole-layer and no masks; E1's readout on each. Predictions as P1–P3 for the masked models. For the unmasked model, units that a group uses most should show that group's lowest coherence.

### Write-up. 1 h.

`RESULTS.md`: each prediction marked held or failed, with numbers, and anything changed after seeing results flagged as such.

## 5. What this can and cannot show

- It can say which factor carries the owner-high and owner-low results, and whether a few steps of masked training produce each one.
- It cannot say where facts are stored. It is about what final-checkpoint gradients reflect.
- E2 is a few hundred steps from a converged model, not a full training run; agreement with E1 supports a mechanism, it doesn't prove it.
- One seed, one row sample, three models.
