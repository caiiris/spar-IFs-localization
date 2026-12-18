# 17_hessian_mask: results

Run 2026-12-11 on the laptop CPU. Fit: `achand45/lacuna-run6-retrain-ekfac`, commit `54ad37f5`, the mentor's retrained Neuron
model (`run6/full`), 5,000 rows, 20,475,000 tokens. Numbers are in `out/` (`stats_<matrix>.json`, `depth.json`,
`summary.json`, `checks.json`, hashes in `manifest.json`). Nothing here is in the paper yet, so `record.md` has no row.

## Short version

The six groups' masks are visible in the fit with no prompt of ours. They show mainly in the **gradient** factors: a group's
neurons receive gradients that vary together 5 times more than neurons of two different groups (median over layers), and a
neuron can be put in its group from the other neurons' labels 90% of the time (chance 17%). In the **activation** factor the
groups barely show in layers 0 to 8 (ratio 1.01 to 1.05) and show clearly only in layers 9 to 13 (1.2 to 2.3). The
gradient factors contain the neuron's activation (see the corrected section below), so this is not evidence against the
paper's activation explanation.

Separately, masked neurons differ from neurons in no mask on the diagonal alone: their activation second moment is 3 times
larger at the median, and this tells masked from no-mask neurons with AUROC 0.67 to 0.96 without any group information.

## Checks

All passed (`out/checks.json`), after one change to K2. The stored matrices are sums over tokens and the stored factor
eigenvalues are of the matrix divided by sqrt(tokens); K2 compares after that division (trace within 6e-8, each of the top
100 eigenvalues within 1.5e-7). K3: the per-token trace per dimension of the MLP input factor is 0.0161 at layer 0 and 0.790
at layer 15, next to the paper's 0.016 and 0.77 on our Neuron model.

## S2 and S3: blocks and telling groups apart

Block ratio = mean `C²` over pairs in the same group / pairs in two different groups. Acc = share of masked neurons assigned
to their group from the other neurons' labels (chance 0.167; shuffles give 0.15 to 0.18). ARI = label-free clustering
(shuffles stay below 0.001).

| Layer | `A_down` ratio | acc | ARI | `G_gate` ratio | acc | ARI | `G_up` ratio | acc | ARI |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.04 | 0.22 | 0.00 | 1.26 | 0.64 | 0.01 | 1.22 | 0.60 | 0.01 |
| 1 | 1.01 | 0.19 | 0.00 | 1.25 | 0.60 | 0.05 | 1.26 | 0.62 | 0.01 |
| 2 | 1.01 | 0.21 | 0.00 | 2.01 | 0.79 | 0.22 | 2.18 | 0.80 | 0.11 |
| 3 | 1.01 | 0.23 | 0.00 | 2.90 | 0.90 | 0.38 | 3.12 | 0.90 | 0.23 |
| 4 | 1.01 | 0.20 | 0.00 | 4.47 | 0.94 | 0.43 | 4.89 | 0.95 | 0.27 |
| 5 | 1.01 | 0.22 | 0.00 | 7.52 | 0.98 | 0.46 | 7.48 | 0.98 | 0.31 |
| 6 | 1.02 | 0.23 | 0.00 | 7.21 | 0.96 | 0.34 | 7.11 | 0.96 | 0.26 |
| 7 | 1.01 | 0.20 | 0.00 | 7.63 | 0.97 | 0.37 | 7.45 | 0.97 | 0.32 |
| 8 | 1.05 | 0.25 | 0.00 | 6.34 | 0.95 | 0.16 | 6.14 | 0.95 | 0.23 |
| 9 | 1.22 | 0.53 | 0.01 | 8.36 | 0.93 | 0.25 | 7.78 | 0.95 | 0.21 |
| 10 | 1.33 | 0.59 | 0.00 | 5.11 | 0.89 | 0.16 | 4.25 | 0.92 | 0.14 |
| 11 | 1.17 | 0.56 | 0.00 | 7.69 | 0.91 | 0.14 | 6.74 | 0.93 | 0.11 |
| 12 | 1.49 | 0.66 | 0.02 | 5.59 | 0.89 | 0.07 | 4.18 | 0.87 | 0.05 |
| 13 | 2.28 | 0.84 | 0.04 | 2.57 | 0.88 | 0.00 | 5.38 | 0.86 | 0.09 |

![blocks](blocks.png)
![recover](recover.png)

- By the spec's rule a block is present in all three matrices: 14 of 14 layers each, same sign. Every one of the 42 cells
  sits at the smallest p the 1,000 shuffles allow (0.001; 0.042 after Holm), so the test cannot rank the cells; the ratios do.
  Shuffled ratios stay within 0.994 to 1.009.
- In `A_down` the ratio is significant in layers 0 to 8 but tiny (1.005 to 1.05); assignment accuracy there is 0.19 to 0.25.
- The label-free clustering finds part of the grouping in the gradient factors (ARI up to 0.46 at layer 5) and close to none
  of it in `A_down` (at most 0.04).
- Group 4's block in the gradient factors is 1.2 to 2.1 times the average group's at layers 3, 7 and 11 (`heat_L7.png`). It is not the group with
  the most rows in the fit (that is group 3, 421 rows). I have no explanation.

![heat](heat_L7.png)

In `A_down`, any two masked neurons have a mean `C²` about 20 times that of two no-mask neurons (0.054 against 0.003,
medians over layers), whatever their groups. `C` is not centered, so a mean activation shared by masked neurons would do
this, and it could also hide group structure that a centered correlation would show. The fit does not store means, so this
cannot be separated here.

## S1: diagonal

| Matrix | Median diagonal, masked / no mask (range over layers) | AUROC masked against no mask (range) |
|---|---|---|
| `A_down` | 3.08 (1.28 to 8.28) | 0.67 to 0.96, falling with depth |
| `G_gate` | 2.44 (1.69 to 4.36) | 0.80 to 0.95 |
| `G_up` | 1.72 (1.39 to 3.48) | 0.75 to 0.94 |

The six groups are alike: at layer 7 each group's median is within 10% of the six-group mean. See `diag.png`.

## S4: distance from diagonal

| Matrix | Spearman, diagonal of the damped inverse against 1/(diagonal + damping) | Median `v`, masked / no mask | Share of the inverse's off-diagonal mass on the neuron's group, over the share expected from counts |
|---|---|---|---|
| `A_down` | 0.90 (0.81 to 0.94) | 0.51 / 0.16 | 1.9 (1.6 to 3.8) |
| `G_gate` | 0.95 (0.85 to 0.996) | 1.25 / 0.89 | 2.7 (2.2 to 3.8) |
| `G_up` | 0.90 (0.79 to 0.99) | 1.31 / 1.04 | 2.3 (2.0 to 3.6) |

The damped inverse of each factor ranks neurons mostly as a per-neuron rescaling would, and more so for the gradient factors
in layers 9 to 13 (0.97 to 0.996). Its off-diagonal part falls on a neuron's group 2 to 3 times more than counts predict, in
all 14 layers and all three matrices. In `A_down` `v` is below 1 in layers 0 to 11: the damping, set from the mean
eigenvalue, is large next to most neurons' diagonal because a few directions hold most of the trace (participation ratio
0.0004 of the dimension). See `inverse.png`.

## S5: depth

- MLP input factor (residual stream): trace per dimension grows 49 times from layer 0 to 15, monotonically. The paper
  reports about 50 times on our Neuron model.
- Gradient factors shrink with depth: 43 times for the gate projection's output, 860 times for the down projection's.
- Corrected eigenvalues below the damping (0.1 × mean): at most 5.4% for the gate and up projections; 1% to 36% for the down
  projection, highest at layer 8. These hold at most 2.2% of the total.
- For the gate and up projections the Kronecker product's mean is 0.8 to 1.6 times the corrected mean in layers 2 to 13 and
  3.3 to 5.5 times in layers 0 and 1. For the down projection it is 4 to 160 times in layers 1 to 13 and 1,400 times at layer 0:
  the product of the two factors overstates that module's curvature, and the eigenvalue correction removes it.

`depth.png` plots stored eigenvalues, which are per-token values times sqrt(tokens) = 4,525.

![depth](depth.png)

## Against the predictions in `SPEC.md`

| # | Prediction | Outcome |
|---|---|---|
| 1 | Masked neurons have the larger `A_down` diagonal in most layers | Yes, all 14 layers, larger than I expected (median 3.1×) |
| 2 | `A_down` block ratio above 1 and below 1.5 | Yes in layers 0 to 12; 2.28 at layer 13. I gave no prediction for the gradient factors, where the ratio is 5 |
| 3 | Accuracy above 1/6 where S2 is significant; label-free clustering near zero | First part yes. Second part wrong for the gradient factors (ARI up to 0.46) |
| 4 | Gradient factors closer to diagonal than `A_down` | Mixed. By rank agreement, yes for `G_gate` (0.95 against 0.90) and no difference for `G_up`. By the off-diagonal part of the inverse relative to its diagonal, no: 0.28 and 0.36 against 0.14 |
| 5 | MLP input factor's trace grows with depth, about 50× | Yes, 49× |

## What this can mean for the paper (not claims yet)

**Corrected 2026-12-11 02:15 PT.** The first version of this section said the paper's activation explanation may be
incomplete because the groups show in the gradient factors, and that `15_sides` tests this. Both statements were wrong.

1. **The gradient factors are not free of activation.** The MLP is `down(act(gate(x)) * up(x))`. The gradient at the up
   projection's output is (gradient at the neuron's hidden value) × `act(gate(x))`, and the gradient at the gate
   projection's output carries `up(x)` and the activation's slope. So `G_up` and `G_gate` are second moments of *activation
   × error signal*, per neuron. A group's neurons firing together on that group's rows would produce the gradient blocks
   by itself, if those rows also carry large error signals. The blocks therefore fit the paper's explanation and do not
   test it. What they add: the grouping is visible where tokens are weighted by the error signal, and almost invisible
   (layers 0 to 8) where all tokens count equally and nothing is centered (`A_down`).
2. Separating "fires together" from "is read together" needs the two parts per neuron: activation size and error-signal
   size. That is the S1 split of `04-existing-tests.md` (open question 3 in `02_scores/RESULTS.md`), which is not run.
   `15_sides` varies the text on each side of the score and does not make this split.
3. **Masked and no-mask neurons can be told apart by size alone** (S1). This is the same thing `02_scores` found on Hybrid
   (F1, F2, F4: query-only scores and plain activation pick the masked half for every group's questions), now seen in the
   retrained Neuron model's fit with no prompts. Any AUROC whose negatives include no-mask neurons is inflated by it.
   Which comparisons in the paper do that is listed in `LOG.md` (entry of 02:15).

## Scope: MLP only

S1 to S4 use the three MLP factors that are indexed by neuron, because Neuron's masks are sets of MLP neurons. The attention
factors and the other MLP factors are indexed by residual-stream dimension, where no unit has a group label, so the block
and recovery tests cannot be asked of them. Attention enters S5 only (eigenvalues by depth, `depth.png`), kept as separate
lines per module type.

## Departures from the spec

- K2 divides by sqrt(tokens) before comparing, and I went on after the first K2 failure (reason in `LOG.md`).
- K3 was to pick between mean and sum by a factor-of-2 rule. The factors turned out to be sums and the eigenvalues
  sum / sqrt(tokens); S1 to S4 do not depend on the scale.
- The corrected eigenvalues are 2.8 GB, not 3.8 GB.

## Can't show

Everything in the spec's list still holds. The ones that matter most for reading the above:

- The fit pools web text and all six groups. A block says a group's neurons vary together over training rows. It does not
  say they respond to that group's rows; that needs group-conditional moments.
- The gradients are of labels sampled from the model, so the gradient blocks describe the Fisher.
- `C` is not centered (see the `A_down` note above).
- No score enters. Whether the Hessian helps or hurts an AUROC is the EK-FAC lane's question.
- This is the mentor's retrain, one fit, one seed, 5,000 rows. The shuffles cover which neurons got which group, not which
  rows were drawn. Our Neuron model has no such fit to compare.
- Why the gradient blocks exist is open: the neurons could fire together on the group's rows (the gradient factors contain
  the activation), or their output weights could be aligned so that the error signal reaches them together. This fit cannot
  tell the two apart.

# Part 2: the same tests with EK-FAC's corrected eigenvalues (added 2026-12-11 20:14 PT)

Spec and predictions: `SPEC_corrected.md`. Script `lab1b/hessian_corr.py`. Laptop CPU, the cached files only, about 30
minutes. Per-layer table: `corr_report.md`; numbers in `out/corr_stats_<matrix>.json`, `out/corr_summary.json`; plot
`corr_blocks.png`. Nothing here is in the paper, so `record.md` has no row.

**What is tested.** `M_c = Q diag(r) Q'`: the factor's eigenvectors with `r`, the corrected eigenvalues summed over the
residual side. `r_i` equals `q_i' P q_i` exactly, where `P` is the neuron-by-neuron second moment of the weight gradient.
So `M_c` is `P` as far as EK-FAC holds it: right on the diagonal of the factor's eigenbasis, with nothing off it. Part 1 is
the K-FAC column of every comparison.

## Checks

All 42 cells pass, none dropped. K5: every eigenvalue above 1e-6 of the largest matches the stored one within 1.6e-7, in
the stored (ascending) order, so the eigenvectors recomputed here are the fit's. K6: `Λ` is (gradient side, input side);
`r` against the stored eigenvalues has Spearman 0.998 or more in order. K7: for the gradient factors all 8,192 directions
are above the cut, so nothing changes. For `A_down` as few as 377 directions are above it (they hold at least 70% of `r`)
and the block ratio moves by at most 3.5%, under the 10% flag.

## E1: blocks and recovery

![corrected](corr_blocks.png)

| | `A_down` K-FAC | corrected | `G_gate` K-FAC | corrected | `G_up` K-FAC | corrected |
|---|---|---|---|---|---|---|
| Block ratio, median over layers | 1.03 | 1.06 | 5.3 | 5.7 | 5.1 | 5.5 |
| Block ratio, layers 0 and 1 | 1.04, 1.01 | 1.06, 1.01 | 1.26, 1.25 | 4.39, 4.25 | 1.22, 1.26 | 4.22, 4.11 |
| Block ratio, median of layers 0 to 8 | 1.01 | 1.01 | 4.5 | 6.0 | 4.9 | 5.6 |
| Block ratio, layers 9 to 13 | 1.22, 1.33, 1.17, 1.49, 2.28 | 1.34, 1.80, 1.97, 2.99, 7.09 | 2.6 to 8.4 | 2.2 to 7.6 | 4.2 to 7.8 | 4.0 to 6.8 |
| Assignment accuracy, median (chance 0.17) | 0.23 | 0.23 | 0.90 | 0.95 | 0.92 | 0.95 |
| Accuracy, layers 0 and 1 | 0.22, 0.19 | 0.21, 0.18 | 0.64, 0.60 | 0.90, 0.94 | 0.60, 0.62 | 0.91, 0.94 |
| Label-free clustering, highest ARI | 0.04 | 0.14 (layer 13) | 0.46 | 0.46 | 0.32 | 0.32 |

All 42 cells are again at the smallest p that 1,000 shuffles allow (0.042 after Holm), so the ratios carry the result.

**P2-F1. Gradient side: the groups are as visible with the corrected eigenvalues, and in layers 0 and 1 far more.** From
layer 5 on the corrected ratio is within 20% of K-FAC's; in layers 2 to 4 it is 1.4 to 2.3 times higher. In layers 0 and 1 it goes from 1.25 to 4.1 to 4.4 and the
assignment accuracy from 0.60 to 0.64 up to 0.90 to 0.94. In those two layers the top 1% of directions hold 71 to 79% of
the K-FAC eigenvalue mass and 12 to 28% after the correction (E2). So what hid the groups in part 1's first layers was a
few very large directions whose size the Kronecker product overstates. I have not looked at what those directions are.

**P2-F2. Activation side: no change in layers 0 to 8, a clear rise in layers 9 to 13.** Median ratio over layers 0 to 8 is
1.01 (K-FAC 1.01); accuracy 0.18 to 0.24, near chance. In layers 9 to 13 the ratio rises in every layer, up to 7.1 at
layer 13 from 2.3, and accuracy to 0.56 to 0.88.

## E2 and E3: what the correction does

- The corrected eigenvalues keep the order of the factor's (Spearman 0.998 or more in all 42 cells) and flatten it. For
  `A_down` the top 1% of directions hold 74 to 99% of the K-FAC mass and 38 to 60% of the corrected mass. For the gradient
  factors the same happens in layers 0 to 3 (79% to 28% at layer 0) and little after (16% to 12% at layer 6).
- Masked neurons stay larger than no-mask neurons on the diagonal in all 42 cells (lowest ratio 1.27), by less than
  under K-FAC: median 2.3 against 3.1 (`A_down`), 1.8 against 2.4 (`G_gate`), 1.5 against 1.7 (`G_up`). AUROC of masked
  against no-mask by the corrected diagonal: 0.71 to 0.95.
- The six groups are alike: each group's median change is within 0.89 to 1.11 of the six-group mean.

## E4: the damped inverse on one neuron's weights, for a query with no structure

Inverse weight = mean diagonal entry of the damped inverse over a neuron's weights, in units of 1 / damping (1 = the
inverse sees no curvature there).

| Module | K-FAC, masked / no mask (median over layers) | EK-FAC | AUROC, no-mask above masked: K-FAC (range) | EK-FAC | Spearman between the two, per neuron |
|---|---|---|---|---|---|
| gate projection | 0.77 | 0.77 | 0.71 to 0.95 | 0.71 to 0.95 | 1.00 |
| up projection | 0.84 | 0.85 | 0.63 to 0.93 | 0.63 to 0.93 | 1.00 |
| down projection | 0.96 | 0.85 | 0.49 to 0.92 | 0.49 to 0.87 | 0.95 to 1.00 |

**P2-F3. Both inverses give masked neurons less weight than no-mask neurons**, in 41 of 42 cells (the down projection at
layer 13 is at 1.01). For the gate projection the ratio falls to 0.5 to 0.6 in layers 9 to 13. So an inverse applied to a
query spread evenly over directions shrinks masked neurons 15 to 50% more than no-mask ones. This is the same size
difference as S1, seen through the inverse.

**P2-F4. For the gate and up projections the correction does not change which neurons the inverse favors** (rank
correlation 1.00 per neuron; the absolute weights are lower with the correction in every layer). The inverse weight is close to a
per-neuron rescaling here too: its rank correlation with 1 / (corrected diagonal) is 0.89 to 1.00 for the gradient side
and 0.75 to 0.93 for `A_down`.

**P2-F5. For the down projection the K-FAC inverse is close to no inverse at all in layers 0 to 10.** 84 to 98% of the
Kronecker eigenvalues are below the damping there, and the median inverse weight is 0.70 to 0.99 of 1 / damping. With the
corrected eigenvalues 10 to 36% are below the damping and the weight is 0.26 to 0.47. This is S5's point (the product
overstates this module's mean curvature by 4 to 1,400 times, and the damping is set from the mean) seen per neuron. It
depends on the convention damping = 0.1 × mean.

## Against the predictions in `SPEC_corrected.md`

| # | Prediction | Outcome |
|---|---|---|
| 1 | Gradient factors: block stays in at least 10 of 14 layers, ratio within a factor of 2 of part 1 | Stays in 14 of 14 for both. Within a factor of 2 in layers 3 to 13; **wrong in layers 0 and 1** (3.3 to 3.5 times higher) and at layer 2 (2.2 to 2.3 times), toward more structure |
| 2 | `A_down`: ratio in layers 0 to 8 rises above 1.10 | **Did not hold**: 1.01. By the spec, either "groups show where tokens are weighted by the error signal" is wrong for early layers, or the group directions are not eigenvectors of `A_down`; this test can't tell which. It did rise where part 1 already saw groups (layers 9 to 13) |
| 3 | Masked neurons stay larger on the diagonal | Yes, 42 of 42, by less than under K-FAC |
| 4 | Masked neurons get the smaller inverse weight under both | Yes, 41 of 42 |

## What this adds, and what it does not

- Part 1's picture stands with the corrected eigenvalues: groups in the gradient side of the gate and up projections
  in every layer (now including layers 0 and 1), and in the activation side of the down projection only from layer 9.
- For a query with no structure, K-FAC and EK-FAC rank neurons the same way on the gate and up projections. If EK-FAC
  changes an AUROC there relative to K-FAC, it is through the query's and the document's structure, which this test does
  not contain. For the down projection the two do differ, through the damping (P2-F5).
- Not shown: anything about `P` off the diagonal of the factor's eigenbasis; anything about scores (`26_ekfac_neurons`,
  which needs Abhinav's gradients and query file); whether the corrections were fit on per-row or per-token gradients (not
  verified; it changes what `P` means, not the numbers). Part 1's limits all apply: pooled rows, sampled labels, one fit of
  5,000 rows, the mentor's retrain, matrices not centered.


# Part 3: how much the inverse mixes weights (added 2026-12-12 20:15 PT)

Run 2026-12-12 13:20 to 13:39 PT on the laptop CPU (`hessian_mix.py`); plan and predictions in `LOG.md` (13:19 PT). Full
tables: `mix_report.md`. Figures: `mix.png`, `inverse_weight.png`. The retrained Neuron model's fit, layers 0, 3, 7, 11, 13,
the three MLP matrices, damping 0.1 × the mean eigenvalue.

Question: is the EK-FAC inverse of an MLP weight matrix close to rescaling each weight by itself, or does it move a
gradient from one weight onto others?

## M2: where one weight's gradient goes

A gradient on a single weight is passed through the inverse; shares of the squared result. Medians over 2,000 weights per
module and layer (half on masked neurons); ranges over the 15 cells.

| | EK-FAC | K-FAC, gate and up projections | K-FAC, down projection |
|---|---|---|---|
| Stays on the weight | 0.79 to 0.87 | 0.78 to 0.90 | 0.87 to 1.00 |
| ... weights of masked neurons | 0.76 to 0.83 | 0.74 to 0.85 | 0.87 to 0.99 |
| ... weights of no-mask neurons | 0.81 to 0.91 | 0.79 to 0.94 | 0.88 to 1.00 |
| Same neuron, other weights | 0.05 to 0.13 | 0.06 to 0.13 | 0.00 to 0.07 |
| Same residual dimension, other neurons | 0.04 to 0.12 | 0.04 to 0.09 | 0.00 to 0.06 |
| Elsewhere in the matrix | 0.002 to 0.008 | 0.001 to 0.009 | 0.000 to 0.002 |

For the gate and up projections more of what leaves goes to the same neuron's other weights (0.08 to 0.13 against 0.04 to
0.08); for the down projection more goes to the same residual dimension (0.07 to 0.12 against 0.05 to 0.08, except layer 13).

## M3: a gradient with no structure

One Gaussian matrix D per module. EK-FAC, ranges over the 15 cells:

| | Value | Chance |
|---|---|---|
| Top 10% of \|H⁻¹D\| in common with the top 10% of \|D\| | 0.52 to 0.61 | 0.10 |
| ... with the top 10% of \|D × diag(H⁻¹)\| | 0.65 to 0.74 | 0.10 |
| Rank correlation of \|H⁻¹D\| with \|D\| | 0.62 to 0.71 | 0 |
| ... with the per-weight rescale | 0.68 to 0.79 | 0 |
| Cosine of H⁻¹D with D | 0.86 to 0.90 | 0 |

## M1: the residual-side factors

Rank agreement of the damped inverse's diagonal with 1 / (diagonal + damping): 0.45 to 0.87 for the input factor of the
gate and up projections, 0.11 to 0.98 for the gradient factor of the down projection. The neuron side had 0.90 to 0.95 (S4).

## Against the predictions

| Prediction | Outcome |
|---|---|
| The residual-side factors are further from diagonal than the neuron side | Held, except the down projection at layers 7 and 11 (0.98, 0.91) |
| A single weight keeps less than half of its mass on the gate and up projections | **Failed.** It keeps 0.79 to 0.85 |
| Most of what leaves stays in the same neuron's row | Mixed: yes for gate and up, no for the down projection |

## What this can and can't say

Can say: for this fit, the EK-FAC inverse is mostly a per-weight rescaling, with about a fifth of a weight's squared mass
moved to weights that share its neuron or its residual dimension. Weights of masked neurons are mixed a little more
(0.76 to 0.83 kept) than weights of no-mask neurons (0.81 to 0.91). The inverse is not what moves a gradient from one
group's neurons to another's: 0.2 to 0.8% leaves the weight's row and column.

Can't say: what the inverse does to a real query's gradient, which is low-rank and so can line up with the factors'
leading directions (single weights and a Gaussian matrix do not). That is `26_ekfac_neurons`, not run. One fit, one model,
five layers, 2,000 weights per cell, one damping value.
