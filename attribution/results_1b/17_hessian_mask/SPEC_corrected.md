# 17_hessian_mask, part 2: the same tests on the eigenvalue corrections

Written 2026-12-11 19:40 PT, before the run. Script `attribution/lab1b/hessian_corr.py` (imports `hessian.py`, which is not
changed). Laptop CPU, the 13 GB already in `~/.cache/lacuna_ekfac/`. Nothing is downloaded. No model, no prompts, no
gradients of ours.

## What this asks

Part 1 tested the K-FAC factors: per-token second moments, one per side of a weight matrix. EK-FAC keeps the factors'
eigenvectors and replaces the eigenvalues with `Λ_ij`, the mean squared gradient of the weight matrix along (gradient
eigenvector i, input eigenvector j). Three questions:

1. Are the groups still visible, more or less, in the neuron-side second moment once the corrected eigenvalues are put in?
2. Does the correction change how masked and no-mask neurons compare in size?
3. How much does the damped EK-FAC inverse scale a gradient that sits on one neuron's weights, for masked and no-mask
   neurons, next to K-FAC's inverse? (No score enters; this is the inverse applied to a query with no structure.)

## The object

For one module let `∇W` be the gradient of its weight matrix `[out, in]`, `Q_G`, `Q_A` the factors' eigenvectors. Then
`Λ_ij = E[(q_G,i' ∇W q_A,j)²]`. Summing over the side that is not indexed by neurons (residual stream, 2,048):

- gate and up projection (neurons on the output side): `r_i = Σ_j Λ_ij = q_G,i' P q_G,i`, with `P = E[∇W ∇W']`,
  the neuron-by-neuron second moment of the weight gradient summed over input dimensions.
- down projection (neurons on the input side): `r_j = Σ_i Λ_ij = q_A,j' P q_A,j`, with `P = E[∇W' ∇W]`.

This identity is exact (`Q` of the summed side is orthogonal and complete) and is tested on synthetic data in `selftest`.
So `M_c = Q diag(r) Q'` is what EK-FAC holds of `P`: the right diagonal in the factor's eigenbasis, nothing off it.
K-FAC's version of the same object is the factor itself times a constant, so part 1's numbers are the K-FAC column.

What differs between `P` and the factor: `P` weights each token's contribution by the other side (for the gate and up
projections, by the size of the residual input; for the down projection, by the size of the error signal at the output),
and, if the fit used per-sequence gradients as kronfluence does by default, it includes products between tokens of one
row. I have not verified which the fit used; the statistics do not need it, the reading does.

The eigenvectors are not in the cache (and are 30 GB); they are recomputed here from the cached factors in float64.

## Checks before any result is read

| # | Check | If it fails |
|---|---|---|
| K5 | For each of the 42 matrices: eigenvalues computed here, divided by sqrt(tokens), match the stored ones one by one in the stored order (relative error below 1e-3 for every eigenvalue above 1e-6 of the largest) | That cell is dropped |
| K6 | `Λ`'s shape is (gradient side, input side), and its neuron-side marginal `r` goes with the stored eigenvalues in the stored order, not the reverse (Spearman in order above 0.5 and above the reversed one) | Stop: the indexing is not understood |
| K7 | The recomputed eigenvectors could differ from the fit's where eigenvalues are nearly equal (the small ones). Every block statistic is also computed with `M_c` cut to the directions whose eigenvalue is above 1e-5 of the largest. If the block ratio moves by more than 10%, the cell is reported both ways and flagged | Flag, not stop |

`selftest`: synthetic per-token gradients and inputs with known `P`; the identity above must hold to 1e-8.

## Statistics

**E1. Blocks and recovery on `M_c`.** `hessian.analyse(M_c, cls)`: S1 to S4 of part 1, unchanged (1,000 label shuffles,
Holm over the 42 cells, damping 0.1 × mean diagonal for S4). Reported next to part 1's numbers per layer and matrix.

**E2. What the correction does along the spectrum.** Spearman of `r` with the factor's eigenvalues `w`; median of
`log(r_i / w_i)` (after scaling both to sum 1) for the top 1% of directions by `w` and for the rest.

**E3. Size per neuron.** `d_c = diag(M_c)`, `d_k = diag(M)`, each scaled to sum 1 over the layer. Median `d_c` of masked over
no-mask neurons and the AUROC (this is S1 on `M_c`); median of `d_c / d_k` for masked and for no-mask neurons; each group's
median `d_c / d_k` over the six groups' mean.

**E4. Inverse weight per neuron, for a query with no structure.** With damping `λ = 0.1 × mean(Λ)` (the convention of our
EK-FAC runs), `u_c[n] = Σ_i Q_ni² · mean_j 1 / (Λ_ij + λ)`: the mean diagonal entry of the damped EK-FAC inverse over the
weights of neuron n. The K-FAC value `u_k` uses `K_ij = w_G,i · w_A,j` from the stored eigenvalues and its damping
`0.1 × mean(K)`. Reported: median over masked / median over no-mask for `u_c` and `u_k`; AUROC of no-mask against masked by
each; Spearman of `u_c` with `u_k`; each group's median over the six-group mean.

## Predictions, written before the run

1. Gradient factors (`G_gate`, `G_up`): the block stays (at least 10 of 14 layers after Holm), with a ratio within a factor
   of 2 of part 1's. The correction only rescales directions, and the group structure is in the directions.
2. `A_down`: the block ratio in layers 0 to 8 rises above part 1's 1.01 to 1.05. Part 1's reading was that groups show
   where tokens are weighted by the error signal; `r` for the down projection is such a weighting. If it stays at 1.01 to
   1.05, either that reading is wrong or the group directions are not eigenvectors of `A_down`, and this test can't tell
   which.
3. E3: masked neurons stay larger than no-mask neurons on the diagonal (ratio above 1 in most layers).
4. E4: masked neurons get the smaller inverse weight under both K-FAC and EK-FAC (larger curvature). I have no prediction
   for which of the two separates the classes more.

## Decision rules

- Block present in a matrix: at least 10 of 14 layers significant after Holm with the same sign (as part 1).
- Prediction 2 held if the median block ratio of `M_c` for `A_down` over layers 0 to 8 is above 1.10.

## Can't show

- Anything about `P` off the diagonal in the factor's eigenbasis. EK-FAC does not hold it.
- Scores. E4 is the inverse on a query with equal weight in every direction; a real query is not that. Per-neuron
  EK-FAC scores are `26_ekfac_neurons` and need Abhinav's gradients.
- Everything in part 1's list: pooled rows, sampled labels, one fit, the mentor's retrain, `M` not centered.
