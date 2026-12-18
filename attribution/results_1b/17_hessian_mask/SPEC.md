# 17_hessian_mask: is the mask visible in the EK-FAC fit itself?

Written 2026-12-11 01:10 PT, before the first run and before any matrix was downloaded (only file headers were read, for
tensor names and shapes). Script `attribution/lab1b/hessian.py`. CPU only, on the laptop. No model, no prompts, no gradients
of ours.

## What this asks

The paper says endpoint scores find Neuron's masks because writing a group into its neurons made those neurons respond more
to that group. So far that rests on our prompts. The EK-FAC fit is a second source: it holds, per MLP, second moments over
5,000 training rows, indexed by neuron. Three questions:

1. Do a group's neurons vary together more than neurons of different groups, in the fit's activation and gradient second
   moments?
2. Can the six groups be told apart from these matrices?
3. How far is each neuron-indexed factor from diagonal, that is, how far is its inverse from a per-neuron rescaling? And how
   do the factors change with depth?

## Input

- `achand45/lacuna-run6-retrain-ekfac`, `hessian/pilot_5k/` (commit recorded in `out/manifest.json`). Fit of the mentor's
  retrained Neuron model, `run6/full`, before tuning. 5,000 rows of 4,096 tokens: 2,900 web text, 306 to 421 per group.
  Labels sampled from the model's output. K-FAC with eigenvalue correction, fp32.
- `01_units/out/units_run6.npz`: each neuron's class (group 0 to 5, or in no mask). 9,064 neurons per group, layers 0 to 13.

Matrices read (layers 0 to 13, by byte range, cached outside the repo in `~/.cache/lacuna_ekfac/`):

| Name here | File | Shape | What | Size |
|---|---|---|---|---|
| `A_down` | `activation_sharded`, `mlp.down_proj` | 8,192² | second moment of the MLP's hidden activation `h` (the input to the down projection) | 3.8 GB |
| `G_gate`, `G_up` | `gradient_sharded`, `mlp.gate_proj`, `mlp.up_proj` | 8,192² | second moment of the loss gradient at each projection's output | 7.5 GB |
| eigenvalues | `factor_eig_a`, `factor_eig_g`, all 112 modules | vectors | eigenvalues of every factor | 4 MB |
| corrected eigenvalues | `eigenvalue_correction_sharded`, the three MLP modules | 8,192 × 2,048 | mean squared gradient in the eigenbasis | 3.8 GB |

The other factors (`A_gate`, `A_up`, `G_down`, attention) are indexed by residual-stream dimension, not by neuron, so they
enter only through their eigenvalues.

## Checks before any result is read

| # | Check | If it fails |
|---|---|---|
| K1 | The four shards of a matrix stack to a square, symmetric matrix (max asymmetry below 1e-4 of the mean diagonal) with a non-negative diagonal | Stop; the sharding is not what the README says |
| K2 | Eigenvalues of the stacked `A_down` and `G_up` of layer 0 and layer 13, computed here, match `factor_eig_a` / `factor_eig_g` (relative error of the trace below 1e-3, of the top 10 eigenvalues below 1e-2) | Stop |
| K3 | Scale: `trace(A_up) / 2048` at layer 0 and 15 is reported next to the paper's residual-stream mean square (0.016, 0.77, measured on our Neuron model). Agreement within a factor of 2 means the factors are means over tokens; otherwise they are sums and are divided by `total_processed` | Normalization is fixed and said in `LOG.md`; nothing below depends on scale except this |
| K4 | Neurons per class per layer equal `01_units`' manifest | Stop |

## Statistics

For a neuron-indexed second moment `M` (one of `A_down`, `G_gate`, `G_up`, one layer), let
`C_ij = M_ij / sqrt(M_ii M_jj)`. `M` is not centered, so `C` is a cosine between neurons over tokens, not a correlation.
Classes: the six groups' masks (598 to 703 neurons each per layer in our build) and the neurons in no mask.

**S1. Diagonal by class.** Per layer: median `M_ii` of masked neurons over median of no-mask neurons, and the AUROC of masked
against no-mask neurons by `M_ii`. Also each group's median over the mean of the six, to see that no group stands out.

**S2. Blocks.** Per layer and matrix, the mean of `C_ij²` over pairs `i ≠ j`: same group; two different groups; masked with
no-mask; both no-mask. Main number: same-group mean over different-group mean (**block ratio**), and their difference. The
mean of signed `C_ij` is reported for the same four sets.

- Null: the masks were built by shuffling all neurons of layers 0 to 13 and handing them out, so shuffling the group labels
  among a layer's masked neurons is the design's null. 1,000 shuffles per layer and matrix; p = (1 + shuffles with a
  difference at least as large) / 1,001, one-sided. Holm over the 42 layer × matrix cells.
- Reported per layer, with the median over layers and the number of layers significant after Holm.

**S3. Telling groups apart.**

- *With the other neurons' labels:* each masked neuron is assigned to the group with the largest mean `C_ij²` over that
  group's other neurons in the layer. Accuracy against chance 1/6, per layer and matrix; interval from the same 1,000 label
  shuffles.
- *Without labels:* on the masked neurons of a layer, the top 6 eigenvectors of `C` with the diagonal removed, rows
  normalized, k-means with 6 clusters (10 restarts, seed 0); adjusted Rand index against the groups. The same on a label
  shuffle gives the null.

**S4. Distance from diagonal.** With damping `λ = 0.1 × mean eigenvalue` (the convention of our EK-FAC runs),
`v_i = M_ii · [(M + λI)⁻¹]_ii`. With `λ = 0` this is 1 for a neuron unrelated to all others and grows with how well the others
predict it; with damping it can fall below 1. Reported per layer and matrix: median `v_i` for masked and no-mask neurons, and
the Spearman correlation over neurons between `[(M + λI)⁻¹]_ii` and `1 / (M_ii + λ)`. A correlation near 1 means the factor's
inverse ranks neurons as a per-neuron rescaling would.

Also: the share of `(M + λI)⁻¹`'s squared off-diagonal mass in a masked neuron's row that falls on its group, against the
share expected from counts (same shuffle null). This says whether the inverse mixes a group's neurons with each other more
than with the rest.

**S5. Depth.** From the eigenvalues, for all 112 modules: trace per dimension of each factor, participation ratio
`(Σλ)² / Σλ²`, and Spearman of each against layer, per module type. For the three MLP module types, layers 0 to 13: the share
of corrected eigenvalues below the damping `0.1 × mean`, and the distribution of log(corrected / Kronecker product) (median,
5th and 95th percentile).

## Predictions, written before the run

1. S1: masked neurons have a larger `A_down` diagonal than no-mask neurons in most layers (they were trained on 43% more
   rows' gradients). I do not have a prediction for the gradient factors.
2. S2: block ratio above 1 for `A_down` in most layers, small (below 1.5): each group is about 7% of the fit rows, and our
   prompts gave 1.5 to 1.7× more activation on a group's neurons. If the ratio is 1 within noise, either the retrain differs
   from our Neuron model or selectivity seen on prompts does not show in training rows.
3. S3: accuracy above 1/6 where S2 is significant; the label-free clustering probably near zero.
4. S4: I expect the gradient factors to be closer to diagonal than `A_down`. The paper's `tab:decomposition` found that the
   activation factor accounts for EK-FAC's drop and the gradient factor for none; a `G` that acts per neuron would fit that.
5. S5: trace per dimension of the MLP input factor grows with depth (the paper reports about 50× from layer 0 to 15).

## Decision rules

- A block ratio is called present in a matrix if at least 10 of 14 layers are significant after Holm with the same sign.
- If K1 or K2 fails, nothing else is read.
- Layers 14 and 15 have no masked neurons and enter S5 only.

## Plots

`blocks.png` (block ratio by layer, three matrices, with the shuffle band), `diag.png` (S1 by layer), `recover.png` (S3 by
layer), `inverse.png` (S4 by layer), `depth.png` (S5), and `heat_L<l>.png`: mean `C²` between the seven classes for one early,
one middle and one late layer (0, 7, 13).

## Can't show

- Which group a neuron's activity comes from. The fit pools web text and all six groups; a block shows that a group's
  neurons vary together over training rows, not that they respond to that group's rows. Group-conditional moments need the
  rows, which are private.
- Anything about scores. No document or query gradient enters. S4 describes the neuron-indexed factors only; the full
  EK-FAC inverse also uses the residual-side factors and the corrected eigenvalues. Whether the Hessian helps or hurts a
  score's AUROC needs the gradients (the EK-FAC lane on the machine).
- Our Neuron model. This is the mentor's retrain; our fits are on tuned checkpoints and are not compared here.
- Sampled labels: the gradient factors are of the model's sampled outputs, so they describe the Fisher, not the loss on the
  data's tokens.
- One fit of 5,000 rows, one seed. The shuffle null covers which neurons got which group, not which rows were drawn.
