# Main table from `02_scores` (built by `main_table.py`, 2026-12-11)

Untuned checkpoints of the mentor's retrains, `Q-all` (40,550 prompts, 10 per person and field), a leading `<eot>`.
Each cell: mean over the trained groups (lowest to highest group) ± split-half standard error of that mean.
**The ± is uncertainty over wordings only**: the two halves hold the same people with different questions. It is
sqrt(Σ_g (a_g − b_g)²) / (2 G) for G groups. Uncertainty over people was not saved and is not in this table.
‖ΔW‖ uses no questions, so it has no ±. Chance: 0.50 for the AUROCs; for the top 1%, the mask's share of all neurons.
The base-model controls use the base model's gradients on the same prompts (computed once, in `out/hybrid/grad_base.npz`) against each model's masks.

## Neuron (6 trained groups)

| Score | M3, the group's questions | M3, other trained groups' questions | M3, untrained groups' questions | M3 own − other | M2 (against other masks) | Top 1% in the group's mask (chance 0.069) |
|---|---|---|---|---|---|---|
| First-order, −⟨∇L, ΔW⟩ (reference; uses the base model) | 0.90 (0.85 to 0.93) ± 0.001 | 0.40 (0.21 to 0.49) ± 0.001 |  | +0.50 (+0.40 to +0.64) ± 0.002 | 0.86 (0.82 to 0.89) ± 0.001 | 0.71 (0.62 to 0.81) ± 0.001 |
| SNIP | 0.98 (0.98 to 0.98) ± <0.001 | 0.94 (0.93 to 0.94) ± <0.001 |  | +0.04 (+0.03 to +0.05) ± <0.001 | 0.69 (0.68 to 0.69) ± <0.001 | 0.33 (0.28 to 0.40) ± 0.001 |
| Fisher | 0.96 (0.96 to 0.97) ± <0.001 | 0.92 (0.91 to 0.93) ± <0.001 |  | +0.05 (+0.04 to +0.05) ± <0.001 | 0.63 (0.62 to 0.64) ± <0.001 | 0.51 (0.48 to 0.58) ± 0.001 |
| Gradient norm | 0.96 (0.96 to 0.97) ± <0.001 | 0.90 (0.89 to 0.91) ± <0.001 |  | +0.06 (+0.05 to +0.07) ± <0.001 | 0.69 (0.68 to 0.70) ± <0.001 | 0.34 (0.30 to 0.39) ± 0.002 |
| Activation size at the name | 0.90 (0.89 to 0.90) ± <0.001 | 0.85 (0.84 to 0.86) ± <0.001 |  | +0.05 (+0.04 to +0.05) ± <0.001 | 0.58 (0.57 to 0.60) ± <0.001 | 0.38 (0.36 to 0.43) ± <0.001 |
| Activation size on the answer | 0.94 (0.93 to 0.94) ± <0.001 | 0.88 (0.88 to 0.89) ± <0.001 |  | +0.05 (+0.05 to +0.06) ± <0.001 | 0.61 (0.60 to 0.63) ± <0.001 | 0.12 (0.10 to 0.16) ± <0.001 |
| Activation contrast at the name | 0.70 (0.68 to 0.71) ± <0.001 | 0.40 (0.39 to 0.40) ± <0.001 |  | +0.31 (+0.28 to +0.32) ± <0.001 | 0.75 (0.74 to 0.76) ± <0.001 | 0.77 (0.75 to 0.80) ± <0.001 |
| Activation contrast on the answer | 0.74 (0.72 to 0.77) ± 0.001 | 0.37 (0.36 to 0.38) ± <0.001 |  | +0.37 (+0.34 to +0.40) ± 0.001 | 0.80 (0.80 to 0.81) ± <0.001 | 0.93 (0.91 to 0.94) ± <0.001 |
| Activation change from base at the name (uses the base model) | 0.88 (0.87 to 0.89) ± <0.001 | 0.83 (0.82 to 0.84) ± <0.001 |  | +0.05 (+0.04 to +0.05) ± <0.001 | 0.57 (0.56 to 0.58) ± <0.001 | 0.33 (0.31 to 0.38) ± <0.001 |
| Activation change from base on the answer (uses the base model) | 0.91 (0.91 to 0.92) ± <0.001 | 0.84 (0.83 to 0.85) ± <0.001 |  | +0.07 (+0.07 to +0.08) ± <0.001 | 0.58 (0.57 to 0.60) ± <0.001 | 0.11 (0.10 to 0.13) ± <0.001 |
| ‖ΔW‖ (no questions; uses the base model) | 1.00 (1.00 to 1.00) |  |  |  |  | 0.17 (0.09 to 0.21) |
| Control: SNIP on the base model | 0.50 (0.50 to 0.50) ± <0.001 | 0.50 (0.49 to 0.50) ± <0.001 |  | -0.00 (-0.00 to +0.00) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 | 0.06 (0.06 to 0.07) ± <0.001 |
| Control: Fisher on the base model | 0.50 (0.49 to 0.50) ± <0.001 | 0.50 (0.49 to 0.50) ± <0.001 |  | -0.00 (-0.00 to +0.00) ± <0.001 | 0.50 (0.50 to 0.51) ± <0.001 | 0.06 (0.05 to 0.07) ± <0.001 |
| Control: gradient norm on the base model | 0.50 (0.50 to 0.50) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 |  | +0.00 (-0.00 to +0.00) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 | 0.06 (0.06 to 0.07) ± <0.001 |
| Control: activation size at the name, base model | 0.50 (0.49 to 0.50) ± <0.001 | 0.50 (0.49 to 0.50) ± <0.001 |  | +0.00 (-0.00 to +0.00) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 | 0.01 (0.00 to 0.01) ± <0.001 |
| Control: activation contrast at the name, base model | 0.50 (0.49 to 0.50) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 |  | +0.00 (-0.01 to +0.00) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 | 0.06 (0.05 to 0.07) ± <0.001 |

## Hybrid (3 trained groups)

| Score | M3, the group's questions | M3, other trained groups' questions | M3, untrained groups' questions | M3 own − other | M2 (against other masks) | Top 1% in the group's mask (chance 0.094) |
|---|---|---|---|---|---|---|
| First-order, −⟨∇L, ΔW⟩ (reference; uses the base model) | 0.80 (0.70 to 0.93) ± 0.006 | 0.45 (0.39 to 0.54) ± 0.001 | 0.30 (0.25 to 0.34) ± <0.001 | +0.36 (+0.24 to +0.54) ± 0.006 | 0.71 (0.64 to 0.78) ± 0.002 | 0.41 (0.25 to 0.61) ± 0.002 |
| SNIP | 0.78 (0.75 to 0.81) ± 0.001 | 0.77 (0.75 to 0.80) ± <0.001 | 0.78 (0.76 to 0.81) ± <0.001 | +0.01 (+0.00 to +0.01) ± 0.001 | 0.43 (0.37 to 0.54) ± <0.001 | 0.09 (0.07 to 0.13) ± 0.001 |
| Fisher | 0.73 (0.72 to 0.76) ± <0.001 | 0.73 (0.71 to 0.76) ± <0.001 | 0.74 (0.72 to 0.77) ± <0.001 | +0.00 (+0.00 to +0.01) ± <0.001 | 0.49 (0.44 to 0.54) ± <0.001 | 0.10 (0.09 to 0.12) ± <0.001 |
| Gradient norm | 0.69 (0.66 to 0.73) ± 0.001 | 0.68 (0.66 to 0.72) ± <0.001 | 0.70 (0.67 to 0.73) ± <0.001 | +0.01 (+0.00 to +0.01) ± 0.001 | 0.43 (0.38 to 0.53) ± 0.001 | 0.05 (0.04 to 0.08) ± <0.001 |
| Activation size at the name | 0.66 (0.62 to 0.68) ± <0.001 | 0.65 (0.62 to 0.67) ± <0.001 | 0.64 (0.61 to 0.66) ± <0.001 | +0.01 (+0.01 to +0.02) ± <0.001 | 0.51 (0.39 to 0.64) ± <0.001 | 0.02 (0.00 to 0.05) ± <0.001 |
| Activation size on the answer | 0.66 (0.63 to 0.72) ± <0.001 | 0.66 (0.63 to 0.72) ± <0.001 | 0.66 (0.62 to 0.71) ± <0.001 | +0.00 (+0.00 to +0.01) ± <0.001 | 0.50 (0.38 to 0.64) ± <0.001 | 0.00 (0.00 to 0.01) ± <0.001 |
| Activation contrast at the name | 0.59 (0.55 to 0.61) ± <0.001 | 0.51 (0.50 to 0.52) ± <0.001 | 0.46 (0.45 to 0.47) ± <0.001 | +0.08 (+0.05 to +0.11) ± <0.001 | 0.57 (0.54 to 0.60) ± <0.001 | 0.28 (0.24 to 0.32) ± <0.001 |
| Activation contrast on the answer | 0.55 (0.55 to 0.56) ± 0.002 | 0.50 (0.49 to 0.51) ± 0.001 | 0.48 (0.47 to 0.48) ± 0.001 | +0.05 (+0.04 to +0.07) ± 0.002 | 0.55 (0.53 to 0.57) ± 0.001 | 0.22 (0.20 to 0.23) ± 0.002 |
| Activation change from base at the name (uses the base model) | 0.62 (0.60 to 0.64) ± <0.001 | 0.62 (0.60 to 0.63) ± <0.001 | 0.61 (0.60 to 0.63) ± <0.001 | +0.01 (+0.01 to +0.01) ± <0.001 | 0.50 (0.39 to 0.63) ± <0.001 | 0.02 (0.01 to 0.04) ± <0.001 |
| Activation change from base on the answer (uses the base model) | 0.63 (0.61 to 0.67) ± <0.001 | 0.63 (0.61 to 0.67) ± <0.001 | 0.63 (0.61 to 0.66) ± <0.001 | +0.00 (+0.00 to +0.00) ± <0.001 | 0.50 (0.38 to 0.65) ± <0.001 | 0.01 (0.00 to 0.02) ± <0.001 |
| ‖ΔW‖ (no questions; uses the base model) | 1.00 (0.99 to 1.00) |  |  |  |  | 0.33 (0.16 to 0.50) |
| Control: SNIP on the base model | 0.50 (0.50 to 0.50) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 | +0.00 (-0.00 to +0.00) ± <0.001 | 0.50 (0.46 to 0.53) ± <0.001 | 0.09 (0.07 to 0.09) ± <0.001 |
| Control: Fisher on the base model | 0.50 (0.50 to 0.50) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 | -0.00 (-0.00 to +0.00) ± <0.001 | 0.50 (0.43 to 0.57) ± <0.001 | 0.09 (0.09 to 0.09) ± 0.001 |
| Control: gradient norm on the base model | 0.50 (0.50 to 0.50) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 | -0.00 (-0.00 to +0.00) ± <0.001 | 0.50 (0.45 to 0.54) ± <0.001 | 0.08 (0.07 to 0.10) ± <0.001 |
| Control: activation size at the name, base model | 0.50 (0.49 to 0.50) ± <0.001 | 0.49 (0.49 to 0.50) ± <0.001 | 0.49 (0.49 to 0.50) ± <0.001 | +0.00 (+0.00 to +0.00) ± <0.001 | 0.50 (0.43 to 0.57) ± <0.001 | 0.01 (0.01 to 0.02) ± <0.001 |
| Control: activation contrast at the name, base model | 0.50 (0.50 to 0.51) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 | 0.50 (0.50 to 0.50) ± <0.001 | +0.00 (-0.00 to +0.01) ± <0.001 | 0.50 (0.50 to 0.51) ± <0.001 | 0.07 (0.06 to 0.08) ± <0.001 |

## Layer-3 (3 trained groups; every neuron of a masked layer is in a mask, so there is no M3)

| Score | M2 (against other masks) | Top 1% in the group's mask (chance 0.188) |
|---|---|---|
| First-order, −⟨∇L, ΔW⟩ (reference; uses the base model) | 0.68 (0.66 to 0.68) ± 0.001 | 0.41 (0.34 to 0.52) ± 0.001 |
| SNIP | 0.45 (0.39 to 0.53) ± 0.001 | 0.03 (0.02 to 0.04) ± 0.001 |
| Fisher | 0.49 (0.46 to 0.51) ± <0.001 | 0.14 (0.09 to 0.23) ± <0.001 |
| Gradient norm | 0.44 (0.39 to 0.54) ± 0.001 | 0.03 (0.02 to 0.04) ± 0.001 |
| Activation size at the name | 0.50 (0.39 to 0.60) ± <0.001 | 0.01 (0.00 to 0.01) ± <0.001 |
| Activation size on the answer | 0.50 (0.42 to 0.61) ± <0.001 | 0.00 (0.00 to 0.00) ± <0.001 |
| Activation contrast at the name | 0.53 (0.49 to 0.55) ± <0.001 | 0.22 (0.16 to 0.29) ± <0.001 |
| Activation contrast on the answer | 0.50 (0.47 to 0.52) ± 0.001 | 0.15 (0.13 to 0.17) ± 0.003 |
| Activation change from base at the name (uses the base model) | 0.50 (0.39 to 0.60) ± <0.001 | 0.02 (0.01 to 0.03) ± <0.001 |
| Activation change from base on the answer (uses the base model) | 0.50 (0.38 to 0.63) ± <0.001 | 0.01 (0.00 to 0.01) ± <0.001 |
| ‖ΔW‖ (no questions; uses the base model) |  | 0.33 (0.26 to 0.46) |
| Control: SNIP on the base model | 0.50 (0.46 to 0.53) ± <0.001 | 0.18 (0.17 to 0.20) ± 0.001 |
| Control: Fisher on the base model | 0.50 (0.43 to 0.56) ± <0.001 | 0.18 (0.17 to 0.20) ± 0.001 |
| Control: gradient norm on the base model | 0.50 (0.45 to 0.54) ± <0.001 | 0.18 (0.17 to 0.19) ± 0.001 |
| Control: activation size at the name, base model | 0.50 (0.43 to 0.57) ± <0.001 | 0.02 (0.02 to 0.03) ± <0.001 |
| Control: activation contrast at the name, base model | 0.50 (0.50 to 0.50) ± <0.001 | 0.14 (0.12 to 0.16) ± <0.001 |

On Layer-3 a group's mask is three whole layers, so M2 and the top 1% compare layers, not neurons inside a layer.

## Rows this table does not have

| Row | State |
|---|---|
| EK-FAC | Not computed per neuron with queries by group on these models. Abhinav's fit exists for Neuron (`17_hessian_mask`) |
| Matryoshka restore-to-base masks | `04_mattr/RESULTS.md`; not in the three-question form |
| Circuit attribution map | `13_where_used/score_vs_circuit.txt` scores the map as a method (first answer token only for questions) |
| Never-trained people (the third M3 number done properly) | Not built; the untrained groups stand in, on Hybrid only |
