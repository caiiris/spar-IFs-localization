# 30_group_projection, Layer-3

Mean question gradient per group over all MLP weights; prompts per group {0: 6580, 1: 6620, 2: 6810, 3: 6780, 4: 6870, 5: 6890}.
Cosine between two groups' mean gradients: mean 0.088, range -0.457 to 0.789.

Mean cosine between groups, per module and layer:

| Module | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gate_proj | 0.03 | 0.00 | 0.02 | 0.05 | 0.06 | 0.11 | 0.14 | 0.16 | 0.18 | 0.16 | 0.15 | 0.18 | 0.14 | 0.15 | 0.16 | 0.20 |
| up_proj | 0.04 | 0.01 | 0.02 | 0.05 | 0.06 | 0.11 | 0.14 | 0.16 | 0.16 | 0.17 | 0.15 | 0.18 | 0.15 | 0.18 | 0.21 | 0.31 |
| down_proj | 0.03 | 0.02 | 0.05 | 0.06 | 0.09 | 0.16 | 0.18 | 0.19 | 0.19 | 0.18 | 0.18 | 0.19 | 0.16 | 0.20 | 0.24 | 0.31 |

Per trained group. `removed`: share of the squared norm in the span of the other five groups. Top 100: share in the group's mask, over all layers / within each layer (mean over the group's layers). Spearman: per-neuron norm, raw against projected.

| Group | removed, global | removed, per module | top 100 raw | projected, global | projected, per module | size ratio | Spearman raw vs global | raw vs per module |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.464 | 0.547 | 0.04 / 1.00 | 0.16 / 1.00 | 0.12 / 1.00 | 0.00 / 1.00 | 0.925 | 0.963 |
| 3 | 0.649 | 0.666 | 0.02 / 1.00 | 0.08 / 1.00 | 0.07 / 1.00 | 0.00 / 1.00 | 0.891 | 0.923 |
| 5 | 0.541 | 0.569 | 0.05 / 1.00 | 0.13 / 1.00 | 0.13 / 1.00 | 0.03 / 1.00 | 0.912 | 0.945 |
