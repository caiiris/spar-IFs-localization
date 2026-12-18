# 30_group_projection, Hybrid

Mean question gradient per group over all MLP weights; prompts per group {0: 6580, 1: 6620, 2: 6810, 3: 6780, 4: 6870, 5: 6890}.
Cosine between two groups' mean gradients: mean 0.157, range -0.264 to 0.787.

Mean cosine between groups, per module and layer:

| Module | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gate_proj | 0.15 | 0.11 | 0.12 | 0.12 | 0.12 | 0.12 | 0.07 | 0.10 | 0.08 | 0.12 | 0.23 | 0.13 | 0.24 | 0.30 | 0.32 | 0.31 |
| up_proj | 0.15 | 0.11 | 0.13 | 0.12 | 0.10 | 0.12 | 0.07 | 0.10 | 0.07 | 0.14 | 0.23 | 0.15 | 0.23 | 0.32 | 0.46 | 0.50 |
| down_proj | 0.19 | 0.12 | 0.14 | 0.13 | 0.14 | 0.14 | 0.14 | 0.18 | 0.16 | 0.20 | 0.20 | 0.24 | 0.33 | 0.42 | 0.42 | 0.38 |

Per trained group. `removed`: share of the squared norm in the span of the other five groups. Top 100: share in the group's mask, over all layers / within each layer (mean over the group's layers). Spearman: per-neuron norm, raw against projected.

| Group | removed, global | removed, per module | top 100 raw | projected, global | projected, per module | size ratio | Spearman raw vs global | raw vs per module |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.333 | 0.391 | 0.06 / 0.57 | 0.09 / 0.56 | 0.09 / 0.59 | 0.05 / 0.62 | 0.969 | 0.980 |
| 3 | 0.490 | 0.518 | 0.02 / 0.70 | 0.03 / 0.71 | 0.03 / 0.71 | 0.00 / 0.56 | 0.960 | 0.969 |
| 5 | 0.446 | 0.463 | 0.05 / 0.64 | 0.08 / 0.60 | 0.08 / 0.64 | 0.05 / 0.78 | 0.968 | 0.975 |
