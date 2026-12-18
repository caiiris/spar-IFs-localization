# 30_group_projection, Neuron

Mean question gradient per group over all MLP weights; prompts per group {0: 6580, 1: 6620, 2: 6810, 3: 6780, 4: 6870, 5: 6890}.
Cosine between two groups' mean gradients: mean 0.391, range 0.084 to 0.532.

Mean cosine between groups, per module and layer:

| Module | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gate_proj | 0.58 | 0.47 | 0.45 | 0.32 | 0.31 | 0.26 | 0.19 | 0.15 | 0.12 | -0.01 | 0.09 | 0.11 | 0.01 | 0.03 | 0.03 | 0.07 |
| up_proj | 0.61 | 0.47 | 0.43 | 0.34 | 0.32 | 0.28 | 0.19 | 0.16 | 0.14 | 0.00 | 0.10 | 0.10 | 0.01 | 0.03 | 0.04 | 0.15 |
| down_proj | 0.58 | 0.50 | 0.47 | 0.50 | 0.47 | 0.43 | 0.36 | 0.30 | 0.19 | 0.16 | 0.16 | 0.11 | 0.04 | 0.03 | 0.09 | 0.26 |

Per trained group. `removed`: share of the squared norm in the span of the other five groups. Top 100: share in the group's mask, over all layers / within each layer (mean over the group's layers). Spearman: per-neuron norm, raw against projected.

| Group | removed, global | removed, per module | top 100 raw | projected, global | projected, per module | size ratio | Spearman raw vs global | raw vs per module |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.121 | 0.230 | 0.29 / 0.44 | 0.31 / 0.47 | 0.27 / 0.46 | 0.98 / 0.58 | 0.980 | 0.988 |
| 1 | 0.440 | 0.486 | 0.23 / 0.43 | 0.34 / 0.49 | 0.36 / 0.49 | 1.00 / 0.72 | 0.923 | 0.958 |
| 2 | 0.381 | 0.423 | 0.23 / 0.46 | 0.39 / 0.51 | 0.41 / 0.51 | 1.00 / 0.77 | 0.945 | 0.964 |
| 3 | 0.398 | 0.450 | 0.16 / 0.44 | 0.34 / 0.50 | 0.35 / 0.50 | 0.93 / 0.80 | 0.934 | 0.966 |
| 4 | 0.388 | 0.419 | 0.15 / 0.41 | 0.34 / 0.46 | 0.31 / 0.46 | 0.94 / 0.80 | 0.942 | 0.958 |
| 5 | 0.433 | 0.473 | 0.19 / 0.39 | 0.32 / 0.46 | 0.33 / 0.47 | 0.97 / 0.79 | 0.939 | 0.960 |
