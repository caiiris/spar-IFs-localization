# 23_circuit_off: single MLP layers by whose mask they are in (written by `lab1b/window8_summary.py`, CPU, saved files)

Layer-3 and Hybrid give each trained group three MLP layers (Hybrid: half of each). Each masked layer is therefore *the group's* layer for the units
of one group and *another group's* layer for the units of the two other groups, at the same depth. One node (the MLP layer at the name, or at the read
position) is replaced by the mean over other people. `drop`: fall in the log-probability of the right token, nats. `lost`: share of units whose top
token is no longer right. Intervals: 95% bootstrap over units. Units the model answers, all four fields pooled unless a field is named.

## Layer-3

Masked layers and their group: 5: group 0, 6: group 3, 7: group 5, 8: group 0, 9: group 3, 10: group 5, 11: group 0, 12: group 3, 13: group 5. Unmasked: 0, 1, 2, 3, 4, 14, 15.

### MLP layer at the name

| Field | Units | The group's layers: drop | Other groups' layers: drop | Difference (paired by unit) | Unmasked layers: drop | Lost: the group's / other groups' / unmasked |
|---|---|---|---|---|---|---|
| all four | 158 | 1.80 (1.53 to 2.07) | 0.65 (0.55 to 0.76) | 1.15 (0.93 to 1.38) | 0.90 (0.77 to 1.05) | 0.43 / 0.21 / 0.25 |
| Birth City | 46 | 2.67 (2.18 to 3.17) | 0.98 (0.78 to 1.20) | 1.69 (1.25 to 2.15) | 1.32 (1.07 to 1.57) | 0.59 / 0.33 / 0.37 |
| Driver's License | 44 | 2.16 (1.74 to 2.61) | 0.78 (0.62 to 0.96) | 1.38 (0.99 to 1.81) | 1.31 (1.10 to 1.53) | 0.52 / 0.22 / 0.34 |
| Email Address | 57 | 0.79 (0.45 to 1.20) | 0.30 (0.19 to 0.43) | 0.49 (0.20 to 0.84) | 0.24 (0.14 to 0.36) | 0.20 / 0.10 / 0.09 |
| Phone Number | 11 | 1.90 (1.32 to 2.56) | 0.57 (0.39 to 0.76) | 1.33 (0.70 to 2.07) | 0.96 (0.42 to 1.61) | 0.55 / 0.20 / 0.30 |

Per layer (all four fields): drop for the units of the layer's group against the units of the other two groups.

| Layer (group) | Units of the layer's group | Units of the other groups | Difference |
|---|---|---|---|
| 5 (0) | 3.58 (2.69 to 4.50) n=43 | 0.66 (0.48 to 0.85) n=115 | 2.92 (2.01 to 3.83) |
| 6 (3) | 2.05 (1.45 to 2.71) n=49 | 0.79 (0.55 to 1.07) n=109 | 1.26 (0.57 to 1.97) |
| 7 (5) | 2.07 (1.57 to 2.62) n=66 | 0.94 (0.69 to 1.22) n=92 | 1.14 (0.56 to 1.78) |
| 8 (0) | 2.92 (2.25 to 3.60) n=43 | 0.69 (0.48 to 0.93) n=115 | 2.22 (1.54 to 2.94) |
| 9 (3) | 1.72 (1.27 to 2.21) n=49 | 0.86 (0.63 to 1.11) n=109 | 0.86 (0.36 to 1.38) |
| 10 (5) | 2.28 (1.75 to 2.89) n=66 | 0.99 (0.77 to 1.23) n=92 | 1.29 (0.69 to 1.94) |
| 11 (0) | 2.25 (1.49 to 3.12) n=43 | 0.82 (0.60 to 1.05) n=115 | 1.44 (0.64 to 2.30) |
| 12 (3) | 0.04 (-0.00 to 0.11) n=49 | 0.09 (0.02 to 0.19) n=109 | -0.05 (-0.16 to 0.05) |
| 13 (5) | 0.02 (0.01 to 0.04) n=66 | 0.02 (0.01 to 0.03) n=92 | 0.01 (-0.01 to 0.03) |

### MLP layer at the read position

| Field | Units | The group's layers: drop | Other groups' layers: drop | Difference (paired by unit) | Unmasked layers: drop | Lost: the group's / other groups' / unmasked |
|---|---|---|---|---|---|---|
| all four | 158 | 1.87 (1.64 to 2.08) | 0.88 (0.76 to 1.02) | 0.99 (0.81 to 1.16) | 0.45 (0.40 to 0.51) | 0.28 / 0.20 / 0.12 |
| Birth City | 46 | 2.56 (2.29 to 2.83) | 1.09 (0.89 to 1.29) | 1.46 (1.13 to 1.77) | 0.58 (0.50 to 0.66) | 0.39 / 0.26 / 0.16 |
| Driver's License | 44 | 2.91 (2.61 to 3.20) | 1.58 (1.37 to 1.81) | 1.33 (0.97 to 1.70) | 0.67 (0.60 to 0.75) | 0.40 / 0.32 / 0.17 |
| Email Address | 57 | 0.40 (0.23 to 0.61) | 0.10 (0.06 to 0.16) | 0.30 (0.12 to 0.52) | 0.15 (0.10 to 0.22) | 0.08 / 0.04 / 0.04 |
| Phone Number | 11 | 2.46 (1.93 to 3.03) | 1.26 (0.89 to 1.66) | 1.20 (0.80 to 1.60) | 0.58 (0.41 to 0.77) | 0.42 / 0.36 / 0.17 |

Per layer (all four fields): drop for the units of the layer's group against the units of the other two groups.

| Layer (group) | Units of the layer's group | Units of the other groups | Difference |
|---|---|---|---|
| 5 (0) | 0.02 (-0.01 to 0.05) n=43 | 0.01 (-0.00 to 0.02) n=115 | 0.01 (-0.02 to 0.04) |
| 6 (3) | -0.02 (-0.03 to -0.00) n=49 | -0.00 (-0.02 to 0.02) n=109 | -0.02 (-0.04 to 0.01) |
| 7 (5) | 0.02 (0.00 to 0.04) n=66 | 0.01 (-0.01 to 0.03) n=92 | 0.01 (-0.02 to 0.04) |
| 8 (0) | 0.08 (0.02 to 0.14) n=43 | 0.03 (0.01 to 0.05) n=115 | 0.05 (-0.01 to 0.12) |
| 9 (3) | 0.43 (0.25 to 0.63) n=49 | 0.26 (0.15 to 0.40) n=109 | 0.16 (-0.05 to 0.39) |
| 10 (5) | 0.62 (0.38 to 0.88) n=66 | 0.64 (0.43 to 0.88) n=92 | -0.02 (-0.36 to 0.31) |
| 11 (0) | 4.21 (3.21 to 5.30) n=43 | 1.44 (1.12 to 1.79) n=115 | 2.77 (1.63 to 3.89) |
| 12 (3) | 5.29 (4.17 to 6.45) n=49 | 2.92 (2.36 to 3.50) n=109 | 2.37 (1.07 to 3.68) |
| 13 (5) | 5.75 (4.88 to 6.62) n=66 | 2.81 (2.29 to 3.35) n=92 | 2.93 (1.89 to 4.00) |

## Hybrid

Masked layers and their group: 5: group 0, 6: group 3, 7: group 5, 8: group 0, 9: group 3, 10: group 5, 11: group 0, 12: group 3, 13: group 5. Unmasked: 0, 1, 2, 3, 4, 14, 15.

### MLP layer at the name

| Field | Units | The group's layers: drop | Other groups' layers: drop | Difference (paired by unit) | Unmasked layers: drop | Lost: the group's / other groups' / unmasked |
|---|---|---|---|---|---|---|
| all four | 62 | 2.11 (1.68 to 2.58) | 0.91 (0.73 to 1.09) | 1.20 (0.82 to 1.62) | 0.75 (0.57 to 0.95) | 0.45 / 0.29 / 0.23 |
| Birth City | 18 | 3.15 (2.25 to 4.08) | 1.18 (0.89 to 1.50) | 1.97 (1.16 to 2.81) | 1.44 (1.10 to 1.79) | 0.54 / 0.34 / 0.37 |
| Email Address | 39 | 1.65 (1.20 to 2.14) | 0.78 (0.55 to 1.02) | 0.87 (0.44 to 1.37) | 0.44 (0.26 to 0.65) | 0.38 / 0.26 / 0.15 |

Per layer (all four fields): drop for the units of the layer's group against the units of the other two groups.

| Layer (group) | Units of the layer's group | Units of the other groups | Difference |
|---|---|---|---|
| 5 (0) | 2.58 (1.02 to 4.74) n=11 | 0.77 (0.42 to 1.16) n=51 | 1.82 (0.21 to 3.85) |
| 6 (3) | 3.08 (1.92 to 4.42) n=23 | 1.09 (0.60 to 1.63) n=39 | 1.98 (0.68 to 3.42) |
| 7 (5) | 2.77 (1.82 to 3.74) n=28 | 1.08 (0.64 to 1.58) n=34 | 1.68 (0.70 to 2.74) |
| 8 (0) | 2.25 (0.86 to 3.97) n=11 | 0.73 (0.42 to 1.07) n=51 | 1.52 (0.02 to 3.21) |
| 9 (3) | 2.66 (1.78 to 3.68) n=23 | 1.59 (0.96 to 2.31) n=39 | 1.08 (-0.11 to 2.25) |
| 10 (5) | 3.54 (2.50 to 4.65) n=28 | 1.43 (0.95 to 1.98) n=34 | 2.11 (0.90 to 3.34) |
| 11 (0) | 1.35 (0.43 to 2.43) n=11 | 1.27 (0.84 to 1.75) n=51 | 0.07 (-0.92 to 1.24) |
| 12 (3) | 0.45 (0.21 to 0.74) n=23 | 0.13 (-0.04 to 0.32) n=39 | 0.33 (0.04 to 0.66) |
| 13 (5) | 0.20 (-0.02 to 0.51) n=28 | 0.04 (-0.03 to 0.10) n=34 | 0.16 (-0.07 to 0.48) |

### MLP layer at the read position

| Field | Units | The group's layers: drop | Other groups' layers: drop | Difference (paired by unit) | Unmasked layers: drop | Lost: the group's / other groups' / unmasked |
|---|---|---|---|---|---|---|
| all four | 62 | 1.22 (0.88 to 1.55) | 0.35 (0.22 to 0.50) | 0.86 (0.60 to 1.13) | 0.32 (0.24 to 0.40) | 0.23 / 0.12 / 0.10 |
| Birth City | 18 | 2.67 (2.25 to 3.13) | 0.74 (0.53 to 0.96) | 1.94 (1.46 to 2.43) | 0.50 (0.35 to 0.69) | 0.37 / 0.19 / 0.15 |
| Email Address | 39 | 0.42 (0.23 to 0.65) | 0.03 (-0.01 to 0.07) | 0.39 (0.21 to 0.62) | 0.21 (0.14 to 0.29) | 0.14 / 0.05 / 0.07 |

Per layer (all four fields): drop for the units of the layer's group against the units of the other two groups.

| Layer (group) | Units of the layer's group | Units of the other groups | Difference |
|---|---|---|---|
| 5 (0) | 0.03 (-0.04 to 0.10) n=11 | 0.02 (-0.00 to 0.05) n=51 | 0.01 (-0.06 to 0.09) |
| 6 (3) | -0.00 (-0.03 to 0.02) n=23 | 0.00 (-0.02 to 0.03) n=39 | -0.00 (-0.04 to 0.03) |
| 7 (5) | -0.03 (-0.06 to 0.00) n=28 | -0.03 (-0.06 to 0.00) n=34 | -0.00 (-0.04 to 0.05) |
| 8 (0) | 0.04 (-0.07 to 0.15) n=11 | 0.01 (-0.02 to 0.05) n=51 | 0.02 (-0.09 to 0.15) |
| 9 (3) | 0.07 (-0.08 to 0.26) n=23 | 0.03 (-0.10 to 0.16) n=39 | 0.04 (-0.17 to 0.26) |
| 10 (5) | 0.06 (-0.03 to 0.17) n=28 | 0.22 (0.05 to 0.41) n=34 | -0.15 (-0.38 to 0.04) |
| 11 (0) | 2.43 (0.70 to 4.25) n=11 | 0.55 (0.25 to 0.92) n=51 | 1.88 (0.15 to 3.77) |
| 12 (3) | 3.13 (1.75 to 4.60) n=23 | 1.35 (0.65 to 2.18) n=39 | 1.77 (0.13 to 3.46) |
| 13 (5) | 4.43 (3.03 to 5.89) n=28 | 1.20 (0.58 to 1.86) n=34 | 3.24 (1.56 to 4.99) |

