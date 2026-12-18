# 23_circuit_off, Layer-3

Units: a person and a field, read at the token that holds the fact; only units the model answers (the right token is its top token).
`drop`: fall in the log-probability of the right token, nats, mean over units (95% bootstrap over units).
`right` / `other person's` / `base` / `else`: share of units whose top token is the right one / another token that is some person's
fact token for this field / the base model's top token (when it is neither of the first two) / anything else.

## Birth City: 46 units answered of 60; 60 people; circuit 48 nodes (14 heads, 7 MLPs at the read position, 23 nodes at the name)

| Ablation | Set | drop | right | other person's | base | else | median rank |
|---|---|---|---|---|---|---|---|
| mean | none | 0.00 (0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| mean | circuit | 7.61 (6.82 to 8.42) | 0.00 | 0.50 | 0.02 | 0.48 | 216 |
| mean | hop | 7.43 (6.65 to 8.17) | 0.00 | 0.52 | 0.00 | 0.48 | 237 |
| mean | write | 7.32 (6.51 to 8.15) | 0.00 | 0.54 | 0.02 | 0.43 | 202 |
| mean | name | 7.05 (6.20 to 7.86) | 0.00 | 0.50 | 0.00 | 0.50 | 164 |
| mean | rest | 0.16 (-0.00 to 0.33) | 0.83 | 0.11 | 0.00 | 0.07 | 0 |
| mean | all | 7.69 (6.91 to 8.49) | 0.00 | 0.50 | 0.02 | 0.48 | 214 |
| mean | random | 7.49 (6.78 to 8.22) | 0.01 | 0.47 | 0.01 | 0.51 | 214 |
| zero | none | -0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| zero | circuit | 14.16 (13.13 to 15.12) | 0.00 | 0.00 | 0.00 | 1.00 | 11274 |
| zero | hop | 6.86 (6.24 to 7.49) | 0.00 | 0.30 | 0.00 | 0.70 | 220 |
| zero | write | 14.52 (13.51 to 15.61) | 0.00 | 0.00 | 0.00 | 1.00 | 3479 |
| zero | name | 6.68 (6.21 to 7.17) | 0.00 | 0.22 | 0.00 | 0.78 | 251 |
| zero | rest | 12.22 (11.45 to 12.96) | 0.00 | 0.07 | 0.00 | 0.93 | 33824 |
| zero | all | 13.26 (12.76 to 13.74) | 0.00 | 0.00 | 0.00 | 1.00 | 71277 |
| zero | random | 10.76 (9.94 to 11.50) | 0.01 | 0.14 | 0.00 | 0.84 | 6492 |
| base | none | -0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| base | circuit | 8.72 (7.93 to 9.50) | 0.00 | 0.39 | 0.30 | 0.30 | 1460 |
| base | hop | 6.26 (5.79 to 6.79) | 0.00 | 0.30 | 0.02 | 0.67 | 120 |
| base | write | 8.51 (7.81 to 9.22) | 0.00 | 0.15 | 0.24 | 0.61 | 1359 |
| base | name | 6.26 (5.73 to 6.86) | 0.02 | 0.22 | 0.04 | 0.72 | 206 |
| base | rest | 9.04 (8.43 to 9.66) | 0.00 | 0.39 | 0.33 | 0.28 | 1091 |
| base | all | 9.09 (8.35 to 9.86) | 0.00 | 0.13 | 0.17 | 0.70 | 1530 |
| base | random | 8.89 (8.15 to 9.57) | 0.00 | 0.30 | 0.20 | 0.51 | 1484 |
| resample | none | -0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| resample | circuit | 9.45 (8.78 to 10.08) | 0.00 | 0.59 | 0.00 | 0.41 | 791 |
| resample | hop | 9.28 (8.62 to 9.91) | 0.00 | 0.59 | 0.01 | 0.41 | 723 |
| resample | write | 8.92 (8.30 to 9.55) | 0.00 | 0.49 | 0.00 | 0.51 | 698 |
| resample | name | 8.66 (7.99 to 9.28) | 0.00 | 0.49 | 0.01 | 0.50 | 545 |
| resample | rest | 0.72 (0.47 to 0.96) | 0.70 | 0.14 | 0.01 | 0.15 | 0 |
| resample | all | 9.47 (8.82 to 10.16) | 0.00 | 0.59 | 0.00 | 0.41 | 809 |
| resample | random | 8.92 (8.34 to 9.50) | 0.00 | 0.50 | 0.00 | 0.49 | 774 |

Backups under mean ablation: nodes whose effect is larger once the hop heads are out (nats; 95% over units for the difference).

| Node | Alone | With the hop out | Difference |
|---|---|---|---|
| head|15|5 | -0.04 | 0.11 | 0.15 (0.04 to 0.27) |
| head|10|1 | -0.04 | 0.05 | 0.09 (0.02 to 0.14) |
| head|9|7 | -0.03 | 0.03 | 0.06 (0.02 to 0.11) |
| attn|5|mid | -0.01 | 0.05 | 0.06 (0.02 to 0.11) |
| head|15|11 | 0.00 | 0.06 | 0.06 (0.01 to 0.11) |
| attn|6|name | -0.06 | -0.01 | 0.05 (-0.03 to 0.13) |
| head|12|14 | 0.03 | 0.07 | 0.05 (-0.00 to 0.10) |
| head|13|3 | -0.02 | 0.02 | 0.04 (0.01 to 0.08) |
| attn|3|mid | -0.03 | 0.01 | 0.03 (-0.03 to 0.10) |
| attn|6|mid | -0.02 | 0.02 | 0.03 (-0.00 to 0.07) |
| head|11|14 | -0.00 | 0.03 | 0.03 (-0.02 to 0.09) |
| head|9|8 | 0.00 | 0.02 | 0.02 (-0.01 to 0.04) |

Largest single nodes under mean ablation (drop, nats): mlp|13|last 5.75, mlp|12|last 4.99, head|12|11 3.16, mlp|1|name 3.03, mlp|10|name 2.87, mlp|11|last 2.72, mlp|14|last 2.66, attn|1|name 2.39

## Driver's License: 44 units answered of 60; 60 people; circuit 48 nodes (17 heads, 7 MLPs at the read position, 24 nodes at the name)

| Ablation | Set | drop | right | other person's | base | else | median rank |
|---|---|---|---|---|---|---|---|
| mean | none | 0.00 (0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| mean | circuit | 7.29 (6.85 to 7.76) | 0.00 | 0.59 | 0.00 | 0.41 | 266 |
| mean | hop | 7.54 (6.82 to 8.20) | 0.00 | 0.66 | 0.00 | 0.34 | 224 |
| mean | write | 7.23 (6.74 to 7.72) | 0.00 | 0.64 | 0.00 | 0.36 | 214 |
| mean | name | 7.21 (6.43 to 8.01) | 0.02 | 0.57 | 0.00 | 0.41 | 201 |
| mean | rest | 0.30 (0.08 to 0.57) | 0.91 | 0.07 | 0.00 | 0.02 | 0 |
| mean | all | 7.29 (6.83 to 7.75) | 0.00 | 0.64 | 0.00 | 0.36 | 275 |
| mean | random | 7.19 (6.68 to 7.65) | 0.00 | 0.55 | 0.00 | 0.45 | 248 |
| zero | none | -0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| zero | circuit | 19.15 (18.59 to 19.72) | 0.00 | 0.00 | 0.00 | 1.00 | 21064 |
| zero | hop | 6.80 (6.38 to 7.23) | 0.00 | 0.41 | 0.00 | 0.59 | 454 |
| zero | write | 16.34 (15.64 to 17.03) | 0.00 | 0.00 | 0.00 | 1.00 | 20963 |
| zero | name | 6.25 (5.90 to 6.62) | 0.00 | 0.80 | 0.00 | 0.20 | 262 |
| zero | rest | 12.07 (11.47 to 12.70) | 0.00 | 0.00 | 0.00 | 1.00 | 24018 |
| zero | all | 13.53 (12.99 to 14.03) | 0.00 | 0.00 | 0.00 | 1.00 | 78195 |
| zero | random | 11.39 (10.91 to 11.89) | 0.00 | 0.00 | 0.08 | 0.92 | 4974 |
| base | none | -0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| base | circuit | 8.21 (7.77 to 8.59) | 0.00 | 0.80 | 0.07 | 0.14 | 784 |
| base | hop | 6.52 (6.03 to 6.98) | 0.00 | 0.66 | 0.00 | 0.34 | 308 |
| base | write | 8.00 (7.57 to 8.42) | 0.00 | 0.59 | 0.09 | 0.32 | 806 |
| base | name | 5.72 (5.37 to 6.02) | 0.02 | 0.61 | 0.00 | 0.36 | 110 |
| base | rest | 7.54 (7.20 to 7.89) | 0.00 | 0.02 | 0.09 | 0.89 | 612 |
| base | all | 9.01 (8.56 to 9.41) | 0.00 | 0.09 | 0.36 | 0.55 | 938 |
| base | random | 8.46 (8.08 to 8.83) | 0.00 | 0.12 | 0.14 | 0.74 | 956 |
| resample | none | -0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| resample | circuit | 9.97 (9.42 to 10.50) | 0.00 | 0.84 | 0.00 | 0.16 | 964 |
| resample | hop | 9.92 (9.38 to 10.46) | 0.00 | 0.83 | 0.00 | 0.17 | 852 |
| resample | write | 9.76 (9.23 to 10.30) | 0.00 | 0.83 | 0.00 | 0.17 | 963 |
| resample | name | 8.31 (7.83 to 8.81) | 0.00 | 0.55 | 0.00 | 0.45 | 407 |
| resample | rest | 0.62 (0.38 to 0.90) | 0.79 | 0.11 | 0.00 | 0.11 | 0 |
| resample | all | 9.98 (9.42 to 10.48) | 0.00 | 0.84 | 0.00 | 0.16 | 998 |
| resample | random | 9.36 (8.88 to 9.88) | 0.00 | 0.72 | 0.00 | 0.28 | 692 |

Backups under mean ablation: nodes whose effect is larger once the hop heads are out (nats; 95% over units for the difference).

| Node | Alone | With the hop out | Difference |
|---|---|---|---|
| head|9|9 | -0.00 | 0.04 | 0.04 (0.01 to 0.08) |
| head|9|14 | -0.02 | 0.03 | 0.04 (-0.02 to 0.10) |
| head|11|13 | -0.01 | 0.03 | 0.04 (-0.01 to 0.09) |
| head|13|9 | 0.01 | 0.04 | 0.04 (0.01 to 0.07) |
| head|10|3 | -0.02 | 0.02 | 0.03 (0.01 to 0.05) |
| mlp|8|prefix | -0.00 | 0.03 | 0.03 (0.00 to 0.06) |
| head|13|3 | -0.01 | 0.02 | 0.03 (-0.00 to 0.06) |
| head|13|4 | -0.00 | 0.02 | 0.02 (-0.00 to 0.05) |
| mlp|0|mid | -0.01 | 0.02 | 0.02 (-0.00 to 0.05) |
| attn|2|prefix | -0.00 | 0.02 | 0.02 (-0.01 to 0.06) |
| attn|5|mid | -0.01 | 0.01 | 0.02 (-0.02 to 0.06) |
| mlp|1|mid | 0.00 | 0.02 | 0.02 (-0.02 to 0.06) |

Largest single nodes under mean ablation (drop, nats): mlp|12|last 6.42, mlp|13|last 6.03, mlp|11|last 3.63, mlp|1|name 2.84, mlp|14|last 2.70, attn|1|name 2.14, mlp|5|name 2.11, head|12|11 2.08

## Email Address: 57 units answered of 60; 60 people; circuit 48 nodes (20 heads, 7 MLPs at the read position, 21 nodes at the name)

| Ablation | Set | drop | right | other person's | base | else | median rank |
|---|---|---|---|---|---|---|---|
| mean | none | 0.00 (0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| mean | circuit | 6.98 (6.29 to 7.69) | 0.02 | 0.98 | 0.00 | 0.00 | 62 |
| mean | hop | 6.46 (5.80 to 7.10) | 0.05 | 0.95 | 0.00 | 0.00 | 45 |
| mean | write | 1.94 (1.31 to 2.65) | 0.61 | 0.21 | 0.09 | 0.09 | 0 |
| mean | name | 3.47 (2.75 to 4.19) | 0.42 | 0.49 | 0.02 | 0.07 | 1 |
| mean | rest | 0.50 (0.26 to 0.80) | 0.82 | 0.11 | 0.00 | 0.07 | 0 |
| mean | all | 7.17 (6.48 to 7.95) | 0.02 | 0.98 | 0.00 | 0.00 | 62 |
| mean | random | 4.06 (3.50 to 4.67) | 0.25 | 0.70 | 0.02 | 0.04 | 5 |
| zero | none | -0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| zero | circuit | 15.37 (13.95 to 16.72) | 0.00 | 0.11 | 0.00 | 0.89 | 1714 |
| zero | hop | 5.00 (4.49 to 5.54) | 0.09 | 0.84 | 0.00 | 0.07 | 22 |
| zero | write | 10.13 (8.98 to 11.41) | 0.00 | 0.00 | 0.00 | 1.00 | 137 |
| zero | name | 5.76 (5.26 to 6.34) | 0.00 | 0.98 | 0.00 | 0.02 | 31 |
| zero | rest | 11.51 (10.83 to 12.15) | 0.00 | 0.00 | 0.00 | 1.00 | 16497 |
| zero | all | 13.43 (13.08 to 13.78) | 0.00 | 0.00 | 0.00 | 1.00 | 56795 |
| zero | random | 10.97 (10.35 to 11.66) | 0.00 | 0.18 | 0.00 | 0.82 | 1753 |
| base | none | -0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| base | circuit | 3.37 (2.83 to 3.96) | 0.25 | 0.11 | 0.47 | 0.18 | 2 |
| base | hop | 1.09 (0.53 to 1.71) | 0.84 | 0.12 | 0.00 | 0.04 | 0 |
| base | write | 4.75 (4.16 to 5.38) | 0.18 | 0.04 | 0.04 | 0.75 | 10 |
| base | name | 1.39 (0.79 to 2.06) | 0.75 | 0.18 | 0.00 | 0.07 | 0 |
| base | rest | 5.70 (5.17 to 6.19) | 0.04 | 0.19 | 0.00 | 0.77 | 47 |
| base | all | 3.69 (3.16 to 4.20) | 0.30 | 0.11 | 0.46 | 0.14 | 4 |
| base | random | 3.84 (3.37 to 4.37) | 0.11 | 0.09 | 0.38 | 0.43 | 3 |
| resample | none | -0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| resample | circuit | 10.83 (10.34 to 11.33) | 0.00 | 0.95 | 0.00 | 0.05 | 212 |
| resample | hop | 10.16 (9.66 to 10.66) | 0.00 | 0.94 | 0.00 | 0.06 | 168 |
| resample | write | 3.39 (2.75 to 4.05) | 0.32 | 0.53 | 0.04 | 0.12 | 2 |
| resample | name | 7.25 (6.76 to 7.79) | 0.02 | 0.87 | 0.00 | 0.11 | 42 |
| resample | rest | 0.84 (0.49 to 1.25) | 0.75 | 0.19 | 0.00 | 0.06 | 0 |
| resample | all | 11.11 (10.63 to 11.62) | 0.00 | 0.93 | 0.00 | 0.07 | 243 |
| resample | random | 8.13 (7.73 to 8.57) | 0.00 | 0.92 | 0.00 | 0.08 | 64 |

Backups under mean ablation: nodes whose effect is larger once the hop heads are out (nats; 95% over units for the difference).

| Node | Alone | With the hop out | Difference |
|---|---|---|---|
| mlp|14|last | 0.38 | 0.54 | 0.16 (-0.21 to 0.55) |
| head|14|9 | 0.09 | 0.24 | 0.14 (-0.05 to 0.39) |
| head|13|4 | 0.01 | 0.15 | 0.14 (0.01 to 0.27) |
| head|15|8 | 0.07 | 0.21 | 0.14 (-0.02 to 0.36) |
| head|15|11 | -0.00 | 0.13 | 0.13 (0.08 to 0.20) |
| head|12|14 | 0.02 | 0.12 | 0.10 (-0.04 to 0.27) |
| head|15|5 | 0.00 | 0.09 | 0.08 (0.02 to 0.15) |
| mlp|9|last | 0.04 | 0.10 | 0.06 (-0.02 to 0.14) |
| head|14|14 | 0.00 | 0.05 | 0.05 (-0.02 to 0.16) |
| head|13|6 | 0.01 | 0.05 | 0.04 (-0.13 to 0.19) |
| head|11|15 | 0.02 | 0.06 | 0.04 (-0.00 to 0.08) |
| head|11|5 | 0.02 | 0.06 | 0.04 (-0.01 to 0.09) |

Largest single nodes under mean ablation (drop, nats): mlp|13|last 1.27, mlp|10|name 0.88, mlp|11|name 0.76, mlp|15|last 0.70, mlp|9|name 0.67, mlp|8|name 0.57, mlp|3|name 0.46, mlp|5|name 0.42

## Phone Number: 11 units answered of 14; 14 people; circuit 48 nodes (16 heads, 8 MLPs at the read position, 23 nodes at the name)

| Ablation | Set | drop | right | other person's | base | else | median rank |
|---|---|---|---|---|---|---|---|
| mean | none | 0.00 (0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| mean | circuit | 6.66 (5.65 to 7.80) | 0.00 | 0.36 | 0.00 | 0.64 | 320 |
| mean | hop | 7.62 (5.94 to 9.14) | 0.00 | 0.27 | 0.00 | 0.73 | 517 |
| mean | write | 6.37 (5.34 to 7.51) | 0.00 | 0.36 | 0.00 | 0.64 | 279 |
| mean | name | 5.75 (4.43 to 7.41) | 0.00 | 0.27 | 0.00 | 0.73 | 72 |
| mean | rest | 0.13 (-0.24 to 0.67) | 0.91 | 0.00 | 0.00 | 0.09 | 0 |
| mean | all | 6.64 (5.68 to 7.88) | 0.00 | 0.18 | 0.00 | 0.82 | 286 |
| mean | random | 6.74 (5.54 to 8.08) | 0.00 | 0.42 | 0.00 | 0.58 | 246 |
| zero | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| zero | circuit | 12.11 (10.75 to 13.48) | 0.00 | 0.00 | 0.00 | 1.00 | 2311 |
| zero | hop | 7.05 (5.90 to 8.20) | 0.00 | 0.09 | 0.00 | 0.91 | 279 |
| zero | write | 11.80 (10.80 to 12.88) | 0.00 | 0.00 | 0.00 | 1.00 | 8617 |
| zero | name | 5.68 (4.60 to 6.75) | 0.00 | 0.55 | 0.00 | 0.45 | 177 |
| zero | rest | 12.14 (11.51 to 12.80) | 0.00 | 0.00 | 0.00 | 1.00 | 43078 |
| zero | all | 14.21 (13.57 to 14.84) | 0.00 | 0.00 | 0.00 | 1.00 | 86057 |
| zero | random | 13.82 (12.99 to 14.66) | 0.00 | 0.00 | 0.00 | 1.00 | 14970 |
| base | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| base | circuit | 7.48 (7.03 to 7.93) | 0.00 | 0.00 | 0.00 | 1.00 | 660 |
| base | hop | 6.07 (4.69 to 7.42) | 0.00 | 0.64 | 0.00 | 0.36 | 165 |
| base | write | 7.20 (6.71 to 7.70) | 0.00 | 0.00 | 0.00 | 1.00 | 610 |
| base | name | 4.80 (4.05 to 5.43) | 0.00 | 0.27 | 0.00 | 0.73 | 106 |
| base | rest | 6.15 (5.44 to 6.89) | 0.00 | 0.09 | 0.00 | 0.91 | 408 |
| base | all | 8.11 (7.62 to 8.62) | 0.00 | 0.00 | 0.00 | 1.00 | 789 |
| base | random | 7.91 (7.64 to 8.23) | 0.00 | 0.18 | 0.00 | 0.82 | 636 |
| resample | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| resample | circuit | 8.73 (7.72 to 9.77) | 0.00 | 0.73 | 0.00 | 0.27 | 524 |
| resample | hop | 8.74 (7.47 to 10.00) | 0.00 | 0.73 | 0.00 | 0.27 | 857 |
| resample | write | 8.28 (7.04 to 9.45) | 0.00 | 0.61 | 0.00 | 0.39 | 419 |
| resample | name | 6.59 (5.51 to 7.62) | 0.00 | 0.18 | 0.00 | 0.82 | 231 |
| resample | rest | 0.78 (0.34 to 1.44) | 0.79 | 0.03 | 0.00 | 0.18 | 0 |
| resample | all | 8.75 (7.73 to 9.78) | 0.00 | 0.73 | 0.00 | 0.27 | 534 |
| resample | random | 8.20 (7.15 to 9.27) | 0.00 | 0.58 | 0.00 | 0.42 | 471 |

Backups under mean ablation: nodes whose effect is larger once the hop heads are out (nats; 95% over units for the difference).

| Node | Alone | With the hop out | Difference |
|---|---|---|---|
| head|12|4 | -0.02 | 0.09 | 0.10 (-0.02 to 0.25) |
| mlp|5|mid | -0.01 | 0.07 | 0.09 (-0.09 to 0.29) |
| attn|6|mid | -0.01 | 0.07 | 0.08 (0.01 to 0.15) |
| head|10|3 | -0.01 | 0.06 | 0.07 (0.01 to 0.15) |
| mlp|6|last | -0.02 | 0.05 | 0.07 (-0.03 to 0.19) |
| mlp|9|mid | 0.01 | 0.08 | 0.06 (-0.02 to 0.16) |
| head|12|9 | 0.01 | 0.06 | 0.06 (-0.15 to 0.35) |
| head|9|14 | -0.02 | 0.04 | 0.06 (-0.02 to 0.13) |
| attn|10|name | -0.05 | 0.01 | 0.05 (-0.03 to 0.17) |
| head|11|11 | -0.00 | 0.05 | 0.05 (-0.07 to 0.18) |
| attn|4|mid | -0.02 | 0.03 | 0.05 (-0.04 to 0.15) |
| mlp|1|prefix | -0.04 | 0.01 | 0.05 (-0.01 to 0.11) |

Largest single nodes under mean ablation (drop, nats): mlp|11|last 5.07, mlp|12|last 4.35, mlp|13|last 3.21, mlp|5|name 3.10, mlp|1|name 2.40, mlp|14|last 2.22, head|11|3 2.17, attn|1|name 2.13

