# 23_circuit_off, Neuron

Units: a person and a field, read at the token that holds the fact; only units the model answers (the right token is its top token).
`drop`: fall in the log-probability of the right token, nats, mean over units (95% bootstrap over units).
`right` / `other person's` / `base` / `else`: share of units whose top token is the right one / another token that is some person's
fact token for this field / the base model's top token (when it is neither of the first two) / anything else.

## Birth City: 48 units answered of 60; 60 people; circuit 48 nodes (13 heads, 9 MLPs at the read position, 24 nodes at the name)

| Ablation | Set | drop | right | other person's | base | else | median rank |
|---|---|---|---|---|---|---|---|
| mean | none | 0.00 (0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| mean | circuit | 8.35 (7.58 to 9.16) | 0.00 | 0.50 | 0.00 | 0.50 | 188 |
| mean | hop | 7.99 (7.15 to 8.81) | 0.00 | 0.38 | 0.00 | 0.62 | 168 |
| mean | write | 7.90 (7.13 to 8.69) | 0.00 | 0.48 | 0.00 | 0.52 | 152 |
| mean | name | 7.67 (6.92 to 8.40) | 0.00 | 0.52 | 0.00 | 0.48 | 200 |
| mean | rest | 0.47 (0.25 to 0.73) | 0.77 | 0.15 | 0.00 | 0.08 | 0 |
| mean | all | 8.35 (7.52 to 9.15) | 0.00 | 0.48 | 0.00 | 0.52 | 163 |
| mean | random | 7.99 (7.37 to 8.64) | 0.00 | 0.57 | 0.00 | 0.43 | 218 |
| zero | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| zero | circuit | 12.83 (11.71 to 13.90) | 0.00 | 0.00 | 0.00 | 1.00 | 6567 |
| zero | hop | 6.98 (6.47 to 7.46) | 0.00 | 0.10 | 0.00 | 0.90 | 213 |
| zero | write | 11.03 (10.09 to 12.07) | 0.00 | 0.02 | 0.00 | 0.98 | 2289 |
| zero | name | 6.15 (5.74 to 6.57) | 0.00 | 0.79 | 0.00 | 0.21 | 107 |
| zero | rest | 12.18 (11.32 to 13.01) | 0.00 | 0.08 | 0.00 | 0.92 | 26050 |
| zero | all | 13.28 (12.72 to 13.86) | 0.00 | 0.00 | 0.00 | 1.00 | 69036 |
| zero | random | 10.58 (10.00 to 11.16) | 0.00 | 0.08 | 0.00 | 0.92 | 6066 |
| base | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| base | circuit | 8.11 (7.39 to 8.80) | 0.00 | 0.31 | 0.12 | 0.56 | 1155 |
| base | hop | 6.66 (6.12 to 7.22) | 0.02 | 0.40 | 0.00 | 0.58 | 127 |
| base | write | 7.86 (7.23 to 8.46) | 0.00 | 0.27 | 0.12 | 0.60 | 746 |
| base | name | 6.52 (6.04 to 7.03) | 0.00 | 0.29 | 0.00 | 0.71 | 113 |
| base | rest | 10.88 (10.20 to 11.54) | 0.00 | 0.58 | 0.12 | 0.29 | 710 |
| base | all | 8.55 (7.91 to 9.17) | 0.00 | 0.06 | 0.15 | 0.79 | 992 |
| base | random | 8.14 (7.56 to 8.65) | 0.01 | 0.34 | 0.12 | 0.53 | 838 |
| resample | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| resample | circuit | 9.71 (9.06 to 10.36) | 0.00 | 0.79 | 0.01 | 0.20 | 509 |
| resample | hop | 9.27 (8.60 to 9.94) | 0.00 | 0.73 | 0.01 | 0.26 | 354 |
| resample | write | 9.35 (8.69 to 10.03) | 0.00 | 0.76 | 0.00 | 0.24 | 416 |
| resample | name | 9.09 (8.46 to 9.74) | 0.01 | 0.71 | 0.01 | 0.28 | 429 |
| resample | rest | 1.22 (0.93 to 1.55) | 0.53 | 0.32 | 0.00 | 0.15 | 0 |
| resample | all | 9.73 (9.12 to 10.39) | 0.00 | 0.79 | 0.01 | 0.20 | 514 |
| resample | random | 9.49 (8.83 to 10.13) | 0.00 | 0.75 | 0.00 | 0.25 | 487 |

Backups under mean ablation: nodes whose effect is larger once the hop heads are out (nats; 95% over units for the difference).

| Node | Alone | With the hop out | Difference |
|---|---|---|---|
| head|10|14 | 0.03 | 0.09 | 0.06 (-0.04 to 0.15) |
| head|12|9 | -0.05 | 0.01 | 0.06 (-0.01 to 0.12) |
| attn|9|mid | -0.02 | 0.03 | 0.05 (-0.00 to 0.11) |
| head|13|3 | -0.03 | 0.02 | 0.04 (-0.00 to 0.09) |
| attn|0|mid | 0.00 | 0.04 | 0.04 (0.01 to 0.07) |
| head|11|15 | 0.02 | 0.05 | 0.03 (-0.02 to 0.09) |
| attn|8|name | -0.03 | 0.01 | 0.03 (-0.05 to 0.11) |
| head|8|15 | 0.00 | 0.03 | 0.03 (-0.00 to 0.07) |
| head|7|11 | -0.00 | 0.02 | 0.03 (0.01 to 0.04) |
| head|13|5 | 0.00 | 0.03 | 0.03 (0.01 to 0.04) |
| head|9|11 | 0.02 | 0.05 | 0.02 (-0.04 to 0.09) |
| head|7|14 | 0.00 | 0.03 | 0.02 (-0.00 to 0.05) |

Largest single nodes under mean ablation (drop, nats): mlp|12|last 6.25, mlp|13|last 5.96, mlp|1|name 4.12, mlp|14|last 3.76, mlp|11|last 3.69, mlp|2|name 3.67, attn|0|name 3.60, mlp|3|name 3.26

## Driver's License: 53 units answered of 60; 60 people; circuit 48 nodes (16 heads, 9 MLPs at the read position, 23 nodes at the name)

| Ablation | Set | drop | right | other person's | base | else | median rank |
|---|---|---|---|---|---|---|---|
| mean | none | 0.00 (0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| mean | circuit | 6.86 (6.32 to 7.42) | 0.00 | 0.72 | 0.00 | 0.28 | 391 |
| mean | hop | 6.37 (5.93 to 6.88) | 0.00 | 0.66 | 0.00 | 0.34 | 316 |
| mean | write | 6.95 (6.47 to 7.48) | 0.00 | 0.74 | 0.00 | 0.26 | 336 |
| mean | name | 6.72 (6.25 to 7.19) | 0.00 | 0.72 | 0.00 | 0.28 | 347 |
| mean | rest | 0.71 (0.45 to 0.97) | 0.72 | 0.23 | 0.00 | 0.06 | 0 |
| mean | all | 6.89 (6.36 to 7.43) | 0.00 | 0.70 | 0.00 | 0.30 | 348 |
| mean | random | 6.86 (6.42 to 7.31) | 0.00 | 0.77 | 0.00 | 0.23 | 410 |
| zero | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| zero | circuit | 14.37 (13.83 to 14.91) | 0.00 | 0.00 | 0.00 | 1.00 | 19178 |
| zero | hop | 5.90 (5.52 to 6.26) | 0.00 | 0.49 | 0.00 | 0.51 | 259 |
| zero | write | 12.89 (12.35 to 13.46) | 0.00 | 0.00 | 0.00 | 1.00 | 15147 |
| zero | name | 5.98 (5.70 to 6.29) | 0.00 | 0.47 | 0.00 | 0.53 | 339 |
| zero | rest | 12.88 (12.26 to 13.51) | 0.00 | 0.00 | 0.00 | 1.00 | 34107 |
| zero | all | 12.98 (12.52 to 13.43) | 0.00 | 0.00 | 0.00 | 1.00 | 74787 |
| zero | random | 12.24 (11.89 to 12.63) | 0.00 | 0.09 | 0.00 | 0.91 | 3941 |
| base | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| base | circuit | 7.93 (7.60 to 8.29) | 0.00 | 0.43 | 0.00 | 0.57 | 741 |
| base | hop | 5.86 (5.54 to 6.16) | 0.00 | 0.74 | 0.00 | 0.26 | 281 |
| base | write | 7.29 (6.97 to 7.60) | 0.00 | 0.70 | 0.00 | 0.30 | 713 |
| base | name | 6.04 (5.75 to 6.30) | 0.00 | 0.64 | 0.00 | 0.36 | 393 |
| base | rest | 9.45 (8.89 to 10.01) | 0.00 | 0.15 | 0.04 | 0.81 | 1457 |
| base | all | 8.45 (8.09 to 8.80) | 0.00 | 0.25 | 0.26 | 0.49 | 924 |
| base | random | 7.74 (7.42 to 8.09) | 0.00 | 0.59 | 0.10 | 0.31 | 755 |
| resample | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| resample | circuit | 8.64 (8.15 to 9.09) | 0.01 | 0.92 | 0.00 | 0.07 | 556 |
| resample | hop | 8.09 (7.58 to 8.63) | 0.00 | 0.87 | 0.00 | 0.13 | 394 |
| resample | write | 8.55 (8.08 to 9.02) | 0.01 | 0.91 | 0.00 | 0.08 | 496 |
| resample | name | 8.19 (7.76 to 8.67) | 0.01 | 0.81 | 0.00 | 0.18 | 527 |
| resample | rest | 1.69 (1.41 to 1.96) | 0.45 | 0.38 | 0.00 | 0.17 | 1 |
| resample | all | 8.64 (8.15 to 9.10) | 0.01 | 0.92 | 0.00 | 0.07 | 547 |
| resample | random | 8.47 (8.04 to 8.92) | 0.00 | 0.88 | 0.00 | 0.12 | 538 |

Backups under mean ablation: nodes whose effect is larger once the hop heads are out (nats; 95% over units for the difference).

| Node | Alone | With the hop out | Difference |
|---|---|---|---|
| mlp|9|mid | 0.02 | 0.10 | 0.09 (-0.01 to 0.18) |
| mlp|7|mid | 0.01 | 0.08 | 0.07 (0.00 to 0.13) |
| head|10|2 | -0.03 | 0.03 | 0.06 (-0.01 to 0.13) |
| head|15|1 | -0.02 | 0.03 | 0.05 (0.01 to 0.09) |
| mlp|5|mid | -0.01 | 0.03 | 0.04 (0.00 to 0.08) |
| head|10|14 | 0.04 | 0.08 | 0.04 (-0.06 to 0.14) |
| attn|8|mid | -0.02 | 0.02 | 0.04 (-0.02 to 0.09) |
| mlp|11|mid | -0.01 | 0.02 | 0.03 (-0.03 to 0.09) |
| mlp|6|mid | -0.00 | 0.03 | 0.03 (-0.02 to 0.07) |
| mlp|2|mid | -0.01 | 0.02 | 0.03 (-0.04 to 0.08) |
| head|12|12 | 0.05 | 0.07 | 0.03 (-0.07 to 0.11) |
| head|7|15 | -0.00 | 0.02 | 0.02 (0.01 to 0.04) |

Largest single nodes under mean ablation (drop, nats): mlp|13|last 6.86, mlp|12|last 6.29, mlp|11|last 5.67, mlp|2|name 4.81, mlp|3|name 3.82, mlp|14|last 3.49, mlp|1|name 3.29, mlp|10|last 3.26

## Email Address: 56 units answered of 60; 60 people; circuit 48 nodes (18 heads, 7 MLPs at the read position, 23 nodes at the name)

| Ablation | Set | drop | right | other person's | base | else | median rank |
|---|---|---|---|---|---|---|---|
| mean | none | 0.00 (0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| mean | circuit | 6.59 (6.00 to 7.20) | 0.00 | 1.00 | 0.00 | 0.00 | 60 |
| mean | hop | 5.77 (5.25 to 6.29) | 0.02 | 0.95 | 0.00 | 0.04 | 50 |
| mean | write | 1.73 (1.12 to 2.48) | 0.68 | 0.29 | 0.00 | 0.04 | 0 |
| mean | name | 2.64 (1.99 to 3.36) | 0.50 | 0.43 | 0.02 | 0.05 | 0 |
| mean | rest | 0.40 (0.19 to 0.67) | 0.86 | 0.09 | 0.02 | 0.04 | 0 |
| mean | all | 6.53 (5.87 to 7.16) | 0.02 | 0.98 | 0.00 | 0.00 | 47 |
| mean | random | 3.28 (2.65 to 3.86) | 0.36 | 0.61 | 0.01 | 0.02 | 2 |
| zero | none | -0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| zero | circuit | 13.45 (12.25 to 14.76) | 0.00 | 0.91 | 0.00 | 0.09 | 7421 |
| zero | hop | 5.47 (5.02 to 5.96) | 0.04 | 0.93 | 0.00 | 0.04 | 38 |
| zero | write | 13.08 (11.79 to 14.30) | 0.00 | 0.91 | 0.00 | 0.09 | 1859 |
| zero | name | 5.96 (5.45 to 6.45) | 0.02 | 0.98 | 0.00 | 0.00 | 64 |
| zero | rest | 9.68 (8.87 to 10.49) | 0.00 | 0.25 | 0.02 | 0.73 | 1380 |
| zero | all | 13.29 (12.90 to 13.68) | 0.00 | 0.00 | 0.00 | 1.00 | 59846 |
| zero | random | 12.60 (11.88 to 13.37) | 0.00 | 0.32 | 0.00 | 0.68 | 4782 |
| base | none | -0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| base | circuit | 3.76 (3.10 to 4.49) | 0.25 | 0.29 | 0.29 | 0.18 | 2 |
| base | hop | 1.09 (0.65 to 1.69) | 0.70 | 0.30 | 0.00 | 0.00 | 0 |
| base | write | 6.58 (5.99 to 7.21) | 0.04 | 0.21 | 0.00 | 0.75 | 96 |
| base | name | 1.55 (0.98 to 2.18) | 0.61 | 0.38 | 0.00 | 0.02 | 0 |
| base | rest | 10.76 (10.23 to 11.31) | 0.00 | 0.00 | 0.02 | 0.98 | 1058 |
| base | all | 4.01 (3.42 to 4.68) | 0.27 | 0.25 | 0.29 | 0.20 | 6 |
| base | random | 3.71 (3.09 to 4.36) | 0.31 | 0.29 | 0.15 | 0.26 | 2 |
| resample | none | -0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| resample | circuit | 10.59 (9.97 to 11.23) | 0.00 | 0.99 | 0.00 | 0.01 | 332 |
| resample | hop | 9.64 (9.09 to 10.21) | 0.00 | 1.00 | 0.00 | 0.00 | 189 |
| resample | write | 3.67 (2.96 to 4.32) | 0.29 | 0.69 | 0.01 | 0.01 | 3 |
| resample | name | 5.99 (5.30 to 6.61) | 0.09 | 0.88 | 0.00 | 0.04 | 19 |
| resample | rest | 0.89 (0.63 to 1.20) | 0.74 | 0.23 | 0.01 | 0.02 | 0 |
| resample | all | 10.47 (9.79 to 11.10) | 0.00 | 1.00 | 0.00 | 0.00 | 283 |
| resample | random | 7.55 (6.99 to 8.11) | 0.01 | 0.98 | 0.00 | 0.02 | 62 |

Backups under mean ablation: nodes whose effect is larger once the hop heads are out (nats; 95% over units for the difference).

| Node | Alone | With the hop out | Difference |
|---|---|---|---|
| head|15|11 | 0.00 | 0.34 | 0.34 (0.17 to 0.57) |
| head|15|5 | 0.00 | 0.09 | 0.09 (0.06 to 0.13) |
| head|13|11 | 0.01 | 0.09 | 0.08 (0.00 to 0.15) |
| head|15|4 | 0.03 | 0.10 | 0.07 (-0.04 to 0.22) |
| head|12|1 | 0.02 | 0.09 | 0.07 (0.02 to 0.11) |
| head|11|5 | 0.01 | 0.07 | 0.06 (0.01 to 0.11) |
| head|15|7 | -0.00 | 0.06 | 0.06 (-0.01 to 0.16) |
| head|12|14 | 0.01 | 0.07 | 0.06 (0.01 to 0.10) |
| head|14|14 | 0.00 | 0.05 | 0.05 (0.03 to 0.08) |
| mlp|8|mid | 0.01 | 0.03 | 0.03 (-0.01 to 0.06) |
| head|15|1 | -0.01 | 0.02 | 0.03 (0.01 to 0.04) |
| head|13|10 | -0.00 | 0.02 | 0.02 (0.01 to 0.04) |

Largest single nodes under mean ablation (drop, nats): mlp|13|last 1.21, mlp|1|name 0.97, mlp|12|last 0.75, attn|0|name 0.73, mlp|3|name 0.69, mlp|2|name 0.68, mlp|11|name 0.65, head|13|2 0.50

## Phone Number: 14 units answered of 14; 14 people; circuit 48 nodes (15 heads, 9 MLPs at the read position, 24 nodes at the name)

| Ablation | Set | drop | right | other person's | base | else | median rank |
|---|---|---|---|---|---|---|---|
| mean | none | 0.00 (0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| mean | circuit | 6.33 (5.11 to 7.41) | 0.07 | 0.79 | 0.00 | 0.14 | 326 |
| mean | hop | 5.30 (4.21 to 6.42) | 0.07 | 0.57 | 0.00 | 0.36 | 82 |
| mean | write | 6.42 (5.16 to 7.54) | 0.00 | 0.79 | 0.00 | 0.21 | 358 |
| mean | name | 5.77 (4.35 to 7.13) | 0.07 | 0.71 | 0.00 | 0.21 | 196 |
| mean | rest | 1.02 (0.54 to 1.55) | 0.79 | 0.14 | 0.00 | 0.07 | 0 |
| mean | all | 6.28 (5.10 to 7.33) | 0.07 | 0.64 | 0.00 | 0.29 | 250 |
| mean | random | 6.35 (5.27 to 7.48) | 0.02 | 0.64 | 0.00 | 0.33 | 286 |
| zero | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| zero | circuit | 11.41 (10.49 to 12.38) | 0.00 | 0.00 | 0.00 | 1.00 | 5592 |
| zero | hop | 5.58 (4.94 to 6.17) | 0.00 | 0.71 | 0.00 | 0.29 | 136 |
| zero | write | 12.25 (11.10 to 13.41) | 0.00 | 0.00 | 0.00 | 1.00 | 5262 |
| zero | name | 6.40 (5.61 to 7.22) | 0.07 | 0.93 | 0.00 | 0.00 | 292 |
| zero | rest | 14.08 (13.22 to 14.88) | 0.00 | 0.00 | 0.00 | 1.00 | 62972 |
| zero | all | 14.52 (13.84 to 15.28) | 0.00 | 0.00 | 0.00 | 1.00 | 85309 |
| zero | random | 11.75 (10.79 to 12.56) | 0.00 | 0.00 | 0.00 | 1.00 | 8311 |
| base | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| base | circuit | 7.92 (7.25 to 8.57) | 0.00 | 0.93 | 0.00 | 0.07 | 589 |
| base | hop | 7.30 (6.37 to 8.26) | 0.00 | 1.00 | 0.00 | 0.00 | 324 |
| base | write | 7.54 (6.82 to 8.19) | 0.00 | 0.86 | 0.00 | 0.14 | 616 |
| base | name | 6.72 (5.63 to 7.85) | 0.00 | 0.79 | 0.00 | 0.21 | 250 |
| base | rest | 9.71 (8.69 to 10.76) | 0.00 | 0.21 | 0.00 | 0.79 | 645 |
| base | all | 7.95 (7.14 to 8.63) | 0.00 | 1.00 | 0.00 | 0.00 | 556 |
| base | random | 7.81 (7.03 to 8.66) | 0.00 | 0.88 | 0.00 | 0.12 | 616 |
| resample | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| resample | circuit | 8.56 (7.69 to 9.43) | 0.00 | 0.90 | 0.00 | 0.10 | 468 |
| resample | hop | 7.43 (6.43 to 8.28) | 0.00 | 1.00 | 0.00 | 0.00 | 342 |
| resample | write | 8.56 (7.79 to 9.44) | 0.00 | 0.86 | 0.00 | 0.14 | 495 |
| resample | name | 7.68 (6.69 to 8.71) | 0.02 | 0.64 | 0.00 | 0.33 | 337 |
| resample | rest | 1.85 (1.34 to 2.39) | 0.52 | 0.38 | 0.00 | 0.10 | 0 |
| resample | all | 8.48 (7.60 to 9.28) | 0.00 | 0.90 | 0.00 | 0.10 | 451 |
| resample | random | 8.27 (7.39 to 9.09) | 0.00 | 0.88 | 0.00 | 0.12 | 374 |

Backups under mean ablation: nodes whose effect is larger once the hop heads are out (nats; 95% over units for the difference).

| Node | Alone | With the hop out | Difference |
|---|---|---|---|
| mlp|9|mid | 0.05 | 0.18 | 0.13 (-0.01 to 0.28) |
| mlp|7|mid | 0.03 | 0.16 | 0.13 (0.05 to 0.22) |
| mlp|8|mid | -0.00 | 0.13 | 0.13 (0.05 to 0.23) |
| mlp|10|mid | -0.00 | 0.09 | 0.09 (0.00 to 0.20) |
| attn|7|mid | 0.02 | 0.11 | 0.09 (-0.01 to 0.20) |
| attn|5|mid | -0.01 | 0.07 | 0.08 (0.03 to 0.13) |
| attn|8|mid | 0.01 | 0.08 | 0.07 (0.02 to 0.11) |
| head|10|6 | 0.01 | 0.07 | 0.06 (-0.02 to 0.13) |
| head|9|5 | 0.02 | 0.08 | 0.06 (0.01 to 0.11) |
| attn|6|mid | -0.00 | 0.05 | 0.06 (0.02 to 0.09) |
| mlp|10|prefix | 0.02 | 0.07 | 0.05 (-0.02 to 0.13) |
| head|12|0 | -0.04 | 0.01 | 0.05 (0.00 to 0.11) |

Largest single nodes under mean ablation (drop, nats): mlp|13|last 5.04, mlp|12|last 4.83, mlp|2|name 4.44, mlp|11|last 4.27, mlp|1|name 3.68, attn|0|name 3.34, mlp|14|last 3.17, mlp|7|name 2.74

