# 23_circuit_off, Hybrid

Units: a person and a field, read at the token that holds the fact; only units the model answers (the right token is its top token).
`drop`: fall in the log-probability of the right token, nats, mean over units (95% bootstrap over units).
`right` / `other person's` / `base` / `else`: share of units whose top token is the right one / another token that is some person's
fact token for this field / the base model's top token (when it is neither of the first two) / anything else.

## Birth City: 18 units answered of 21; 21 people; circuit 48 nodes (13 heads, 8 MLPs at the read position, 24 nodes at the name)

| Ablation | Set | drop | right | other person's | base | else | median rank |
|---|---|---|---|---|---|---|---|
| mean | none | 0.00 (0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| mean | circuit | 6.60 (5.10 to 8.14) | 0.00 | 0.50 | 0.00 | 0.50 | 72 |
| mean | hop | 7.21 (5.91 to 8.61) | 0.00 | 0.33 | 0.00 | 0.67 | 226 |
| mean | write | 6.87 (5.44 to 8.34) | 0.00 | 0.56 | 0.00 | 0.44 | 96 |
| mean | name | 7.39 (5.82 to 8.87) | 0.06 | 0.50 | 0.00 | 0.44 | 428 |
| mean | rest | -0.08 (-0.32 to 0.12) | 0.89 | 0.00 | 0.00 | 0.11 | 0 |
| mean | all | 6.59 (5.22 to 8.25) | 0.00 | 0.61 | 0.00 | 0.39 | 69 |
| mean | random | 7.44 (6.14 to 8.91) | 0.02 | 0.50 | 0.00 | 0.48 | 251 |
| zero | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| zero | circuit | 11.67 (10.27 to 13.04) | 0.00 | 0.00 | 0.00 | 1.00 | 9002 |
| zero | hop | 8.01 (7.02 to 9.09) | 0.00 | 0.00 | 0.00 | 1.00 | 656 |
| zero | write | 11.52 (9.74 to 13.36) | 0.00 | 0.00 | 0.00 | 1.00 | 1400 |
| zero | name | 7.24 (6.22 to 8.35) | 0.00 | 0.17 | 0.00 | 0.83 | 218 |
| zero | rest | 12.94 (12.09 to 13.83) | 0.00 | 0.00 | 0.00 | 1.00 | 47890 |
| zero | all | 13.39 (12.47 to 14.22) | 0.00 | 0.00 | 0.00 | 1.00 | 72999 |
| zero | random | 11.85 (10.96 to 12.73) | 0.00 | 0.00 | 0.00 | 1.00 | 23018 |
| base | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| base | circuit | 7.86 (7.04 to 8.92) | 0.00 | 0.00 | 0.22 | 0.78 | 728 |
| base | hop | 6.31 (5.24 to 7.33) | 0.06 | 0.17 | 0.06 | 0.72 | 176 |
| base | write | 7.53 (6.24 to 8.94) | 0.00 | 0.11 | 0.22 | 0.67 | 400 |
| base | name | 6.28 (5.06 to 7.64) | 0.06 | 0.22 | 0.00 | 0.72 | 44 |
| base | rest | 10.12 (8.82 to 11.71) | 0.00 | 0.22 | 0.33 | 0.44 | 576 |
| base | all | 8.17 (6.90 to 9.68) | 0.00 | 0.00 | 0.28 | 0.72 | 655 |
| base | random | 8.55 (7.32 to 9.88) | 0.00 | 0.11 | 0.11 | 0.78 | 942 |
| resample | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| resample | circuit | 9.09 (7.96 to 10.27) | 0.00 | 0.59 | 0.02 | 0.39 | 592 |
| resample | hop | 8.97 (7.79 to 10.37) | 0.00 | 0.63 | 0.00 | 0.37 | 568 |
| resample | write | 8.79 (7.69 to 10.04) | 0.02 | 0.52 | 0.00 | 0.46 | 577 |
| resample | name | 8.35 (7.27 to 9.62) | 0.02 | 0.44 | 0.00 | 0.54 | 314 |
| resample | rest | 0.30 (0.01 to 0.63) | 0.89 | 0.02 | 0.00 | 0.09 | 0 |
| resample | all | 9.09 (8.01 to 10.39) | 0.00 | 0.61 | 0.02 | 0.37 | 518 |
| resample | random | 8.89 (7.87 to 10.13) | 0.01 | 0.50 | 0.00 | 0.49 | 618 |

Backups under mean ablation: nodes whose effect is larger once the hop heads are out (nats; 95% over units for the difference).

| Node | Alone | With the hop out | Difference |
|---|---|---|---|
| head|13|3 | -0.00 | 0.19 | 0.19 (0.05 to 0.37) |
| head|13|9 | 0.01 | 0.12 | 0.12 (0.04 to 0.21) |
| head|12|5 | 0.03 | 0.10 | 0.07 (-0.02 to 0.18) |
| head|7|2 | -0.03 | 0.02 | 0.06 (0.01 to 0.11) |
| attn|9|mid | -0.00 | 0.05 | 0.05 (-0.03 to 0.13) |
| head|15|5 | -0.09 | -0.04 | 0.05 (-0.07 to 0.16) |
| head|12|2 | -0.02 | 0.03 | 0.05 (0.00 to 0.09) |
| head|11|7 | 0.01 | 0.06 | 0.05 (-0.02 to 0.12) |
| head|11|2 | -0.01 | 0.04 | 0.04 (-0.04 to 0.12) |
| head|13|6 | -0.02 | 0.03 | 0.04 (0.01 to 0.09) |
| attn|7|mid | 0.00 | 0.05 | 0.04 (-0.02 to 0.11) |
| attn|0|mid | -0.00 | 0.04 | 0.04 (-0.02 to 0.11) |

Largest single nodes under mean ablation (drop, nats): mlp|13|last 6.12, mlp|12|last 4.90, mlp|10|name 3.73, head|12|11 3.33, mlp|7|name 2.85, mlp|1|name 2.65, mlp|9|name 2.63, mlp|6|name 2.25

## Driver's License: 3 units answered of 4; 4 people; circuit 48 nodes (13 heads, 9 MLPs at the read position, 22 nodes at the name)

| Ablation | Set | drop | right | other person's | base | else | median rank |
|---|---|---|---|---|---|---|---|
| mean | none | 0.00 (0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| mean | circuit | 5.75 (4.98 to 6.17) | 0.00 | 0.33 | 0.00 | 0.67 | 206 |
| mean | hop | 6.62 (5.42 to 7.82) | 0.00 | 0.67 | 0.00 | 0.33 | 319 |
| mean | write | 5.79 (5.20 to 6.08) | 0.00 | 0.33 | 0.00 | 0.67 | 200 |
| mean | name | 6.24 (3.95 to 9.51) | 0.00 | 0.33 | 0.00 | 0.67 | 269 |
| mean | rest | 0.44 (-0.15 to 1.05) | 0.67 | 0.33 | 0.00 | 0.00 | 0 |
| mean | all | 5.86 (5.45 to 6.29) | 0.00 | 0.67 | 0.00 | 0.33 | 211 |
| mean | random | 5.62 (4.54 to 6.85) | 0.00 | 0.33 | 0.00 | 0.67 | 130 |
| zero | none | -0.00 (-0.00 to -0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| zero | circuit | 11.92 (10.11 to 14.78) | 0.00 | 0.00 | 0.00 | 1.00 | 9319 |
| zero | hop | 6.36 (3.28 to 9.07) | 0.00 | 0.33 | 0.00 | 0.67 | 201 |
| zero | write | 10.36 (8.27 to 11.80) | 0.00 | 0.00 | 0.00 | 1.00 | 10801 |
| zero | name | 5.32 (3.78 to 8.38) | 0.00 | 0.33 | 0.00 | 0.67 | 91 |
| zero | rest | 12.17 (11.42 to 13.43) | 0.00 | 0.00 | 0.00 | 1.00 | 49015 |
| zero | all | 12.20 (11.53 to 13.29) | 0.00 | 0.00 | 0.00 | 1.00 | 63957 |
| zero | random | 11.38 (9.49 to 13.62) | 0.00 | 0.00 | 0.00 | 1.00 | 35566 |
| base | none | -0.00 (-0.00 to -0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| base | circuit | 6.62 (3.52 to 9.55) | 0.00 | 0.00 | 0.00 | 1.00 | 506 |
| base | hop | 5.37 (4.67 to 6.55) | 0.00 | 0.33 | 0.00 | 0.67 | 251 |
| base | write | 6.19 (3.24 to 9.44) | 0.00 | 1.00 | 0.00 | 0.00 | 258 |
| base | name | 4.97 (2.56 to 8.76) | 0.00 | 1.00 | 0.00 | 0.00 | 62 |
| base | rest | 7.89 (5.26 to 9.87) | 0.00 | 0.00 | 0.00 | 1.00 | 1185 |
| base | all | 7.53 (5.60 to 9.43) | 0.00 | 0.00 | 0.33 | 0.67 | 665 |
| base | random | 7.60 (5.82 to 9.54) | 0.00 | 0.00 | 0.11 | 0.89 | 699 |
| resample | none | -0.00 (-0.00 to -0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| resample | circuit | 7.58 (5.44 to 8.97) | 0.00 | 0.67 | 0.00 | 0.33 | 367 |
| resample | hop | 7.27 (5.16 to 8.47) | 0.00 | 0.56 | 0.00 | 0.44 | 301 |
| resample | write | 7.50 (5.37 to 9.03) | 0.00 | 0.44 | 0.00 | 0.56 | 334 |
| resample | name | 6.73 (3.35 to 9.49) | 0.00 | 0.67 | 0.00 | 0.33 | 566 |
| resample | rest | 1.01 (0.44 to 2.06) | 0.22 | 0.33 | 0.00 | 0.44 | 1 |
| resample | all | 7.63 (5.69 to 9.05) | 0.00 | 0.56 | 0.00 | 0.44 | 448 |
| resample | random | 7.47 (5.46 to 9.00) | 0.00 | 0.44 | 0.00 | 0.56 | 451 |

Backups under mean ablation: nodes whose effect is larger once the hop heads are out (nats; 95% over units for the difference).

| Node | Alone | With the hop out | Difference |
|---|---|---|---|
| attn|1|name | -0.59 | 0.18 | 0.77 (0.62 to 0.84) |
| attn|8|mid | -0.05 | 0.22 | 0.27 (0.04 to 0.61) |
| attn|9|name | -0.18 | 0.04 | 0.22 (-0.18 to 0.75) |
| mlp|0|name | -0.32 | -0.10 | 0.21 (0.17 to 0.29) |
| attn|2|name | -0.17 | 0.01 | 0.18 (-0.47 to 1.20) |
| head|9|9 | -0.03 | 0.13 | 0.16 (-0.07 to 0.36) |
| head|11|1 | 0.02 | 0.16 | 0.15 (0.12 to 0.19) |
| head|7|4 | -0.04 | 0.06 | 0.10 (-0.01 to 0.26) |
| mlp|9|last | -0.32 | -0.22 | 0.10 (-0.45 to 0.98) |
| attn|0|name | -0.16 | -0.05 | 0.10 (-0.14 to 0.33) |
| mlp|7|last | -0.06 | 0.04 | 0.10 (0.05 to 0.17) |
| attn|9|mid | -0.02 | 0.07 | 0.09 (-0.04 to 0.22) |

Largest single nodes under mean ablation (drop, nats): mlp|11|last 5.32, mlp|12|last 5.16, head|11|3 4.23, mlp|10|name 2.71, mlp|13|last 2.60, mlp|15|last 2.59, mlp|9|name 2.52, mlp|5|name 1.98

## Email Address: 39 units answered of 45; 45 people; circuit 48 nodes (20 heads, 5 MLPs at the read position, 22 nodes at the name)

| Ablation | Set | drop | right | other person's | base | else | median rank |
|---|---|---|---|---|---|---|---|
| mean | none | 0.00 (0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| mean | circuit | 6.12 (5.39 to 6.87) | 0.00 | 0.92 | 0.00 | 0.08 | 71 |
| mean | hop | 6.23 (5.47 to 7.06) | 0.03 | 0.90 | 0.00 | 0.08 | 86 |
| mean | write | 1.74 (1.18 to 2.36) | 0.51 | 0.44 | 0.00 | 0.05 | 0 |
| mean | name | 5.16 (4.22 to 6.12) | 0.13 | 0.82 | 0.00 | 0.05 | 39 |
| mean | rest | 0.35 (-0.02 to 0.76) | 0.82 | 0.10 | 0.00 | 0.08 | 0 |
| mean | all | 6.24 (5.48 to 7.01) | 0.00 | 0.95 | 0.00 | 0.05 | 74 |
| mean | random | 4.94 (4.22 to 5.72) | 0.12 | 0.77 | 0.00 | 0.11 | 23 |
| zero | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| zero | circuit | 11.64 (10.38 to 12.95) | 0.03 | 0.87 | 0.00 | 0.10 | 984 |
| zero | hop | 6.04 (5.34 to 6.75) | 0.03 | 0.62 | 0.00 | 0.36 | 49 |
| zero | write | 8.04 (7.02 to 9.13) | 0.00 | 0.05 | 0.03 | 0.92 | 99 |
| zero | name | 6.97 (6.22 to 7.75) | 0.00 | 0.41 | 0.00 | 0.59 | 100 |
| zero | rest | 10.95 (10.23 to 11.74) | 0.00 | 0.00 | 0.00 | 1.00 | 10805 |
| zero | all | 12.43 (11.89 to 12.92) | 0.00 | 0.00 | 0.00 | 1.00 | 49912 |
| zero | random | 10.91 (10.30 to 11.48) | 0.00 | 0.07 | 0.00 | 0.93 | 3287 |
| base | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| base | circuit | 2.39 (1.91 to 2.90) | 0.46 | 0.08 | 0.26 | 0.21 | 1 |
| base | hop | 0.75 (0.23 to 1.37) | 0.72 | 0.21 | 0.03 | 0.05 | 0 |
| base | write | 4.34 (3.84 to 4.86) | 0.13 | 0.10 | 0.03 | 0.74 | 12 |
| base | name | 1.91 (1.26 to 2.56) | 0.51 | 0.08 | 0.26 | 0.15 | 0 |
| base | rest | 5.95 (5.43 to 6.40) | 0.00 | 0.26 | 0.00 | 0.74 | 100 |
| base | all | 2.57 (2.17 to 2.99) | 0.38 | 0.08 | 0.49 | 0.05 | 2 |
| base | random | 5.07 (4.60 to 5.57) | 0.08 | 0.01 | 0.35 | 0.56 | 24 |
| resample | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| resample | circuit | 9.15 (8.54 to 9.74) | 0.00 | 0.92 | 0.00 | 0.08 | 312 |
| resample | hop | 9.03 (8.37 to 9.72) | 0.01 | 0.91 | 0.00 | 0.08 | 218 |
| resample | write | 3.56 (2.94 to 4.19) | 0.24 | 0.64 | 0.00 | 0.12 | 6 |
| resample | name | 7.26 (6.53 to 7.94) | 0.01 | 0.85 | 0.00 | 0.14 | 120 |
| resample | rest | 1.21 (0.78 to 1.71) | 0.66 | 0.22 | 0.00 | 0.12 | 0 |
| resample | all | 9.17 (8.53 to 9.80) | 0.00 | 0.93 | 0.00 | 0.07 | 301 |
| resample | random | 7.25 (6.69 to 7.86) | 0.02 | 0.85 | 0.00 | 0.13 | 125 |

Backups under mean ablation: nodes whose effect is larger once the hop heads are out (nats; 95% over units for the difference).

| Node | Alone | With the hop out | Difference |
|---|---|---|---|
| head|15|11 | 0.01 | 0.13 | 0.12 (0.05 to 0.23) |
| head|15|8 | 0.08 | 0.14 | 0.06 (-0.00 to 0.16) |
| head|10|11 | -0.05 | 0.01 | 0.06 (0.02 to 0.11) |
| mlp|9|last | -0.02 | 0.03 | 0.05 (-0.03 to 0.13) |
| head|13|14 | -0.00 | 0.05 | 0.05 (0.01 to 0.09) |
| mlp|8|last | 0.03 | 0.07 | 0.04 (-0.02 to 0.10) |
| head|13|4 | 0.04 | 0.08 | 0.04 (-0.01 to 0.09) |
| head|14|14 | -0.00 | 0.03 | 0.03 (0.01 to 0.07) |
| head|15|1 | -0.01 | 0.02 | 0.03 (0.00 to 0.07) |
| attn|5|mid | -0.03 | -0.00 | 0.03 (-0.02 to 0.09) |
| mlp|9|mid | -0.03 | 0.00 | 0.03 (-0.02 to 0.08) |
| attn|2|mid | -0.01 | 0.02 | 0.03 (-0.02 to 0.07) |

Largest single nodes under mean ablation (drop, nats): mlp|10|name 1.77, mlp|9|name 1.68, mlp|6|name 1.59, mlp|7|name 1.51, mlp|11|name 1.27, mlp|15|last 1.11, mlp|3|name 1.09, mlp|13|last 0.98

## Phone Number: 2 units answered of 2; 2 people; circuit 48 nodes (18 heads, 8 MLPs at the read position, 21 nodes at the name)

| Ablation | Set | drop | right | other person's | base | else | median rank |
|---|---|---|---|---|---|---|---|
| mean | none | 0.00 (0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| mean | circuit | 7.69 (7.25 to 8.13) | 0.00 | 0.00 | 0.00 | 1.00 | 339 |
| mean | hop | 8.97 (8.83 to 9.11) | 0.00 | 1.00 | 0.00 | 0.00 | 507 |
| mean | write | 7.05 (5.88 to 8.22) | 0.00 | 0.50 | 0.00 | 0.50 | 278 |
| mean | name | 9.13 (8.78 to 9.48) | 0.00 | 1.00 | 0.00 | 0.00 | 690 |
| mean | rest | 0.89 (0.19 to 1.58) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| mean | all | 7.71 (7.40 to 8.03) | 0.00 | 0.00 | 0.00 | 1.00 | 345 |
| mean | random | 8.36 (7.67 to 9.05) | 0.00 | 0.00 | 0.00 | 1.00 | 506 |
| zero | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| zero | circuit | 13.18 (13.14 to 13.22) | 0.00 | 0.00 | 0.00 | 1.00 | 13744 |
| zero | hop | 6.34 (5.01 to 7.67) | 0.00 | 0.00 | 0.00 | 1.00 | 200 |
| zero | write | 9.79 (9.20 to 10.38) | 0.00 | 0.00 | 0.00 | 1.00 | 3188 |
| zero | name | 7.37 (5.52 to 9.21) | 0.00 | 0.00 | 0.00 | 1.00 | 370 |
| zero | rest | 10.93 (9.97 to 11.90) | 0.00 | 0.00 | 0.00 | 1.00 | 15464 |
| zero | all | 15.84 (14.96 to 16.72) | 0.00 | 0.00 | 0.00 | 1.00 | 90749 |
| zero | random | 11.84 (11.46 to 12.23) | 0.00 | 0.17 | 0.00 | 0.83 | 10204 |
| base | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| base | circuit | 9.10 (8.59 to 9.61) | 0.00 | 0.00 | 0.00 | 1.00 | 820 |
| base | hop | 9.00 (8.07 to 9.94) | 0.00 | 0.00 | 0.00 | 1.00 | 866 |
| base | write | 9.06 (8.75 to 9.36) | 0.00 | 0.00 | 0.00 | 1.00 | 886 |
| base | name | 11.89 (9.18 to 14.61) | 0.00 | 1.00 | 0.00 | 0.00 | 14729 |
| base | rest | 10.34 (10.21 to 10.47) | 0.00 | 0.00 | 0.00 | 1.00 | 6922 |
| base | all | 9.33 (8.98 to 9.67) | 0.00 | 0.00 | 0.00 | 1.00 | 836 |
| base | random | 8.79 (8.02 to 9.57) | 0.00 | 0.33 | 0.00 | 0.67 | 762 |
| resample | none | 0.00 (-0.00 to 0.00) | 1.00 | 0.00 | 0.00 | 0.00 | 0 |
| resample | circuit | 7.71 (7.31 to 8.11) | 0.00 | 0.33 | 0.00 | 0.67 | 272 |
| resample | hop | 7.94 (7.81 to 8.06) | 0.00 | 0.50 | 0.00 | 0.50 | 212 |
| resample | write | 7.08 (6.31 to 7.86) | 0.00 | 0.50 | 0.00 | 0.50 | 228 |
| resample | name | 7.98 (7.08 to 8.87) | 0.00 | 0.33 | 0.00 | 0.67 | 376 |
| resample | rest | 1.96 (1.02 to 2.89) | 0.67 | 0.00 | 0.00 | 0.33 | 0 |
| resample | all | 7.70 (7.36 to 8.03) | 0.00 | 0.50 | 0.00 | 0.50 | 254 |
| resample | random | 8.06 (7.92 to 8.19) | 0.00 | 0.39 | 0.00 | 0.61 | 294 |

Backups under mean ablation: nodes whose effect is larger once the hop heads are out (nats; 95% over units for the difference).

| Node | Alone | With the hop out | Difference |
|---|---|---|---|
| mlp|3|mid | 0.03 | 0.25 | 0.22 (0.01 to 0.42) |
| attn|0|mid | -0.02 | 0.13 | 0.15 (0.11 to 0.18) |
| mlp|5|last | -0.01 | 0.13 | 0.14 (0.01 to 0.26) |
| mlp|4|mid | 0.02 | 0.16 | 0.14 (0.12 to 0.15) |
| mlp|0|mid | -0.01 | 0.12 | 0.13 (0.13 to 0.13) |
| mlp|6|mid | -0.04 | 0.08 | 0.12 (-0.06 to 0.30) |
| mlp|2|mid | -0.03 | 0.09 | 0.12 (0.09 to 0.15) |
| head|12|6 | -0.01 | 0.09 | 0.11 (0.06 to 0.15) |
| head|13|9 | -0.00 | 0.10 | 0.10 (0.07 to 0.13) |
| head|8|3 | -0.01 | 0.09 | 0.10 (0.06 to 0.14) |
| mlp|8|last | 0.02 | 0.12 | 0.10 (-0.10 to 0.29) |
| head|7|1 | 0.00 | 0.10 | 0.09 (0.05 to 0.14) |

Largest single nodes under mean ablation (drop, nats): head|11|3 6.19, mlp|11|last 5.63, mlp|12|last 5.46, mlp|13|last 4.45, mlp|6|name 4.32, mlp|5|name 3.85, mlp|8|name 2.94, mlp|14|last 2.13

