# 21_fact_token, Hybrid: the controls of 08 on the fact token

People A 407; pairs built {'same': 683, 'cross': 892, 'first': 28}. Checks: {'own_values_max_logprob_change': 0.0, 'blocks_sum_rel_error': 8.387133476617237e-08, 'own_res_patch': 0.0}.
Cells: share of the gap closed, mean over people A (95% interval over people). Pairs with a gap of 2 nats or less are left out. A table under 200 pairs or 50 people is marked underpowered and is not interpreted.

Pair counts and k: `counts.md`.

## Birth City; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (52 pairs, 38 people) | cross (62 pairs, 43 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.01) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.01) |
| mlp_all | 0.71 (0.65 to 0.76) | 0.73 (0.70 to 0.77) |
| mlp_0-13 | 0.71 (0.65 to 0.76) | 0.73 (0.70 to 0.77) |
| cls_AB | 0.54 (0.48 to 0.60) | 0.50 (0.45 to 0.55) |
| cls_A | 0.54 (0.48 to 0.60) | 0.40 (0.35 to 0.46) |
| cls_B | 0.54 (0.48 to 0.60) | 0.43 (0.38 to 0.49) |
| cls_othermask | 0.44 (0.37 to 0.50) | 0.36 (0.31 to 0.41) |
| cls_web | 0.48 (0.42 to 0.54) | 0.51 (0.47 to 0.55) |
| cls_none | 0.44 (0.38 to 0.49) | 0.48 (0.43 to 0.53) |
| hold100 | 0.25 (0.19 to 0.31) | 0.27 (0.22 to 0.31) |
| rm100 | 0.10 (0.06 to 0.14) | 0.08 (0.05 to 0.11) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Birth City; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (52 pairs, 38 people) | cross (62 pairs, 43 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.98 to 0.99) | 0.99 (0.99 to 1.00) |
| mlp_all | 0.95 (0.93 to 0.97) | 0.94 (0.92 to 0.96) |
| mlp_0-13 | 0.86 (0.82 to 0.89) | 0.82 (0.79 to 0.86) |
| cls_AB | 0.70 (0.64 to 0.75) | 0.70 (0.65 to 0.75) |
| cls_A | 0.70 (0.64 to 0.75) | 0.45 (0.39 to 0.51) |
| cls_B | 0.70 (0.64 to 0.75) | 0.48 (0.44 to 0.53) |
| cls_othermask | 0.38 (0.28 to 0.46) | 0.21 (0.15 to 0.28) |
| cls_web | 0.35 (0.28 to 0.42) | 0.34 (0.29 to 0.39) |
| cls_none | 0.59 (0.53 to 0.63) | 0.60 (0.57 to 0.63) |
| hold100 | 0.39 (0.32 to 0.46) | 0.40 (0.34 to 0.46) |
| rm100 | 0.16 (0.12 to 0.20) | 0.10 (0.07 to 0.12) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Birth City; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (52 pairs, 38 people) | cross (62 pairs, 43 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.01) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.01) |
| mlp_all | 0.73 (0.67 to 0.78) | 0.74 (0.70 to 0.77) |
| mlp_0-13 | 0.73 (0.67 to 0.78) | 0.74 (0.71 to 0.77) |
| cls_AB | 0.53 (0.47 to 0.59) | 0.48 (0.43 to 0.54) |
| cls_A | 0.53 (0.47 to 0.59) | 0.40 (0.35 to 0.44) |
| cls_B | 0.53 (0.47 to 0.59) | 0.42 (0.37 to 0.46) |
| cls_othermask | 0.42 (0.37 to 0.47) | 0.36 (0.32 to 0.40) |
| cls_web | 0.50 (0.45 to 0.55) | 0.51 (0.47 to 0.55) |
| cls_none | 0.45 (0.41 to 0.49) | 0.47 (0.43 to 0.51) |
| hold100 | 0.24 (0.19 to 0.30) | 0.25 (0.21 to 0.29) |
| rm100 | 0.10 (0.07 to 0.14) | 0.07 (0.04 to 0.10) |
| rl100 | 0.01 (0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Birth City; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (149 pairs, 98 people) | cross (185 pairs, 118 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| mlp_all | 0.71 (0.67 to 0.74) | 0.73 (0.70 to 0.75) |
| mlp_0-13 | 0.71 (0.67 to 0.74) | 0.73 (0.70 to 0.75) |
| cls_AB | 0.54 (0.50 to 0.58) | 0.54 (0.50 to 0.58) |
| cls_A | 0.54 (0.50 to 0.58) | 0.43 (0.39 to 0.47) |
| cls_B | 0.54 (0.50 to 0.58) | 0.47 (0.44 to 0.51) |
| cls_othermask | 0.43 (0.39 to 0.47) | 0.37 (0.34 to 0.41) |
| cls_web | 0.48 (0.45 to 0.52) | 0.51 (0.47 to 0.54) |
| cls_none | 0.46 (0.41 to 0.49) | 0.50 (0.46 to 0.53) |
| hold100 | 0.27 (0.23 to 0.30) | 0.25 (0.22 to 0.28) |
| rm100 | 0.11 (0.08 to 0.13) | 0.11 (0.09 to 0.13) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Birth City; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (149 pairs, 98 people) | cross (185 pairs, 118 people) |
|---|---|---|
| res_emb | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.99 to 1.00) | 0.99 (0.99 to 1.00) |
| mlp_all | 0.95 (0.94 to 0.96) | 0.95 (0.93 to 0.96) |
| mlp_0-13 | 0.85 (0.83 to 0.88) | 0.84 (0.81 to 0.87) |
| cls_AB | 0.68 (0.64 to 0.73) | 0.69 (0.65 to 0.73) |
| cls_A | 0.68 (0.64 to 0.73) | 0.45 (0.41 to 0.49) |
| cls_B | 0.68 (0.64 to 0.73) | 0.47 (0.43 to 0.52) |
| cls_othermask | 0.38 (0.33 to 0.43) | 0.24 (0.20 to 0.28) |
| cls_web | 0.39 (0.35 to 0.43) | 0.40 (0.36 to 0.43) |
| cls_none | 0.59 (0.56 to 0.62) | 0.60 (0.58 to 0.62) |
| hold100 | 0.39 (0.35 to 0.44) | 0.38 (0.34 to 0.42) |
| rm100 | 0.13 (0.11 to 0.16) | 0.12 (0.10 to 0.14) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Birth City; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (149 pairs, 98 people) | cross (185 pairs, 118 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.01) |
| mlp_all | 0.72 (0.69 to 0.75) | 0.74 (0.71 to 0.76) |
| mlp_0-13 | 0.72 (0.69 to 0.75) | 0.74 (0.71 to 0.76) |
| cls_AB | 0.54 (0.50 to 0.58) | 0.52 (0.48 to 0.56) |
| cls_A | 0.54 (0.50 to 0.58) | 0.42 (0.38 to 0.46) |
| cls_B | 0.54 (0.50 to 0.58) | 0.46 (0.43 to 0.50) |
| cls_othermask | 0.41 (0.37 to 0.45) | 0.37 (0.34 to 0.40) |
| cls_web | 0.48 (0.44 to 0.51) | 0.51 (0.48 to 0.55) |
| cls_none | 0.45 (0.41 to 0.49) | 0.49 (0.45 to 0.52) |
| hold100 | 0.26 (0.23 to 0.30) | 0.24 (0.21 to 0.27) |
| rm100 | 0.10 (0.08 to 0.12) | 0.11 (0.09 to 0.13) |
| rl100 | 0.01 (0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Driver's License; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (8 pairs, 8 people) | cross (8 pairs, 8 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (0.98 to 1.02) |
| res_L13 | -0.00 (-0.01 to 0.00) | 0.01 (0.00 to 0.01) |
| mlp_all | 0.65 (0.54 to 0.76) | 0.86 (0.71 to 1.02) |
| mlp_0-13 | 0.65 (0.54 to 0.76) | 0.86 (0.72 to 1.02) |
| cls_AB | 0.55 (0.45 to 0.67) | 0.57 (0.34 to 0.85) |
| cls_A | 0.55 (0.45 to 0.67) | 0.65 (0.47 to 0.82) |
| cls_B | 0.55 (0.45 to 0.67) | 0.40 (0.20 to 0.58) |
| cls_othermask | 0.47 (0.36 to 0.59) | 0.35 (0.19 to 0.53) |
| cls_web | 0.52 (0.38 to 0.66) | 0.55 (0.40 to 0.69) |
| cls_none | 0.51 (0.38 to 0.65) | 0.59 (0.40 to 0.77) |
| hold100 | 0.26 (0.19 to 0.33) | 0.36 (0.16 to 0.53) |
| rm100 | 0.07 (0.04 to 0.11) | 0.22 (0.06 to 0.34) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.01 (-0.00 to 0.02) |

## Driver's License; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 4.

| Edit | same (8 pairs, 8 people) | cross (8 pairs, 8 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (0.99 to 1.01) | 1.00 (0.99 to 1.02) |
| mlp_all | 0.99 (0.97 to 1.01) | 0.99 (0.98 to 1.01) |
| mlp_0-13 | 0.94 (0.89 to 0.99) | 0.96 (0.92 to 1.00) |
| cls_AB | 0.75 (0.65 to 0.84) | 0.81 (0.66 to 0.96) |
| cls_A | 0.75 (0.65 to 0.84) | 0.54 (0.40 to 0.69) |
| cls_B | 0.75 (0.65 to 0.84) | 0.62 (0.53 to 0.73) |
| cls_othermask | 0.51 (0.43 to 0.61) | 0.31 (0.21 to 0.39) |
| cls_web | 0.34 (0.27 to 0.40) | 0.58 (0.40 to 0.72) |
| cls_none | 0.72 (0.68 to 0.76) | 0.70 (0.63 to 0.76) |
| hold100 | 0.45 (0.35 to 0.53) | 0.53 (0.30 to 0.69) |
| rm100 | 0.12 (0.04 to 0.19) | 0.14 (0.06 to 0.25) |
| rl100 | 0.01 (0.00 to 0.02) | 0.01 (-0.00 to 0.02) |

## Driver's License; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (8 pairs, 8 people) | cross (8 pairs, 8 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.01) | 1.01 (1.00 to 1.03) |
| res_L13 | -0.00 (-0.01 to 0.00) | 0.02 (0.00 to 0.03) |
| mlp_all | 0.68 (0.57 to 0.79) | 0.84 (0.73 to 0.97) |
| mlp_0-13 | 0.68 (0.57 to 0.79) | 0.84 (0.73 to 0.98) |
| cls_AB | 0.55 (0.43 to 0.68) | 0.53 (0.40 to 0.69) |
| cls_A | 0.55 (0.43 to 0.68) | 0.62 (0.49 to 0.74) |
| cls_B | 0.55 (0.43 to 0.68) | 0.44 (0.27 to 0.58) |
| cls_othermask | 0.47 (0.32 to 0.61) | 0.32 (0.18 to 0.46) |
| cls_web | 0.47 (0.24 to 0.72) | 0.50 (0.29 to 0.66) |
| cls_none | 0.51 (0.40 to 0.65) | 0.58 (0.44 to 0.75) |
| hold100 | 0.25 (0.18 to 0.31) | 0.36 (0.21 to 0.49) |
| rm100 | 0.07 (0.03 to 0.11) | 0.21 (0.08 to 0.32) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.01 (-0.00 to 0.02) |

## Driver's License; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (62 pairs, 49 people) | cross (110 pairs, 81 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 0.99 (0.99 to 1.00) | 1.00 (0.99 to 1.00) |
| res_L13 | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| mlp_all | 0.72 (0.66 to 0.77) | 0.74 (0.70 to 0.79) |
| mlp_0-13 | 0.72 (0.66 to 0.77) | 0.74 (0.70 to 0.79) |
| cls_AB | 0.54 (0.49 to 0.59) | 0.50 (0.46 to 0.54) |
| cls_A | 0.54 (0.49 to 0.59) | 0.44 (0.39 to 0.48) |
| cls_B | 0.54 (0.49 to 0.59) | 0.42 (0.38 to 0.46) |
| cls_othermask | 0.45 (0.40 to 0.51) | 0.33 (0.29 to 0.37) |
| cls_web | 0.52 (0.47 to 0.58) | 0.50 (0.46 to 0.54) |
| cls_none | 0.54 (0.48 to 0.59) | 0.52 (0.48 to 0.57) |
| hold100 | 0.28 (0.24 to 0.33) | 0.24 (0.20 to 0.29) |
| rm100 | 0.10 (0.07 to 0.13) | 0.08 (0.06 to 0.11) |
| rl100 | 0.01 (0.00 to 0.01) | 0.00 (-0.00 to 0.01) |

## Driver's License; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 4.

| Edit | same (62 pairs, 49 people) | cross (110 pairs, 81 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (1.00 to 1.01) | 1.00 (1.00 to 1.00) |
| mlp_all | 1.00 (0.99 to 1.00) | 1.00 (0.99 to 1.00) |
| mlp_0-13 | 0.92 (0.89 to 0.95) | 0.91 (0.89 to 0.93) |
| cls_AB | 0.61 (0.55 to 0.66) | 0.67 (0.62 to 0.71) |
| cls_A | 0.61 (0.55 to 0.66) | 0.48 (0.44 to 0.53) |
| cls_B | 0.61 (0.55 to 0.66) | 0.48 (0.45 to 0.52) |
| cls_othermask | 0.55 (0.49 to 0.60) | 0.39 (0.35 to 0.44) |
| cls_web | 0.45 (0.40 to 0.50) | 0.46 (0.41 to 0.52) |
| cls_none | 0.76 (0.73 to 0.78) | 0.74 (0.72 to 0.75) |
| hold100 | 0.48 (0.40 to 0.56) | 0.37 (0.30 to 0.43) |
| rm100 | 0.13 (0.09 to 0.17) | 0.16 (0.13 to 0.18) |
| rl100 | 0.01 (0.00 to 0.02) | 0.00 (-0.00 to 0.01) |

## Driver's License; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (62 pairs, 49 people) | cross (110 pairs, 81 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.01) | 1.00 (0.99 to 1.00) |
| res_L13 | -0.00 (-0.01 to 0.00) | -0.00 (-0.00 to 0.00) |
| mlp_all | 0.70 (0.64 to 0.75) | 0.73 (0.69 to 0.77) |
| mlp_0-13 | 0.70 (0.64 to 0.75) | 0.73 (0.69 to 0.77) |
| cls_AB | 0.54 (0.49 to 0.59) | 0.51 (0.47 to 0.55) |
| cls_A | 0.54 (0.49 to 0.59) | 0.43 (0.38 to 0.48) |
| cls_B | 0.54 (0.49 to 0.59) | 0.42 (0.38 to 0.47) |
| cls_othermask | 0.47 (0.41 to 0.52) | 0.31 (0.27 to 0.35) |
| cls_web | 0.51 (0.44 to 0.58) | 0.48 (0.42 to 0.53) |
| cls_none | 0.51 (0.46 to 0.57) | 0.51 (0.47 to 0.55) |
| hold100 | 0.28 (0.24 to 0.33) | 0.23 (0.19 to 0.27) |
| rm100 | 0.10 (0.07 to 0.12) | 0.08 (0.06 to 0.11) |
| rl100 | 0.01 (0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Email Address; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (111 pairs, 73 people) | cross (154 pairs, 87 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.24 (0.20 to 0.28) | 0.25 (0.22 to 0.28) |
| mlp_all | 0.70 (0.66 to 0.75) | 0.69 (0.65 to 0.72) |
| mlp_0-13 | 0.70 (0.66 to 0.75) | 0.69 (0.65 to 0.72) |
| cls_AB | 0.37 (0.33 to 0.42) | 0.37 (0.33 to 0.40) |
| cls_A | 0.37 (0.33 to 0.42) | 0.32 (0.28 to 0.36) |
| cls_B | 0.37 (0.33 to 0.42) | 0.31 (0.27 to 0.34) |
| cls_othermask | 0.33 (0.28 to 0.37) | 0.29 (0.25 to 0.33) |
| cls_web | 0.50 (0.47 to 0.53) | 0.49 (0.46 to 0.51) |
| cls_none | 0.28 (0.24 to 0.32) | 0.27 (0.24 to 0.31) |
| hold100 | 0.29 (0.25 to 0.33) | 0.28 (0.24 to 0.32) |
| rm100 | 0.06 (0.04 to 0.08) | 0.07 (0.05 to 0.10) |
| rl100 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |

## Email Address; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (111 pairs, 73 people) | cross (154 pairs, 87 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.76 (0.73 to 0.80) | 0.73 (0.70 to 0.77) |
| mlp_all | 0.47 (0.44 to 0.51) | 0.48 (0.45 to 0.51) |
| mlp_0-13 | 0.14 (0.10 to 0.18) | 0.14 (0.10 to 0.17) |
| cls_AB | 0.14 (0.11 to 0.18) | 0.16 (0.12 to 0.19) |
| cls_A | 0.14 (0.11 to 0.18) | 0.08 (0.05 to 0.11) |
| cls_B | 0.14 (0.11 to 0.18) | 0.09 (0.07 to 0.13) |
| cls_othermask | 0.02 (-0.01 to 0.05) | 0.03 (0.01 to 0.05) |
| cls_web | 0.08 (0.05 to 0.11) | 0.09 (0.06 to 0.12) |
| cls_none | 0.42 (0.38 to 0.45) | 0.42 (0.40 to 0.45) |
| hold100 | 0.39 (0.35 to 0.42) | 0.38 (0.35 to 0.41) |
| rm100 | 0.04 (0.03 to 0.06) | 0.04 (0.03 to 0.05) |
| rl100 | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.01) |

## Email Address; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (111 pairs, 73 people) | cross (154 pairs, 87 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.01) | 1.00 (0.99 to 1.00) |
| res_L13 | 0.18 (0.15 to 0.20) | 0.18 (0.16 to 0.20) |
| mlp_all | 0.62 (0.59 to 0.65) | 0.61 (0.58 to 0.64) |
| mlp_0-13 | 0.62 (0.59 to 0.65) | 0.61 (0.58 to 0.64) |
| cls_AB | 0.33 (0.29 to 0.36) | 0.35 (0.33 to 0.38) |
| cls_A | 0.33 (0.29 to 0.36) | 0.27 (0.24 to 0.31) |
| cls_B | 0.33 (0.29 to 0.36) | 0.29 (0.26 to 0.32) |
| cls_othermask | 0.28 (0.24 to 0.31) | 0.24 (0.21 to 0.27) |
| cls_web | 0.47 (0.43 to 0.51) | 0.47 (0.44 to 0.50) |
| cls_none | 0.29 (0.26 to 0.31) | 0.27 (0.24 to 0.30) |
| hold100 | 0.21 (0.18 to 0.23) | 0.20 (0.17 to 0.22) |
| rm100 | 0.05 (0.03 to 0.06) | 0.06 (0.04 to 0.07) |
| rl100 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |

## Email Address; gate `all`; fact token; copied at the name tokens

Median k 0.

| Edit | same (442 pairs, 250 people) | cross (537 pairs, 289 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.20 (0.18 to 0.22) | 0.19 (0.17 to 0.21) |
| mlp_all | 0.65 (0.62 to 0.67) | 0.64 (0.62 to 0.67) |
| mlp_0-13 | 0.65 (0.62 to 0.67) | 0.64 (0.62 to 0.67) |
| cls_AB | 0.38 (0.36 to 0.40) | 0.38 (0.36 to 0.40) |
| cls_A | 0.38 (0.36 to 0.40) | 0.32 (0.30 to 0.34) |
| cls_B | 0.38 (0.36 to 0.40) | 0.34 (0.32 to 0.36) |
| cls_othermask | 0.32 (0.29 to 0.34) | 0.28 (0.26 to 0.30) |
| cls_web | 0.49 (0.48 to 0.51) | 0.50 (0.49 to 0.52) |
| cls_none | 0.30 (0.28 to 0.32) | 0.32 (0.29 to 0.34) |
| hold100 | 0.28 (0.25 to 0.30) | 0.27 (0.25 to 0.29) |
| rm100 | 0.08 (0.07 to 0.09) | 0.09 (0.08 to 0.10) |
| rl100 | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `all`; fact token; copied at the last token

Median k 0.

| Edit | same (442 pairs, 250 people) | cross (537 pairs, 289 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| res_L13 | 0.80 (0.78 to 0.83) | 0.79 (0.77 to 0.81) |
| mlp_all | 0.54 (0.51 to 0.56) | 0.54 (0.52 to 0.56) |
| mlp_0-13 | 0.23 (0.20 to 0.26) | 0.22 (0.20 to 0.25) |
| cls_AB | 0.18 (0.16 to 0.21) | 0.19 (0.17 to 0.21) |
| cls_A | 0.18 (0.16 to 0.21) | 0.11 (0.09 to 0.12) |
| cls_B | 0.18 (0.16 to 0.21) | 0.11 (0.10 to 0.13) |
| cls_othermask | 0.05 (0.03 to 0.07) | 0.05 (0.03 to 0.06) |
| cls_web | 0.14 (0.11 to 0.16) | 0.12 (0.11 to 0.14) |
| cls_none | 0.45 (0.43 to 0.47) | 0.46 (0.44 to 0.48) |
| hold100 | 0.41 (0.39 to 0.43) | 0.38 (0.36 to 0.40) |
| rm100 | 0.04 (0.03 to 0.05) | 0.04 (0.03 to 0.05) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `all`; whole answer; copied at the name tokens

Median k 0.

| Edit | same (442 pairs, 250 people) | cross (537 pairs, 289 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (0.99 to 1.00) |
| res_L13 | 0.14 (0.13 to 0.16) | 0.14 (0.13 to 0.15) |
| mlp_all | 0.60 (0.58 to 0.61) | 0.60 (0.58 to 0.62) |
| mlp_0-13 | 0.60 (0.58 to 0.61) | 0.60 (0.58 to 0.62) |
| cls_AB | 0.36 (0.34 to 0.38) | 0.36 (0.35 to 0.38) |
| cls_A | 0.36 (0.34 to 0.38) | 0.29 (0.27 to 0.31) |
| cls_B | 0.36 (0.34 to 0.38) | 0.32 (0.30 to 0.34) |
| cls_othermask | 0.28 (0.26 to 0.30) | 0.25 (0.23 to 0.27) |
| cls_web | 0.47 (0.45 to 0.49) | 0.48 (0.46 to 0.50) |
| cls_none | 0.31 (0.29 to 0.32) | 0.31 (0.29 to 0.32) |
| hold100 | 0.20 (0.18 to 0.22) | 0.20 (0.18 to 0.21) |
| rm100 | 0.07 (0.06 to 0.07) | 0.08 (0.07 to 0.08) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Phone Number; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (2 pairs, 2 people) | cross (14 pairs, 11 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.01 (0.00 to 0.01) | 0.01 (-0.00 to 0.02) |
| mlp_all | 0.75 (0.73 to 0.76) | 0.69 (0.60 to 0.79) |
| mlp_0-13 | 0.75 (0.73 to 0.76) | 0.69 (0.60 to 0.79) |
| cls_AB | 0.84 (0.80 to 0.89) | 0.47 (0.36 to 0.59) |
| cls_A | 0.84 (0.80 to 0.89) | 0.40 (0.31 to 0.49) |
| cls_B | 0.84 (0.80 to 0.89) | 0.37 (0.29 to 0.45) |
| cls_othermask | 0.31 (0.20 to 0.41) | 0.25 (0.15 to 0.34) |
| cls_web | 0.54 (0.54 to 0.55) | 0.46 (0.38 to 0.55) |
| cls_none | 0.39 (0.25 to 0.54) | 0.48 (0.41 to 0.54) |
| hold100 | 0.32 (0.28 to 0.35) | 0.15 (0.07 to 0.23) |
| rm100 | 0.05 (-0.03 to 0.13) | 0.07 (0.02 to 0.11) |
| rl100 | 0.02 (0.01 to 0.02) | 0.00 (-0.01 to 0.01) |

## Phone Number; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 3.

| Edit | same (2 pairs, 2 people) | cross (14 pairs, 11 people) |
|---|---|---|
| res_emb | -0.00 (-0.00 to -0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.99 to 0.99) | 1.00 (0.99 to 1.01) |
| mlp_all | 0.97 (0.96 to 0.98) | 0.96 (0.95 to 0.98) |
| mlp_0-13 | 0.94 (0.93 to 0.95) | 0.91 (0.87 to 0.95) |
| cls_AB | 0.79 (0.79 to 0.80) | 0.82 (0.69 to 0.94) |
| cls_A | 0.79 (0.79 to 0.80) | 0.44 (0.31 to 0.59) |
| cls_B | 0.79 (0.79 to 0.80) | 0.46 (0.38 to 0.55) |
| cls_othermask | 0.29 (0.18 to 0.40) | 0.20 (0.08 to 0.34) |
| cls_web | 0.38 (0.33 to 0.42) | 0.47 (0.35 to 0.61) |
| cls_none | 0.87 (0.86 to 0.87) | 0.72 (0.67 to 0.77) |
| hold100 | 0.53 (0.47 to 0.59) | 0.38 (0.24 to 0.52) |
| rm100 | 0.09 (0.09 to 0.10) | 0.09 (0.03 to 0.15) |
| rl100 | 0.02 (0.02 to 0.02) | 0.01 (-0.00 to 0.01) |

## Phone Number; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (2 pairs, 2 people) | cross (14 pairs, 11 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.00 (0.00 to 0.01) | 0.00 (-0.01 to 0.01) |
| mlp_all | 0.74 (0.73 to 0.75) | 0.69 (0.59 to 0.80) |
| mlp_0-13 | 0.74 (0.73 to 0.75) | 0.69 (0.59 to 0.80) |
| cls_AB | 0.85 (0.81 to 0.90) | 0.46 (0.35 to 0.58) |
| cls_A | 0.85 (0.81 to 0.90) | 0.39 (0.30 to 0.49) |
| cls_B | 0.85 (0.81 to 0.90) | 0.37 (0.28 to 0.45) |
| cls_othermask | 0.31 (0.19 to 0.42) | 0.23 (0.11 to 0.33) |
| cls_web | 0.60 (0.60 to 0.61) | 0.47 (0.37 to 0.59) |
| cls_none | 0.40 (0.26 to 0.54) | 0.46 (0.38 to 0.54) |
| hold100 | 0.32 (0.29 to 0.35) | 0.15 (0.07 to 0.23) |
| rm100 | 0.05 (-0.03 to 0.13) | 0.06 (0.02 to 0.11) |
| rl100 | 0.02 (0.01 to 0.02) | 0.00 (-0.01 to 0.01) |

## Phone Number; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (30 pairs, 26 people) | cross (60 pairs, 44 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.01) | 1.01 (1.00 to 1.01) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.01) |
| mlp_all | 0.71 (0.63 to 0.78) | 0.73 (0.67 to 0.79) |
| mlp_0-13 | 0.71 (0.63 to 0.78) | 0.73 (0.67 to 0.79) |
| cls_AB | 0.38 (0.28 to 0.49) | 0.46 (0.40 to 0.53) |
| cls_A | 0.38 (0.28 to 0.49) | 0.36 (0.30 to 0.41) |
| cls_B | 0.38 (0.28 to 0.49) | 0.40 (0.32 to 0.49) |
| cls_othermask | 0.39 (0.30 to 0.47) | 0.32 (0.25 to 0.40) |
| cls_web | 0.51 (0.42 to 0.60) | 0.46 (0.39 to 0.53) |
| cls_none | 0.49 (0.41 to 0.58) | 0.49 (0.41 to 0.56) |
| hold100 | 0.21 (0.13 to 0.29) | 0.19 (0.12 to 0.25) |
| rm100 | 0.05 (0.01 to 0.10) | 0.07 (0.04 to 0.10) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.01) |

## Phone Number; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 3.

| Edit | same (30 pairs, 26 people) | cross (60 pairs, 44 people) |
|---|---|---|
| res_emb | -0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.98 to 1.00) | 1.00 (0.99 to 1.01) |
| mlp_all | 0.97 (0.96 to 0.98) | 0.98 (0.96 to 1.00) |
| mlp_0-13 | 0.92 (0.88 to 0.96) | 0.92 (0.88 to 0.95) |
| cls_AB | 0.68 (0.60 to 0.75) | 0.78 (0.71 to 0.85) |
| cls_A | 0.68 (0.60 to 0.75) | 0.48 (0.40 to 0.56) |
| cls_B | 0.68 (0.60 to 0.75) | 0.49 (0.43 to 0.54) |
| cls_othermask | 0.47 (0.39 to 0.54) | 0.22 (0.16 to 0.28) |
| cls_web | 0.42 (0.33 to 0.50) | 0.42 (0.35 to 0.49) |
| cls_none | 0.69 (0.64 to 0.74) | 0.67 (0.63 to 0.70) |
| hold100 | 0.34 (0.23 to 0.44) | 0.31 (0.24 to 0.39) |
| rm100 | 0.16 (0.10 to 0.22) | 0.10 (0.07 to 0.14) |
| rl100 | 0.01 (-0.00 to 0.02) | 0.01 (0.00 to 0.01) |

## Phone Number; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (30 pairs, 26 people) | cross (60 pairs, 44 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.01 (0.99 to 1.03) | 1.01 (1.00 to 1.02) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.01 (0.00 to 0.01) |
| mlp_all | 0.70 (0.61 to 0.77) | 0.76 (0.70 to 0.81) |
| mlp_0-13 | 0.70 (0.61 to 0.77) | 0.76 (0.70 to 0.81) |
| cls_AB | 0.36 (0.27 to 0.45) | 0.45 (0.38 to 0.51) |
| cls_A | 0.36 (0.27 to 0.45) | 0.35 (0.31 to 0.40) |
| cls_B | 0.36 (0.27 to 0.45) | 0.40 (0.34 to 0.46) |
| cls_othermask | 0.33 (0.25 to 0.41) | 0.33 (0.27 to 0.39) |
| cls_web | 0.53 (0.43 to 0.63) | 0.48 (0.40 to 0.56) |
| cls_none | 0.48 (0.40 to 0.56) | 0.48 (0.40 to 0.55) |
| hold100 | 0.21 (0.12 to 0.29) | 0.19 (0.12 to 0.25) |
| rm100 | 0.03 (-0.00 to 0.07) | 0.09 (0.06 to 0.12) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.01) |

## Email Address, plain; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (13 pairs, 10 people) | cross (10 pairs, 10 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.01) | 1.00 (0.99 to 1.01) |
| res_L13 | 0.21 (0.11 to 0.31) | 0.20 (0.10 to 0.32) |
| mlp_all | 0.67 (0.58 to 0.75) | 0.78 (0.70 to 0.88) |
| mlp_0-13 | 0.67 (0.59 to 0.75) | 0.78 (0.70 to 0.88) |
| cls_AB | 0.42 (0.31 to 0.53) | 0.44 (0.29 to 0.60) |
| cls_A | 0.42 (0.31 to 0.53) | 0.31 (0.17 to 0.44) |
| cls_B | 0.42 (0.31 to 0.53) | 0.32 (0.25 to 0.38) |
| cls_othermask | 0.37 (0.24 to 0.49) | 0.28 (0.14 to 0.44) |
| cls_web | 0.49 (0.40 to 0.58) | 0.53 (0.46 to 0.62) |
| cls_none | 0.35 (0.25 to 0.44) | 0.26 (0.12 to 0.42) |
| hold100 | 0.31 (0.21 to 0.41) | 0.23 (0.17 to 0.31) |
| rm100 | 0.03 (0.01 to 0.06) | 0.04 (0.00 to 0.10) |
| rl100 | -0.00 (-0.01 to 0.00) | 0.01 (-0.00 to 0.01) |

## Email Address, plain; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (13 pairs, 10 people) | cross (10 pairs, 10 people) |
|---|---|---|
| res_emb | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.81 (0.70 to 0.91) | 0.83 (0.70 to 0.93) |
| mlp_all | 0.42 (0.30 to 0.53) | 0.48 (0.39 to 0.56) |
| mlp_0-13 | 0.06 (-0.03 to 0.14) | 0.16 (0.06 to 0.27) |
| cls_AB | 0.15 (0.08 to 0.22) | 0.13 (0.03 to 0.23) |
| cls_A | 0.15 (0.08 to 0.22) | 0.03 (-0.02 to 0.08) |
| cls_B | 0.15 (0.08 to 0.22) | 0.09 (0.00 to 0.18) |
| cls_othermask | -0.05 (-0.16 to 0.06) | 0.10 (0.02 to 0.18) |
| cls_web | 0.01 (-0.07 to 0.08) | 0.13 (0.08 to 0.19) |
| cls_none | 0.39 (0.28 to 0.50) | 0.43 (0.33 to 0.53) |
| hold100 | 0.32 (0.21 to 0.45) | 0.38 (0.30 to 0.47) |
| rm100 | 0.01 (-0.01 to 0.04) | 0.07 (0.03 to 0.11) |
| rl100 | 0.00 (-0.01 to 0.01) | 0.00 (-0.00 to 0.01) |

## Email Address, plain; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (13 pairs, 10 people) | cross (10 pairs, 10 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.01 (1.00 to 1.03) | 0.99 (0.98 to 1.01) |
| res_L13 | 0.17 (0.12 to 0.22) | 0.16 (0.08 to 0.25) |
| mlp_all | 0.60 (0.54 to 0.67) | 0.71 (0.60 to 0.82) |
| mlp_0-13 | 0.60 (0.54 to 0.67) | 0.71 (0.59 to 0.82) |
| cls_AB | 0.34 (0.21 to 0.47) | 0.45 (0.29 to 0.63) |
| cls_A | 0.34 (0.21 to 0.47) | 0.28 (0.13 to 0.44) |
| cls_B | 0.34 (0.21 to 0.47) | 0.31 (0.21 to 0.41) |
| cls_othermask | 0.34 (0.21 to 0.48) | 0.27 (0.12 to 0.47) |
| cls_web | 0.49 (0.35 to 0.61) | 0.51 (0.42 to 0.63) |
| cls_none | 0.30 (0.22 to 0.38) | 0.31 (0.18 to 0.45) |
| hold100 | 0.22 (0.13 to 0.31) | 0.14 (0.11 to 0.17) |
| rm100 | 0.06 (0.04 to 0.08) | 0.04 (0.01 to 0.07) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.01) |

## Email Address, plain; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (36 pairs, 30 people) | cross (54 pairs, 42 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 0.99 (0.98 to 1.00) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.14 (0.07 to 0.21) | 0.17 (0.11 to 0.23) |
| mlp_all | 0.70 (0.64 to 0.76) | 0.69 (0.64 to 0.75) |
| mlp_0-13 | 0.70 (0.63 to 0.76) | 0.69 (0.63 to 0.75) |
| cls_AB | 0.44 (0.37 to 0.51) | 0.44 (0.39 to 0.51) |
| cls_A | 0.44 (0.37 to 0.51) | 0.32 (0.25 to 0.38) |
| cls_B | 0.44 (0.37 to 0.51) | 0.37 (0.32 to 0.43) |
| cls_othermask | 0.36 (0.30 to 0.44) | 0.24 (0.18 to 0.30) |
| cls_web | 0.50 (0.45 to 0.54) | 0.49 (0.44 to 0.53) |
| cls_none | 0.35 (0.29 to 0.42) | 0.32 (0.25 to 0.39) |
| hold100 | 0.32 (0.25 to 0.39) | 0.28 (0.22 to 0.34) |
| rm100 | 0.06 (0.04 to 0.10) | 0.09 (0.06 to 0.12) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.01) |

## Email Address, plain; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (36 pairs, 30 people) | cross (54 pairs, 42 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.01 (-0.00 to 0.03) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.86 (0.78 to 0.93) | 0.86 (0.80 to 0.91) |
| mlp_all | 0.55 (0.45 to 0.65) | 0.56 (0.49 to 0.62) |
| mlp_0-13 | 0.26 (0.15 to 0.39) | 0.23 (0.16 to 0.30) |
| cls_AB | 0.27 (0.16 to 0.39) | 0.19 (0.14 to 0.24) |
| cls_A | 0.27 (0.16 to 0.39) | 0.08 (0.05 to 0.11) |
| cls_B | 0.27 (0.16 to 0.39) | 0.15 (0.09 to 0.21) |
| cls_othermask | 0.02 (-0.09 to 0.12) | 0.04 (0.00 to 0.08) |
| cls_web | 0.11 (0.03 to 0.22) | 0.13 (0.09 to 0.17) |
| cls_none | 0.48 (0.41 to 0.57) | 0.48 (0.43 to 0.54) |
| hold100 | 0.43 (0.36 to 0.50) | 0.39 (0.34 to 0.43) |
| rm100 | 0.02 (0.00 to 0.05) | 0.07 (0.04 to 0.09) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Email Address, plain; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (36 pairs, 30 people) | cross (54 pairs, 42 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.98 to 1.01) | 0.99 (0.98 to 1.00) |
| res_L13 | 0.11 (0.07 to 0.16) | 0.12 (0.09 to 0.16) |
| mlp_all | 0.66 (0.61 to 0.71) | 0.68 (0.62 to 0.73) |
| mlp_0-13 | 0.66 (0.61 to 0.71) | 0.68 (0.62 to 0.73) |
| cls_AB | 0.39 (0.32 to 0.45) | 0.45 (0.40 to 0.50) |
| cls_A | 0.39 (0.32 to 0.45) | 0.32 (0.26 to 0.37) |
| cls_B | 0.39 (0.32 to 0.45) | 0.37 (0.32 to 0.42) |
| cls_othermask | 0.35 (0.27 to 0.42) | 0.25 (0.20 to 0.31) |
| cls_web | 0.50 (0.43 to 0.58) | 0.48 (0.43 to 0.53) |
| cls_none | 0.35 (0.29 to 0.40) | 0.33 (0.27 to 0.39) |
| hold100 | 0.23 (0.18 to 0.28) | 0.20 (0.17 to 0.24) |
| rm100 | 0.07 (0.05 to 0.09) | 0.08 (0.06 to 0.10) |
| rl100 | 0.01 (0.00 to 0.01) | 0.00 (-0.00 to 0.01) |
