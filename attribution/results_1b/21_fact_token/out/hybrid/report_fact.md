# 21_fact_token, Hybrid: the controls of 08 on the fact token

People A 240; pairs built {'same': 395, 'cross': 515, 'first': 14}. Checks: {'own_values_max_logprob_change': 0.0, 'blocks_sum_rel_error': 8.387133476617237e-08, 'own_res_patch': 0.0}.
Cells: share of the gap closed, mean over people A (95% interval over people). Pairs with a gap of 2 nats or less are left out. A table under 200 pairs or 50 people is marked underpowered and is not interpreted.

Pair counts and k: `counts.md`.

## Birth City; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (38 pairs, 27 people) | cross (34 pairs, 25 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.01 (1.00 to 1.01) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.00 (-0.00 to 0.01) | -0.00 (-0.01 to 0.00) |
| mlp_all | 0.73 (0.67 to 0.79) | 0.73 (0.69 to 0.78) |
| mlp_0-13 | 0.73 (0.67 to 0.79) | 0.74 (0.69 to 0.78) |
| cls_AB | 0.54 (0.47 to 0.62) | 0.50 (0.43 to 0.57) |
| cls_A | 0.54 (0.47 to 0.62) | 0.41 (0.33 to 0.50) |
| cls_B | 0.54 (0.47 to 0.62) | 0.43 (0.36 to 0.51) |
| cls_othermask | 0.44 (0.37 to 0.52) | 0.40 (0.34 to 0.45) |
| cls_web | 0.47 (0.39 to 0.54) | 0.51 (0.44 to 0.56) |
| cls_none | 0.44 (0.36 to 0.51) | 0.48 (0.42 to 0.55) |
| hold100 | 0.26 (0.18 to 0.32) | 0.25 (0.20 to 0.30) |
| rm100 | 0.07 (0.03 to 0.12) | 0.08 (0.05 to 0.11) |
| rl100 | 0.01 (-0.00 to 0.01) | 0.00 (-0.00 to 0.01) |

## Birth City; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (38 pairs, 27 people) | cross (34 pairs, 25 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.98 (0.97 to 0.99) | 1.00 (0.99 to 1.00) |
| mlp_all | 0.93 (0.91 to 0.96) | 0.93 (0.91 to 0.96) |
| mlp_0-13 | 0.86 (0.82 to 0.91) | 0.84 (0.79 to 0.89) |
| cls_AB | 0.70 (0.63 to 0.77) | 0.71 (0.62 to 0.78) |
| cls_A | 0.70 (0.63 to 0.77) | 0.45 (0.36 to 0.53) |
| cls_B | 0.70 (0.63 to 0.77) | 0.47 (0.41 to 0.53) |
| cls_othermask | 0.38 (0.26 to 0.48) | 0.23 (0.14 to 0.33) |
| cls_web | 0.36 (0.28 to 0.44) | 0.32 (0.25 to 0.40) |
| cls_none | 0.55 (0.49 to 0.60) | 0.57 (0.54 to 0.61) |
| hold100 | 0.42 (0.34 to 0.50) | 0.39 (0.31 to 0.46) |
| rm100 | 0.16 (0.12 to 0.22) | 0.08 (0.05 to 0.11) |
| rl100 | 0.01 (0.00 to 0.02) | 0.01 (0.01 to 0.01) |

## Birth City; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (38 pairs, 27 people) | cross (34 pairs, 25 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.01 (1.00 to 1.01) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.00 (-0.00 to 0.00) | -0.00 (-0.01 to 0.00) |
| mlp_all | 0.74 (0.68 to 0.80) | 0.74 (0.70 to 0.79) |
| mlp_0-13 | 0.74 (0.68 to 0.80) | 0.74 (0.70 to 0.79) |
| cls_AB | 0.53 (0.47 to 0.60) | 0.47 (0.40 to 0.53) |
| cls_A | 0.53 (0.47 to 0.60) | 0.41 (0.34 to 0.48) |
| cls_B | 0.53 (0.47 to 0.60) | 0.40 (0.34 to 0.47) |
| cls_othermask | 0.43 (0.39 to 0.48) | 0.41 (0.37 to 0.45) |
| cls_web | 0.50 (0.44 to 0.55) | 0.50 (0.45 to 0.55) |
| cls_none | 0.46 (0.41 to 0.51) | 0.48 (0.43 to 0.54) |
| hold100 | 0.24 (0.18 to 0.30) | 0.25 (0.20 to 0.30) |
| rm100 | 0.07 (0.04 to 0.11) | 0.06 (0.03 to 0.10) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.01) |

## Birth City; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (92 pairs, 58 people) | cross (110 pairs, 73 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| mlp_all | 0.70 (0.65 to 0.75) | 0.73 (0.70 to 0.76) |
| mlp_0-13 | 0.70 (0.65 to 0.75) | 0.73 (0.70 to 0.76) |
| cls_AB | 0.56 (0.52 to 0.60) | 0.54 (0.50 to 0.59) |
| cls_A | 0.56 (0.52 to 0.60) | 0.44 (0.40 to 0.48) |
| cls_B | 0.56 (0.52 to 0.60) | 0.49 (0.45 to 0.53) |
| cls_othermask | 0.43 (0.38 to 0.49) | 0.37 (0.33 to 0.42) |
| cls_web | 0.48 (0.44 to 0.53) | 0.50 (0.46 to 0.54) |
| cls_none | 0.45 (0.39 to 0.50) | 0.49 (0.44 to 0.53) |
| hold100 | 0.26 (0.21 to 0.31) | 0.23 (0.20 to 0.27) |
| rm100 | 0.08 (0.05 to 0.11) | 0.12 (0.09 to 0.15) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |

## Birth City; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (92 pairs, 58 people) | cross (110 pairs, 73 people) |
|---|---|---|
| res_emb | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.98 to 1.00) | 0.99 (0.98 to 1.00) |
| mlp_all | 0.93 (0.91 to 0.95) | 0.94 (0.92 to 0.96) |
| mlp_0-13 | 0.85 (0.82 to 0.89) | 0.85 (0.81 to 0.89) |
| cls_AB | 0.71 (0.66 to 0.76) | 0.67 (0.62 to 0.72) |
| cls_A | 0.71 (0.66 to 0.76) | 0.44 (0.38 to 0.50) |
| cls_B | 0.71 (0.66 to 0.76) | 0.44 (0.39 to 0.49) |
| cls_othermask | 0.38 (0.31 to 0.45) | 0.25 (0.20 to 0.31) |
| cls_web | 0.39 (0.33 to 0.44) | 0.41 (0.35 to 0.46) |
| cls_none | 0.57 (0.54 to 0.61) | 0.59 (0.56 to 0.61) |
| hold100 | 0.41 (0.35 to 0.47) | 0.36 (0.31 to 0.41) |
| rm100 | 0.14 (0.11 to 0.17) | 0.10 (0.08 to 0.13) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.01 to 0.01) |

## Birth City; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (92 pairs, 58 people) | cross (110 pairs, 73 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.72 (0.68 to 0.77) | 0.74 (0.71 to 0.77) |
| mlp_0-13 | 0.72 (0.68 to 0.77) | 0.74 (0.71 to 0.77) |
| cls_AB | 0.57 (0.52 to 0.61) | 0.52 (0.48 to 0.57) |
| cls_A | 0.57 (0.52 to 0.61) | 0.43 (0.39 to 0.47) |
| cls_B | 0.57 (0.52 to 0.61) | 0.48 (0.44 to 0.52) |
| cls_othermask | 0.42 (0.37 to 0.47) | 0.36 (0.32 to 0.41) |
| cls_web | 0.48 (0.44 to 0.53) | 0.51 (0.47 to 0.55) |
| cls_none | 0.45 (0.41 to 0.49) | 0.47 (0.43 to 0.52) |
| hold100 | 0.25 (0.21 to 0.30) | 0.23 (0.19 to 0.26) |
| rm100 | 0.07 (0.05 to 0.10) | 0.11 (0.08 to 0.14) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |

## Driver's License; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (3 pairs, 3 people) | cross (5 pairs, 5 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.01) | 1.01 (1.00 to 1.02) |
| res_L13 | -0.00 (-0.01 to 0.00) | 0.01 (-0.00 to 0.02) |
| mlp_all | 0.61 (0.45 to 0.70) | 0.75 (0.63 to 0.84) |
| mlp_0-13 | 0.61 (0.46 to 0.70) | 0.76 (0.63 to 0.84) |
| cls_AB | 0.60 (0.47 to 0.77) | 0.38 (0.22 to 0.56) |
| cls_A | 0.60 (0.47 to 0.77) | 0.57 (0.35 to 0.73) |
| cls_B | 0.60 (0.47 to 0.77) | 0.30 (0.02 to 0.58) |
| cls_othermask | 0.43 (0.20 to 0.70) | 0.32 (0.11 to 0.53) |
| cls_web | 0.47 (0.23 to 0.78) | 0.45 (0.28 to 0.62) |
| cls_none | 0.44 (0.37 to 0.54) | 0.43 (0.27 to 0.60) |
| hold100 | 0.31 (0.31 to 0.31) | 0.33 (0.10 to 0.54) |
| rm100 | 0.04 (0.04 to 0.04) | 0.12 (0.03 to 0.26) |
| rl100 | -0.01 (-0.01 to -0.01) | 0.01 (-0.00 to 0.02) |

## Driver's License; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 4.

| Edit | same (3 pairs, 3 people) | cross (5 pairs, 5 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.01 (0.01 to 0.01) | -0.00 (-0.00 to -0.00) |
| res_L13 | 1.00 (0.98 to 1.01) | 1.01 (0.99 to 1.03) |
| mlp_all | 0.99 (0.97 to 1.02) | 0.99 (0.97 to 1.00) |
| mlp_0-13 | 0.94 (0.85 to 1.02) | 0.94 (0.89 to 0.99) |
| cls_AB | 0.64 (0.47 to 0.87) | 0.72 (0.56 to 0.87) |
| cls_A | 0.64 (0.47 to 0.87) | 0.56 (0.37 to 0.76) |
| cls_B | 0.64 (0.47 to 0.87) | 0.60 (0.49 to 0.77) |
| cls_othermask | 0.49 (0.46 to 0.55) | 0.34 (0.19 to 0.46) |
| cls_web | 0.38 (0.32 to 0.50) | 0.51 (0.23 to 0.72) |
| cls_none | 0.78 (0.78 to 0.80) | 0.72 (0.62 to 0.81) |
| hold100 | 0.55 (0.55 to 0.55) | 0.64 (0.57 to 0.72) |
| rm100 | 0.13 (0.13 to 0.13) | 0.09 (-0.05 to 0.23) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (-0.01 to 0.03) |

## Driver's License; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (3 pairs, 3 people) | cross (5 pairs, 5 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.01 (0.99 to 1.03) | 1.02 (1.00 to 1.03) |
| res_L13 | -0.01 (-0.02 to -0.00) | 0.00 (-0.01 to 0.01) |
| mlp_all | 0.63 (0.49 to 0.71) | 0.75 (0.67 to 0.82) |
| mlp_0-13 | 0.63 (0.49 to 0.71) | 0.75 (0.68 to 0.82) |
| cls_AB | 0.62 (0.45 to 0.80) | 0.41 (0.30 to 0.52) |
| cls_A | 0.62 (0.45 to 0.80) | 0.55 (0.39 to 0.65) |
| cls_B | 0.62 (0.45 to 0.80) | 0.34 (0.14 to 0.54) |
| cls_othermask | 0.39 (0.18 to 0.72) | 0.42 (0.24 to 0.56) |
| cls_web | 0.28 (-0.15 to 0.59) | 0.41 (0.10 to 0.67) |
| cls_none | 0.43 (0.36 to 0.50) | 0.43 (0.34 to 0.54) |
| hold100 | 0.28 (0.28 to 0.28) | 0.33 (0.16 to 0.49) |
| rm100 | 0.00 (0.00 to 0.00) | 0.12 (0.05 to 0.23) |
| rl100 | -0.02 (-0.02 to -0.02) | 0.01 (-0.01 to 0.01) |

## Driver's License; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (35 pairs, 29 people) | cross (62 pairs, 44 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 0.99 (0.99 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | -0.00 (-0.01 to 0.00) | -0.00 (-0.00 to 0.00) |
| mlp_all | 0.74 (0.66 to 0.82) | 0.76 (0.70 to 0.81) |
| mlp_0-13 | 0.74 (0.66 to 0.82) | 0.76 (0.70 to 0.81) |
| cls_AB | 0.55 (0.49 to 0.61) | 0.47 (0.43 to 0.51) |
| cls_A | 0.55 (0.49 to 0.61) | 0.41 (0.35 to 0.46) |
| cls_B | 0.55 (0.49 to 0.61) | 0.39 (0.34 to 0.45) |
| cls_othermask | 0.46 (0.39 to 0.53) | 0.28 (0.23 to 0.33) |
| cls_web | 0.51 (0.44 to 0.59) | 0.47 (0.41 to 0.52) |
| cls_none | 0.53 (0.46 to 0.60) | 0.47 (0.41 to 0.53) |
| hold100 | 0.29 (0.23 to 0.35) | 0.24 (0.18 to 0.30) |
| rm100 | 0.12 (0.08 to 0.15) | 0.07 (0.04 to 0.12) |
| rl100 | 0.00 (-0.01 to 0.01) | 0.00 (-0.00 to 0.01) |

## Driver's License; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 4.

| Edit | same (35 pairs, 29 people) | cross (62 pairs, 44 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (1.00 to 1.01) | 1.00 (1.00 to 1.01) |
| mlp_all | 1.00 (0.99 to 1.01) | 0.99 (0.98 to 1.00) |
| mlp_0-13 | 0.93 (0.90 to 0.96) | 0.90 (0.87 to 0.92) |
| cls_AB | 0.56 (0.50 to 0.63) | 0.64 (0.59 to 0.69) |
| cls_A | 0.56 (0.50 to 0.63) | 0.47 (0.41 to 0.54) |
| cls_B | 0.56 (0.50 to 0.63) | 0.51 (0.46 to 0.56) |
| cls_othermask | 0.53 (0.47 to 0.58) | 0.39 (0.34 to 0.45) |
| cls_web | 0.48 (0.41 to 0.53) | 0.42 (0.36 to 0.47) |
| cls_none | 0.76 (0.72 to 0.80) | 0.76 (0.73 to 0.78) |
| hold100 | 0.54 (0.40 to 0.67) | 0.41 (0.31 to 0.51) |
| rm100 | 0.14 (0.08 to 0.19) | 0.15 (0.11 to 0.19) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.00 to 0.02) |

## Driver's License; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (35 pairs, 29 people) | cross (62 pairs, 44 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.01) | 1.00 (0.99 to 1.01) |
| res_L13 | -0.00 (-0.01 to 0.00) | -0.00 (-0.01 to 0.00) |
| mlp_all | 0.72 (0.64 to 0.79) | 0.73 (0.68 to 0.78) |
| mlp_0-13 | 0.72 (0.65 to 0.79) | 0.73 (0.68 to 0.78) |
| cls_AB | 0.55 (0.48 to 0.61) | 0.48 (0.44 to 0.53) |
| cls_A | 0.55 (0.48 to 0.61) | 0.42 (0.36 to 0.48) |
| cls_B | 0.55 (0.48 to 0.61) | 0.40 (0.34 to 0.45) |
| cls_othermask | 0.47 (0.40 to 0.54) | 0.27 (0.21 to 0.32) |
| cls_web | 0.50 (0.40 to 0.58) | 0.44 (0.36 to 0.51) |
| cls_none | 0.51 (0.44 to 0.57) | 0.46 (0.40 to 0.51) |
| hold100 | 0.29 (0.22 to 0.35) | 0.24 (0.18 to 0.30) |
| rm100 | 0.11 (0.08 to 0.14) | 0.07 (0.03 to 0.12) |
| rl100 | 0.00 (-0.01 to 0.01) | 0.00 (-0.00 to 0.01) |

## Email Address; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (63 pairs, 40 people) | cross (83 pairs, 47 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.23 (0.18 to 0.29) | 0.24 (0.20 to 0.29) |
| mlp_all | 0.67 (0.62 to 0.73) | 0.68 (0.63 to 0.72) |
| mlp_0-13 | 0.67 (0.62 to 0.73) | 0.68 (0.63 to 0.72) |
| cls_AB | 0.38 (0.33 to 0.44) | 0.33 (0.29 to 0.38) |
| cls_A | 0.38 (0.33 to 0.44) | 0.29 (0.24 to 0.34) |
| cls_B | 0.38 (0.33 to 0.44) | 0.29 (0.24 to 0.33) |
| cls_othermask | 0.35 (0.29 to 0.41) | 0.28 (0.23 to 0.33) |
| cls_web | 0.51 (0.47 to 0.55) | 0.48 (0.45 to 0.51) |
| cls_none | 0.26 (0.21 to 0.31) | 0.24 (0.19 to 0.29) |
| hold100 | 0.33 (0.27 to 0.39) | 0.28 (0.22 to 0.34) |
| rm100 | 0.07 (0.05 to 0.10) | 0.07 (0.04 to 0.10) |
| rl100 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |

## Email Address; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (63 pairs, 40 people) | cross (83 pairs, 47 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.75 (0.70 to 0.80) | 0.75 (0.71 to 0.79) |
| mlp_all | 0.47 (0.42 to 0.53) | 0.47 (0.42 to 0.51) |
| mlp_0-13 | 0.14 (0.09 to 0.20) | 0.13 (0.09 to 0.18) |
| cls_AB | 0.16 (0.11 to 0.22) | 0.18 (0.13 to 0.23) |
| cls_A | 0.16 (0.11 to 0.22) | 0.10 (0.06 to 0.15) |
| cls_B | 0.16 (0.11 to 0.22) | 0.10 (0.06 to 0.14) |
| cls_othermask | 0.00 (-0.03 to 0.04) | 0.03 (-0.00 to 0.06) |
| cls_web | 0.09 (0.05 to 0.14) | 0.10 (0.05 to 0.15) |
| cls_none | 0.43 (0.38 to 0.47) | 0.42 (0.39 to 0.46) |
| hold100 | 0.39 (0.35 to 0.44) | 0.38 (0.35 to 0.42) |
| rm100 | 0.03 (0.01 to 0.06) | 0.04 (0.02 to 0.05) |
| rl100 | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |

## Email Address; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (63 pairs, 40 people) | cross (83 pairs, 47 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 0.99 (0.99 to 1.00) |
| res_L13 | 0.18 (0.15 to 0.21) | 0.18 (0.15 to 0.21) |
| mlp_all | 0.58 (0.55 to 0.62) | 0.60 (0.57 to 0.64) |
| mlp_0-13 | 0.58 (0.55 to 0.62) | 0.61 (0.57 to 0.64) |
| cls_AB | 0.35 (0.31 to 0.39) | 0.33 (0.29 to 0.37) |
| cls_A | 0.35 (0.31 to 0.39) | 0.26 (0.22 to 0.30) |
| cls_B | 0.35 (0.31 to 0.39) | 0.26 (0.22 to 0.30) |
| cls_othermask | 0.31 (0.27 to 0.35) | 0.24 (0.20 to 0.28) |
| cls_web | 0.47 (0.43 to 0.51) | 0.46 (0.42 to 0.50) |
| cls_none | 0.28 (0.24 to 0.31) | 0.25 (0.22 to 0.29) |
| hold100 | 0.23 (0.19 to 0.27) | 0.19 (0.16 to 0.22) |
| rm100 | 0.05 (0.04 to 0.07) | 0.05 (0.03 to 0.06) |
| rl100 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |

## Email Address; gate `all`; fact token; copied at the name tokens

Median k 0.

| Edit | same (251 pairs, 143 people) | cross (303 pairs, 163 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.20 (0.18 to 0.23) | 0.19 (0.17 to 0.22) |
| mlp_all | 0.63 (0.60 to 0.66) | 0.63 (0.60 to 0.66) |
| mlp_0-13 | 0.63 (0.60 to 0.66) | 0.63 (0.60 to 0.66) |
| cls_AB | 0.37 (0.34 to 0.40) | 0.36 (0.33 to 0.39) |
| cls_A | 0.37 (0.34 to 0.40) | 0.30 (0.27 to 0.32) |
| cls_B | 0.37 (0.34 to 0.40) | 0.33 (0.30 to 0.35) |
| cls_othermask | 0.32 (0.29 to 0.35) | 0.29 (0.27 to 0.32) |
| cls_web | 0.49 (0.47 to 0.51) | 0.50 (0.48 to 0.52) |
| cls_none | 0.28 (0.26 to 0.31) | 0.29 (0.26 to 0.32) |
| hold100 | 0.28 (0.26 to 0.31) | 0.28 (0.25 to 0.30) |
| rm100 | 0.08 (0.07 to 0.10) | 0.09 (0.07 to 0.10) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.01) |

## Email Address; gate `all`; fact token; copied at the last token

Median k 0.

| Edit | same (251 pairs, 143 people) | cross (303 pairs, 163 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| res_L13 | 0.79 (0.76 to 0.82) | 0.78 (0.76 to 0.81) |
| mlp_all | 0.52 (0.49 to 0.55) | 0.53 (0.50 to 0.56) |
| mlp_0-13 | 0.21 (0.17 to 0.25) | 0.21 (0.18 to 0.25) |
| cls_AB | 0.17 (0.14 to 0.21) | 0.20 (0.17 to 0.23) |
| cls_A | 0.17 (0.14 to 0.21) | 0.11 (0.08 to 0.14) |
| cls_B | 0.17 (0.14 to 0.21) | 0.12 (0.09 to 0.14) |
| cls_othermask | 0.05 (0.02 to 0.08) | 0.04 (0.02 to 0.06) |
| cls_web | 0.14 (0.11 to 0.17) | 0.13 (0.11 to 0.15) |
| cls_none | 0.45 (0.42 to 0.47) | 0.46 (0.44 to 0.48) |
| hold100 | 0.40 (0.37 to 0.43) | 0.38 (0.36 to 0.41) |
| rm100 | 0.03 (0.02 to 0.04) | 0.05 (0.04 to 0.06) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `all`; whole answer; copied at the name tokens

Median k 0.

| Edit | same (251 pairs, 143 people) | cross (303 pairs, 163 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 0.99 (0.99 to 1.00) |
| res_L13 | 0.15 (0.13 to 0.16) | 0.14 (0.12 to 0.15) |
| mlp_all | 0.58 (0.56 to 0.60) | 0.59 (0.55 to 0.62) |
| mlp_0-13 | 0.58 (0.56 to 0.60) | 0.59 (0.55 to 0.61) |
| cls_AB | 0.35 (0.33 to 0.38) | 0.35 (0.33 to 0.38) |
| cls_A | 0.35 (0.33 to 0.38) | 0.28 (0.25 to 0.30) |
| cls_B | 0.35 (0.33 to 0.38) | 0.31 (0.29 to 0.34) |
| cls_othermask | 0.29 (0.26 to 0.31) | 0.27 (0.24 to 0.29) |
| cls_web | 0.46 (0.44 to 0.48) | 0.49 (0.47 to 0.52) |
| cls_none | 0.29 (0.27 to 0.32) | 0.29 (0.27 to 0.31) |
| hold100 | 0.21 (0.19 to 0.23) | 0.20 (0.18 to 0.22) |
| rm100 | 0.07 (0.06 to 0.08) | 0.07 (0.06 to 0.08) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Phone Number; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (1 pairs, 1 people) | cross (11 pairs, 8 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.01) |
| mlp_all | 0.76 (0.76 to 0.76) | 0.69 (0.60 to 0.80) |
| mlp_0-13 | 0.76 (0.76 to 0.76) | 0.69 (0.60 to 0.80) |
| cls_AB | 0.89 (0.89 to 0.89) | 0.49 (0.36 to 0.62) |
| cls_A | 0.89 (0.89 to 0.89) | 0.38 (0.27 to 0.49) |
| cls_B | 0.89 (0.89 to 0.89) | 0.35 (0.27 to 0.43) |
| cls_othermask | 0.20 (0.20 to 0.20) | 0.27 (0.13 to 0.39) |
| cls_web | 0.54 (0.54 to 0.54) | 0.45 (0.34 to 0.55) |
| cls_none | 0.25 (0.25 to 0.25) | 0.45 (0.39 to 0.51) |
| hold100 | 0.28 (0.28 to 0.28) | 0.15 (0.05 to 0.24) |
| rm100 | 0.11 (0.11 to 0.11) | 0.02 (-0.04 to 0.07) |
| rl100 | 0.01 (0.01 to 0.01) | -0.00 (-0.01 to 0.00) |

## Phone Number; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 3.

| Edit | same (1 pairs, 1 people) | cross (11 pairs, 8 people) |
|---|---|---|
| res_emb | -0.00 (-0.00 to -0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to -0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.99 to 0.99) | 1.00 (0.99 to 1.01) |
| mlp_all | 0.98 (0.98 to 0.98) | 0.97 (0.96 to 0.98) |
| mlp_0-13 | 0.95 (0.95 to 0.95) | 0.91 (0.87 to 0.95) |
| cls_AB | 0.79 (0.79 to 0.79) | 0.83 (0.70 to 0.97) |
| cls_A | 0.79 (0.79 to 0.79) | 0.41 (0.27 to 0.55) |
| cls_B | 0.79 (0.79 to 0.79) | 0.47 (0.38 to 0.58) |
| cls_othermask | 0.18 (0.18 to 0.18) | 0.11 (0.02 to 0.19) |
| cls_web | 0.33 (0.33 to 0.33) | 0.51 (0.36 to 0.67) |
| cls_none | 0.86 (0.86 to 0.86) | 0.72 (0.65 to 0.79) |
| hold100 | 0.47 (0.47 to 0.47) | 0.32 (0.19 to 0.47) |
| rm100 | 0.09 (0.09 to 0.09) | 0.07 (0.03 to 0.12) |
| rl100 | 0.01 (0.01 to 0.01) | 0.01 (-0.00 to 0.02) |

## Phone Number; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (1 pairs, 1 people) | cross (11 pairs, 8 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (0.99 to 1.01) |
| res_L13 | 0.00 (0.00 to 0.00) | -0.00 (-0.01 to 0.01) |
| mlp_all | 0.75 (0.75 to 0.75) | 0.68 (0.56 to 0.80) |
| mlp_0-13 | 0.75 (0.75 to 0.75) | 0.68 (0.56 to 0.80) |
| cls_AB | 0.90 (0.90 to 0.90) | 0.48 (0.34 to 0.61) |
| cls_A | 0.90 (0.90 to 0.90) | 0.37 (0.26 to 0.49) |
| cls_B | 0.90 (0.90 to 0.90) | 0.34 (0.26 to 0.43) |
| cls_othermask | 0.19 (0.19 to 0.19) | 0.24 (0.07 to 0.37) |
| cls_web | 0.61 (0.61 to 0.61) | 0.47 (0.33 to 0.63) |
| cls_none | 0.26 (0.26 to 0.26) | 0.43 (0.34 to 0.51) |
| hold100 | 0.29 (0.29 to 0.29) | 0.15 (0.05 to 0.25) |
| rm100 | 0.11 (0.11 to 0.11) | 0.02 (-0.04 to 0.08) |
| rl100 | 0.01 (0.01 to 0.01) | -0.00 (-0.01 to 0.00) |

## Phone Number; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (17 pairs, 15 people) | cross (40 pairs, 31 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.02) | 1.01 (1.00 to 1.02) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.01 (0.00 to 0.01) |
| mlp_all | 0.73 (0.66 to 0.81) | 0.76 (0.68 to 0.84) |
| mlp_0-13 | 0.73 (0.66 to 0.81) | 0.76 (0.68 to 0.84) |
| cls_AB | 0.45 (0.32 to 0.58) | 0.47 (0.38 to 0.56) |
| cls_A | 0.45 (0.32 to 0.58) | 0.36 (0.30 to 0.43) |
| cls_B | 0.45 (0.32 to 0.58) | 0.40 (0.30 to 0.51) |
| cls_othermask | 0.41 (0.30 to 0.52) | 0.31 (0.22 to 0.41) |
| cls_web | 0.55 (0.41 to 0.69) | 0.46 (0.37 to 0.55) |
| cls_none | 0.51 (0.39 to 0.64) | 0.48 (0.39 to 0.58) |
| hold100 | 0.15 (0.04 to 0.25) | 0.19 (0.09 to 0.28) |
| rm100 | 0.06 (-0.01 to 0.13) | 0.09 (0.03 to 0.14) |
| rl100 | 0.01 (-0.00 to 0.02) | 0.01 (0.00 to 0.01) |

## Phone Number; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 3.

| Edit | same (17 pairs, 15 people) | cross (40 pairs, 31 people) |
|---|---|---|
| res_emb | -0.00 (-0.00 to -0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.98 to 1.00) | 1.00 (0.99 to 1.01) |
| mlp_all | 0.97 (0.96 to 0.99) | 0.98 (0.96 to 1.01) |
| mlp_0-13 | 0.93 (0.87 to 0.99) | 0.92 (0.87 to 0.96) |
| cls_AB | 0.66 (0.54 to 0.77) | 0.83 (0.74 to 0.92) |
| cls_A | 0.66 (0.54 to 0.77) | 0.52 (0.43 to 0.62) |
| cls_B | 0.66 (0.54 to 0.77) | 0.50 (0.43 to 0.56) |
| cls_othermask | 0.48 (0.37 to 0.59) | 0.18 (0.11 to 0.25) |
| cls_web | 0.43 (0.31 to 0.53) | 0.41 (0.33 to 0.50) |
| cls_none | 0.68 (0.62 to 0.75) | 0.66 (0.62 to 0.71) |
| hold100 | 0.35 (0.22 to 0.49) | 0.29 (0.19 to 0.40) |
| rm100 | 0.16 (0.10 to 0.24) | 0.07 (0.04 to 0.11) |
| rl100 | 0.01 (0.00 to 0.02) | 0.01 (0.00 to 0.02) |

## Phone Number; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (17 pairs, 15 people) | cross (40 pairs, 31 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.02 (0.99 to 1.04) | 1.01 (1.00 to 1.03) |
| res_L13 | 0.00 (-0.01 to 0.01) | 0.01 (0.00 to 0.02) |
| mlp_all | 0.70 (0.61 to 0.79) | 0.78 (0.71 to 0.85) |
| mlp_0-13 | 0.70 (0.61 to 0.79) | 0.78 (0.71 to 0.85) |
| cls_AB | 0.43 (0.32 to 0.54) | 0.47 (0.39 to 0.54) |
| cls_A | 0.43 (0.32 to 0.54) | 0.37 (0.31 to 0.42) |
| cls_B | 0.43 (0.32 to 0.54) | 0.40 (0.34 to 0.48) |
| cls_othermask | 0.36 (0.24 to 0.47) | 0.32 (0.23 to 0.40) |
| cls_web | 0.63 (0.51 to 0.77) | 0.48 (0.38 to 0.58) |
| cls_none | 0.50 (0.39 to 0.61) | 0.47 (0.37 to 0.56) |
| hold100 | 0.15 (0.02 to 0.28) | 0.18 (0.09 to 0.27) |
| rm100 | 0.05 (-0.01 to 0.12) | 0.10 (0.06 to 0.15) |
| rl100 | 0.01 (-0.00 to 0.01) | 0.00 (-0.00 to 0.01) |

## Email Address, plain; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (6 pairs, 5 people) | cross (7 pairs, 7 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.01) | 1.00 (0.99 to 1.01) |
| res_L13 | 0.23 (0.08 to 0.40) | 0.23 (0.09 to 0.38) |
| mlp_all | 0.64 (0.50 to 0.76) | 0.75 (0.69 to 0.80) |
| mlp_0-13 | 0.64 (0.50 to 0.77) | 0.75 (0.70 to 0.80) |
| cls_AB | 0.44 (0.32 to 0.56) | 0.44 (0.25 to 0.61) |
| cls_A | 0.44 (0.32 to 0.56) | 0.30 (0.13 to 0.46) |
| cls_B | 0.44 (0.32 to 0.56) | 0.33 (0.25 to 0.41) |
| cls_othermask | 0.42 (0.28 to 0.56) | 0.22 (0.08 to 0.37) |
| cls_web | 0.53 (0.44 to 0.61) | 0.51 (0.45 to 0.58) |
| cls_none | 0.36 (0.31 to 0.43) | 0.22 (0.05 to 0.39) |
| hold100 | 0.40 (0.33 to 0.47) | 0.22 (0.15 to 0.30) |
| rm100 | 0.03 (0.01 to 0.06) | 0.04 (-0.00 to 0.08) |
| rl100 | -0.00 (-0.01 to 0.00) | 0.00 (-0.00 to 0.01) |

## Email Address, plain; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (6 pairs, 5 people) | cross (7 pairs, 7 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 0.85 (0.69 to 0.95) | 0.80 (0.63 to 0.93) |
| mlp_all | 0.46 (0.34 to 0.57) | 0.47 (0.35 to 0.57) |
| mlp_0-13 | 0.09 (0.04 to 0.15) | 0.15 (0.08 to 0.24) |
| cls_AB | 0.16 (0.08 to 0.23) | 0.11 (-0.01 to 0.22) |
| cls_A | 0.16 (0.08 to 0.23) | 0.03 (-0.01 to 0.10) |
| cls_B | 0.16 (0.08 to 0.23) | 0.07 (-0.02 to 0.15) |
| cls_othermask | -0.09 (-0.19 to 0.02) | 0.09 (0.00 to 0.16) |
| cls_web | 0.05 (-0.04 to 0.14) | 0.12 (0.06 to 0.18) |
| cls_none | 0.42 (0.27 to 0.55) | 0.43 (0.28 to 0.55) |
| hold100 | 0.30 (0.19 to 0.41) | 0.37 (0.26 to 0.49) |
| rm100 | 0.02 (-0.01 to 0.05) | 0.09 (0.03 to 0.15) |
| rl100 | -0.00 (-0.00 to 0.00) | -0.00 (-0.01 to 0.01) |

## Email Address, plain; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (6 pairs, 5 people) | cross (7 pairs, 7 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.01 (1.00 to 1.02) | 0.99 (0.97 to 1.01) |
| res_L13 | 0.18 (0.10 to 0.26) | 0.16 (0.07 to 0.27) |
| mlp_all | 0.57 (0.49 to 0.64) | 0.69 (0.54 to 0.82) |
| mlp_0-13 | 0.58 (0.49 to 0.64) | 0.69 (0.54 to 0.82) |
| cls_AB | 0.47 (0.32 to 0.64) | 0.43 (0.24 to 0.60) |
| cls_A | 0.47 (0.32 to 0.64) | 0.27 (0.08 to 0.47) |
| cls_B | 0.47 (0.32 to 0.64) | 0.31 (0.19 to 0.44) |
| cls_othermask | 0.47 (0.27 to 0.68) | 0.20 (0.07 to 0.33) |
| cls_web | 0.58 (0.47 to 0.72) | 0.45 (0.38 to 0.52) |
| cls_none | 0.34 (0.23 to 0.42) | 0.28 (0.14 to 0.41) |
| hold100 | 0.29 (0.17 to 0.40) | 0.14 (0.11 to 0.18) |
| rm100 | 0.06 (0.02 to 0.09) | 0.03 (-0.03 to 0.06) |
| rl100 | -0.00 (-0.01 to 0.00) | -0.00 (-0.00 to 0.00) |

## Email Address, plain; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (15 pairs, 13 people) | cross (31 pairs, 24 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.18 (0.08 to 0.29) | 0.18 (0.12 to 0.25) |
| mlp_all | 0.69 (0.62 to 0.76) | 0.71 (0.66 to 0.77) |
| mlp_0-13 | 0.69 (0.62 to 0.76) | 0.71 (0.65 to 0.77) |
| cls_AB | 0.40 (0.33 to 0.46) | 0.43 (0.35 to 0.51) |
| cls_A | 0.40 (0.33 to 0.46) | 0.30 (0.21 to 0.39) |
| cls_B | 0.40 (0.33 to 0.46) | 0.38 (0.31 to 0.45) |
| cls_othermask | 0.35 (0.28 to 0.43) | 0.25 (0.18 to 0.32) |
| cls_web | 0.50 (0.46 to 0.54) | 0.49 (0.44 to 0.53) |
| cls_none | 0.34 (0.28 to 0.42) | 0.29 (0.21 to 0.38) |
| hold100 | 0.33 (0.24 to 0.42) | 0.27 (0.20 to 0.35) |
| rm100 | 0.06 (0.01 to 0.11) | 0.06 (0.03 to 0.10) |
| rl100 | 0.01 (-0.00 to 0.02) | 0.00 (-0.00 to 0.01) |

## Email Address, plain; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (15 pairs, 13 people) | cross (31 pairs, 24 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.84 (0.73 to 0.94) | 0.86 (0.79 to 0.91) |
| mlp_all | 0.47 (0.36 to 0.58) | 0.53 (0.46 to 0.60) |
| mlp_0-13 | 0.21 (0.08 to 0.37) | 0.20 (0.12 to 0.28) |
| cls_AB | 0.23 (0.10 to 0.41) | 0.17 (0.11 to 0.23) |
| cls_A | 0.23 (0.10 to 0.41) | 0.06 (0.03 to 0.11) |
| cls_B | 0.23 (0.10 to 0.41) | 0.13 (0.07 to 0.19) |
| cls_othermask | 0.00 (-0.08 to 0.10) | 0.04 (-0.01 to 0.09) |
| cls_web | 0.06 (0.01 to 0.12) | 0.12 (0.08 to 0.17) |
| cls_none | 0.41 (0.33 to 0.50) | 0.48 (0.41 to 0.54) |
| hold100 | 0.42 (0.31 to 0.55) | 0.35 (0.30 to 0.41) |
| rm100 | 0.04 (-0.00 to 0.09) | 0.09 (0.05 to 0.14) |
| rl100 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.01) |

## Email Address, plain; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (15 pairs, 13 people) | cross (31 pairs, 24 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.01) | 0.99 (0.97 to 1.00) |
| res_L13 | 0.14 (0.08 to 0.21) | 0.12 (0.08 to 0.17) |
| mlp_all | 0.64 (0.57 to 0.72) | 0.67 (0.60 to 0.73) |
| mlp_0-13 | 0.64 (0.57 to 0.72) | 0.67 (0.60 to 0.73) |
| cls_AB | 0.44 (0.35 to 0.54) | 0.43 (0.36 to 0.49) |
| cls_A | 0.44 (0.35 to 0.54) | 0.29 (0.21 to 0.37) |
| cls_B | 0.44 (0.35 to 0.54) | 0.37 (0.30 to 0.43) |
| cls_othermask | 0.40 (0.30 to 0.51) | 0.26 (0.20 to 0.33) |
| cls_web | 0.54 (0.45 to 0.65) | 0.49 (0.44 to 0.54) |
| cls_none | 0.36 (0.28 to 0.45) | 0.31 (0.24 to 0.37) |
| hold100 | 0.25 (0.18 to 0.33) | 0.19 (0.15 to 0.23) |
| rm100 | 0.06 (0.03 to 0.09) | 0.05 (0.02 to 0.08) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (-0.00 to 0.01) |
