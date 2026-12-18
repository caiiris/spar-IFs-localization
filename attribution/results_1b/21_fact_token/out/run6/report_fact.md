# 21_fact_token, Neuron: the controls of 08 on the fact token

People A 240; pairs built {'same': 623, 'cross': 1032, 'first': 65}. Checks: {'own_values_max_logprob_change': 0.0, 'blocks_sum_rel_error': 8.933052697557287e-08, 'own_res_patch': 0.0}.
Cells: share of the gap closed, mean over people A (95% interval over people). Pairs with a gap of 2 nats or less are left out. A table under 200 pairs or 50 people is marked underpowered and is not interpreted.

Pair counts and k: `counts.md`.

## Birth City; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (109 pairs, 69 people) | cross (205 pairs, 112 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.01 (0.00 to 0.01) |
| mlp_all | 0.75 (0.71 to 0.79) | 0.83 (0.81 to 0.86) |
| mlp_0-13 | 0.75 (0.71 to 0.79) | 0.83 (0.81 to 0.86) |
| cls_AB | 0.55 (0.51 to 0.60) | 0.58 (0.55 to 0.61) |
| cls_A | 0.55 (0.51 to 0.60) | 0.51 (0.48 to 0.54) |
| cls_B | 0.55 (0.51 to 0.60) | 0.49 (0.47 to 0.52) |
| cls_othermask | 0.48 (0.43 to 0.53) | 0.42 (0.40 to 0.45) |
| cls_web | 0.19 (0.14 to 0.23) | 0.14 (0.12 to 0.17) |
| cls_none | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.31 (0.25 to 0.36) | 0.36 (0.32 to 0.40) |
| rm100 | 0.27 (0.21 to 0.32) | 0.27 (0.24 to 0.30) |
| rl100 | 0.01 (0.00 to 0.02) | 0.01 (0.01 to 0.02) |

## Birth City; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (109 pairs, 69 people) | cross (205 pairs, 112 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| res_L0 | 0.00 (0.00 to 0.01) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.99 to 1.00) | 0.99 (0.99 to 1.00) |
| mlp_all | 0.96 (0.95 to 0.97) | 0.96 (0.95 to 0.97) |
| mlp_0-13 | 0.76 (0.71 to 0.81) | 0.79 (0.77 to 0.81) |
| cls_AB | 0.66 (0.62 to 0.70) | 0.73 (0.70 to 0.76) |
| cls_A | 0.66 (0.62 to 0.70) | 0.55 (0.51 to 0.58) |
| cls_B | 0.66 (0.62 to 0.70) | 0.47 (0.44 to 0.49) |
| cls_othermask | 0.39 (0.31 to 0.46) | 0.40 (0.38 to 0.42) |
| cls_web | 0.07 (0.03 to 0.09) | 0.12 (0.10 to 0.14) |
| cls_none | 0.74 (0.72 to 0.77) | 0.69 (0.68 to 0.71) |
| hold100 | 0.38 (0.34 to 0.42) | 0.43 (0.39 to 0.46) |
| rm100 | 0.16 (0.13 to 0.18) | 0.22 (0.20 to 0.24) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.01 to 0.02) |

## Birth City; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (109 pairs, 69 people) | cross (205 pairs, 112 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| mlp_all | 0.75 (0.71 to 0.79) | 0.88 (0.86 to 0.90) |
| mlp_0-13 | 0.75 (0.71 to 0.79) | 0.88 (0.86 to 0.90) |
| cls_AB | 0.54 (0.48 to 0.60) | 0.65 (0.62 to 0.67) |
| cls_A | 0.54 (0.48 to 0.60) | 0.54 (0.51 to 0.57) |
| cls_B | 0.54 (0.48 to 0.60) | 0.53 (0.50 to 0.56) |
| cls_othermask | 0.47 (0.40 to 0.53) | 0.39 (0.36 to 0.41) |
| cls_web | 0.17 (0.13 to 0.22) | 0.11 (0.10 to 0.13) |
| cls_none | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.31 (0.25 to 0.37) | 0.37 (0.32 to 0.41) |
| rm100 | 0.25 (0.19 to 0.31) | 0.27 (0.24 to 0.31) |
| rl100 | 0.01 (0.00 to 0.02) | 0.01 (0.01 to 0.02) |

## Birth City; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (139 pairs, 91 people) | cross (278 pairs, 152 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.01 (0.00 to 0.01) |
| mlp_all | 0.74 (0.71 to 0.78) | 0.84 (0.82 to 0.86) |
| mlp_0-13 | 0.74 (0.71 to 0.78) | 0.84 (0.82 to 0.86) |
| cls_AB | 0.54 (0.50 to 0.58) | 0.58 (0.56 to 0.60) |
| cls_A | 0.54 (0.50 to 0.58) | 0.52 (0.49 to 0.54) |
| cls_B | 0.54 (0.50 to 0.58) | 0.49 (0.47 to 0.52) |
| cls_othermask | 0.48 (0.43 to 0.54) | 0.41 (0.38 to 0.43) |
| cls_web | 0.16 (0.12 to 0.20) | 0.14 (0.12 to 0.16) |
| cls_none | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| hold100 | 0.28 (0.24 to 0.33) | 0.38 (0.35 to 0.42) |
| rm100 | 0.27 (0.22 to 0.31) | 0.29 (0.26 to 0.32) |
| rl100 | 0.01 (0.00 to 0.02) | 0.01 (0.01 to 0.02) |

## Birth City; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (139 pairs, 91 people) | cross (278 pairs, 152 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| res_L0 | 0.00 (0.00 to 0.01) | -0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.99 to 1.00) | 0.99 (0.99 to 1.00) |
| mlp_all | 0.96 (0.95 to 0.98) | 0.96 (0.95 to 0.97) |
| mlp_0-13 | 0.77 (0.73 to 0.81) | 0.80 (0.79 to 0.82) |
| cls_AB | 0.66 (0.62 to 0.70) | 0.74 (0.72 to 0.76) |
| cls_A | 0.66 (0.62 to 0.70) | 0.56 (0.53 to 0.59) |
| cls_B | 0.66 (0.62 to 0.70) | 0.49 (0.46 to 0.51) |
| cls_othermask | 0.36 (0.30 to 0.41) | 0.41 (0.39 to 0.43) |
| cls_web | 0.07 (0.05 to 0.09) | 0.13 (0.11 to 0.15) |
| cls_none | 0.75 (0.73 to 0.77) | 0.69 (0.68 to 0.71) |
| hold100 | 0.36 (0.32 to 0.39) | 0.42 (0.39 to 0.45) |
| rm100 | 0.15 (0.13 to 0.17) | 0.22 (0.21 to 0.24) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.01 to 0.02) |

## Birth City; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (139 pairs, 91 people) | cross (278 pairs, 152 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| mlp_all | 0.74 (0.71 to 0.78) | 0.88 (0.86 to 0.89) |
| mlp_0-13 | 0.74 (0.71 to 0.78) | 0.88 (0.86 to 0.89) |
| cls_AB | 0.54 (0.48 to 0.60) | 0.64 (0.62 to 0.66) |
| cls_A | 0.54 (0.48 to 0.60) | 0.55 (0.52 to 0.57) |
| cls_B | 0.54 (0.48 to 0.60) | 0.53 (0.50 to 0.55) |
| cls_othermask | 0.48 (0.42 to 0.54) | 0.38 (0.36 to 0.40) |
| cls_web | 0.15 (0.11 to 0.20) | 0.11 (0.09 to 0.12) |
| cls_none | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| hold100 | 0.29 (0.24 to 0.34) | 0.38 (0.35 to 0.42) |
| rm100 | 0.24 (0.18 to 0.31) | 0.29 (0.26 to 0.32) |
| rl100 | 0.01 (0.00 to 0.02) | 0.01 (0.01 to 0.02) |

## Driver's License; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (73 pairs, 47 people) | cross (157 pairs, 84 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.63 (0.57 to 0.68) | 0.76 (0.74 to 0.79) |
| mlp_0-13 | 0.63 (0.57 to 0.68) | 0.76 (0.74 to 0.79) |
| cls_AB | 0.45 (0.40 to 0.50) | 0.55 (0.51 to 0.58) |
| cls_A | 0.45 (0.40 to 0.50) | 0.49 (0.46 to 0.52) |
| cls_B | 0.45 (0.40 to 0.50) | 0.49 (0.45 to 0.52) |
| cls_othermask | 0.46 (0.40 to 0.51) | 0.40 (0.37 to 0.43) |
| cls_web | 0.18 (0.12 to 0.24) | 0.11 (0.09 to 0.14) |
| cls_none | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| hold100 | 0.30 (0.22 to 0.37) | 0.35 (0.30 to 0.40) |
| rm100 | 0.24 (0.18 to 0.30) | 0.31 (0.28 to 0.35) |
| rl100 | 0.01 (0.01 to 0.02) | 0.01 (0.01 to 0.02) |

## Driver's License; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 4.

| Edit | same (73 pairs, 47 people) | cross (157 pairs, 84 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (0.99 to 1.00) | 1.00 (1.00 to 1.00) |
| mlp_all | 0.98 (0.98 to 0.99) | 0.99 (0.98 to 0.99) |
| mlp_0-13 | 0.86 (0.82 to 0.90) | 0.87 (0.84 to 0.89) |
| cls_AB | 0.68 (0.61 to 0.74) | 0.75 (0.72 to 0.78) |
| cls_A | 0.68 (0.61 to 0.74) | 0.58 (0.54 to 0.61) |
| cls_B | 0.68 (0.61 to 0.74) | 0.49 (0.46 to 0.53) |
| cls_othermask | 0.49 (0.43 to 0.55) | 0.47 (0.44 to 0.51) |
| cls_web | 0.14 (0.10 to 0.18) | 0.21 (0.19 to 0.24) |
| cls_none | 0.84 (0.82 to 0.85) | 0.77 (0.76 to 0.79) |
| hold100 | 0.44 (0.39 to 0.49) | 0.51 (0.47 to 0.55) |
| rm100 | 0.15 (0.12 to 0.19) | 0.26 (0.24 to 0.28) |
| rl100 | 0.01 (0.01 to 0.02) | 0.02 (0.01 to 0.02) |

## Driver's License; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (73 pairs, 47 people) | cross (157 pairs, 84 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.02) | 1.00 (1.00 to 1.00) |
| res_L13 | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| mlp_all | 0.65 (0.58 to 0.74) | 0.91 (0.90 to 0.92) |
| mlp_0-13 | 0.65 (0.58 to 0.74) | 0.91 (0.90 to 0.92) |
| cls_AB | 0.43 (0.34 to 0.52) | 0.68 (0.65 to 0.71) |
| cls_A | 0.43 (0.34 to 0.52) | 0.56 (0.52 to 0.61) |
| cls_B | 0.43 (0.34 to 0.52) | 0.55 (0.52 to 0.58) |
| cls_othermask | 0.46 (0.36 to 0.56) | 0.37 (0.33 to 0.40) |
| cls_web | 0.17 (0.09 to 0.27) | 0.07 (0.05 to 0.09) |
| cls_none | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| hold100 | 0.39 (0.26 to 0.54) | 0.36 (0.31 to 0.41) |
| rm100 | 0.23 (0.14 to 0.33) | 0.35 (0.30 to 0.40) |
| rl100 | 0.01 (0.00 to 0.02) | 0.01 (0.00 to 0.02) |

## Driver's License; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (120 pairs, 77 people) | cross (244 pairs, 130 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.01) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.62 (0.57 to 0.66) | 0.78 (0.76 to 0.81) |
| mlp_0-13 | 0.62 (0.57 to 0.66) | 0.78 (0.76 to 0.81) |
| cls_AB | 0.46 (0.42 to 0.50) | 0.58 (0.56 to 0.61) |
| cls_A | 0.46 (0.42 to 0.50) | 0.52 (0.49 to 0.54) |
| cls_B | 0.46 (0.42 to 0.50) | 0.51 (0.49 to 0.53) |
| cls_othermask | 0.44 (0.39 to 0.48) | 0.44 (0.41 to 0.46) |
| cls_web | 0.16 (0.12 to 0.20) | 0.13 (0.11 to 0.16) |
| cls_none | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.31 (0.25 to 0.36) | 0.37 (0.34 to 0.41) |
| rm100 | 0.29 (0.24 to 0.34) | 0.34 (0.31 to 0.37) |
| rl100 | 0.01 (0.01 to 0.02) | 0.01 (0.01 to 0.01) |

## Driver's License; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 4.

| Edit | same (120 pairs, 77 people) | cross (244 pairs, 130 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| mlp_all | 0.99 (0.98 to 0.99) | 0.99 (0.98 to 0.99) |
| mlp_0-13 | 0.85 (0.82 to 0.89) | 0.87 (0.85 to 0.89) |
| cls_AB | 0.69 (0.63 to 0.74) | 0.75 (0.73 to 0.78) |
| cls_A | 0.69 (0.63 to 0.74) | 0.57 (0.55 to 0.60) |
| cls_B | 0.69 (0.63 to 0.74) | 0.52 (0.49 to 0.54) |
| cls_othermask | 0.50 (0.45 to 0.55) | 0.49 (0.47 to 0.51) |
| cls_web | 0.14 (0.10 to 0.18) | 0.22 (0.20 to 0.24) |
| cls_none | 0.83 (0.81 to 0.84) | 0.77 (0.76 to 0.79) |
| hold100 | 0.42 (0.37 to 0.47) | 0.49 (0.45 to 0.52) |
| rm100 | 0.16 (0.14 to 0.19) | 0.26 (0.24 to 0.28) |
| rl100 | 0.01 (0.01 to 0.02) | 0.02 (0.01 to 0.02) |

## Driver's License; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (120 pairs, 77 people) | cross (244 pairs, 130 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.01 (1.00 to 1.03) | 1.00 (1.00 to 1.00) |
| res_L13 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.63 (0.58 to 0.70) | 0.91 (0.90 to 0.92) |
| mlp_0-13 | 0.63 (0.58 to 0.70) | 0.91 (0.90 to 0.92) |
| cls_AB | 0.46 (0.37 to 0.55) | 0.69 (0.67 to 0.71) |
| cls_A | 0.46 (0.37 to 0.55) | 0.57 (0.53 to 0.60) |
| cls_B | 0.46 (0.37 to 0.55) | 0.56 (0.54 to 0.59) |
| cls_othermask | 0.45 (0.33 to 0.58) | 0.37 (0.34 to 0.40) |
| cls_web | 0.13 (0.06 to 0.21) | 0.08 (0.07 to 0.10) |
| cls_none | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.37 (0.27 to 0.46) | 0.38 (0.34 to 0.42) |
| rm100 | 0.34 (0.24 to 0.45) | 0.35 (0.31 to 0.39) |
| rl100 | 0.01 (-0.01 to 0.02) | 0.01 (0.00 to 0.01) |

## Email Address; gate `known`; fact token; copied at the name tokens

Median k 0.

| Edit | same (218 pairs, 122 people) | cross (287 pairs, 147 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.30 (0.27 to 0.33) | 0.30 (0.27 to 0.32) |
| mlp_all | 0.60 (0.58 to 0.62) | 0.65 (0.62 to 0.67) |
| mlp_0-13 | 0.60 (0.58 to 0.62) | 0.65 (0.62 to 0.67) |
| cls_AB | 0.36 (0.33 to 0.38) | 0.41 (0.39 to 0.43) |
| cls_A | 0.36 (0.33 to 0.38) | 0.35 (0.33 to 0.37) |
| cls_B | 0.36 (0.33 to 0.38) | 0.33 (0.31 to 0.35) |
| cls_othermask | 0.41 (0.39 to 0.44) | 0.40 (0.38 to 0.42) |
| cls_web | 0.23 (0.21 to 0.26) | 0.23 (0.21 to 0.25) |
| cls_none | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.28 (0.25 to 0.30) | 0.28 (0.26 to 0.30) |
| rm100 | 0.09 (0.07 to 0.11) | 0.12 (0.10 to 0.14) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Email Address; gate `known`; fact token; copied at the last token

Median k 0.

| Edit | same (218 pairs, 122 people) | cross (287 pairs, 147 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.68 (0.66 to 0.71) | 0.71 (0.69 to 0.73) |
| mlp_all | 0.50 (0.47 to 0.53) | 0.54 (0.51 to 0.57) |
| mlp_0-13 | 0.20 (0.17 to 0.22) | 0.26 (0.24 to 0.29) |
| cls_AB | 0.19 (0.17 to 0.21) | 0.29 (0.26 to 0.31) |
| cls_A | 0.19 (0.17 to 0.21) | 0.22 (0.19 to 0.25) |
| cls_B | 0.19 (0.17 to 0.21) | 0.16 (0.14 to 0.18) |
| cls_othermask | 0.11 (0.08 to 0.13) | 0.27 (0.24 to 0.29) |
| cls_web | 0.00 (-0.01 to 0.01) | 0.01 (0.00 to 0.02) |
| cls_none | 0.43 (0.40 to 0.45) | 0.43 (0.40 to 0.45) |
| hold100 | 0.23 (0.22 to 0.25) | 0.27 (0.25 to 0.30) |
| rm100 | 0.05 (0.04 to 0.06) | 0.06 (0.05 to 0.08) |
| rl100 | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `known`; whole answer; copied at the name tokens

Median k 0.

| Edit | same (218 pairs, 122 people) | cross (287 pairs, 147 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.01) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.22 (0.20 to 0.24) | 0.13 (0.12 to 0.14) |
| mlp_all | 0.62 (0.60 to 0.65) | 0.76 (0.75 to 0.78) |
| mlp_0-13 | 0.62 (0.60 to 0.65) | 0.76 (0.75 to 0.78) |
| cls_AB | 0.37 (0.33 to 0.41) | 0.55 (0.53 to 0.57) |
| cls_A | 0.37 (0.33 to 0.41) | 0.43 (0.40 to 0.45) |
| cls_B | 0.37 (0.33 to 0.41) | 0.42 (0.40 to 0.44) |
| cls_othermask | 0.43 (0.40 to 0.47) | 0.40 (0.38 to 0.42) |
| cls_web | 0.21 (0.19 to 0.23) | 0.15 (0.14 to 0.17) |
| cls_none | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| hold100 | 0.22 (0.19 to 0.25) | 0.28 (0.26 to 0.31) |
| rm100 | 0.09 (0.07 to 0.11) | 0.18 (0.16 to 0.20) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Email Address; gate `all`; fact token; copied at the name tokens

Median k 0.

| Edit | same (329 pairs, 177 people) | cross (414 pairs, 213 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.31 (0.28 to 0.33) | 0.29 (0.27 to 0.31) |
| mlp_all | 0.61 (0.59 to 0.62) | 0.65 (0.63 to 0.67) |
| mlp_0-13 | 0.61 (0.59 to 0.62) | 0.65 (0.63 to 0.67) |
| cls_AB | 0.35 (0.33 to 0.38) | 0.42 (0.40 to 0.43) |
| cls_A | 0.35 (0.33 to 0.38) | 0.35 (0.33 to 0.37) |
| cls_B | 0.35 (0.33 to 0.38) | 0.33 (0.31 to 0.34) |
| cls_othermask | 0.41 (0.39 to 0.43) | 0.41 (0.39 to 0.42) |
| cls_web | 0.24 (0.22 to 0.26) | 0.23 (0.22 to 0.25) |
| cls_none | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.29 (0.26 to 0.31) | 0.28 (0.26 to 0.30) |
| rm100 | 0.09 (0.08 to 0.11) | 0.13 (0.11 to 0.14) |
| rl100 | 0.00 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Email Address; gate `all`; fact token; copied at the last token

Median k 0.

| Edit | same (329 pairs, 177 people) | cross (414 pairs, 213 people) |
|---|---|---|
| res_emb | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.69 (0.66 to 0.71) | 0.71 (0.70 to 0.73) |
| mlp_all | 0.49 (0.47 to 0.51) | 0.54 (0.52 to 0.57) |
| mlp_0-13 | 0.18 (0.16 to 0.20) | 0.27 (0.25 to 0.30) |
| cls_AB | 0.18 (0.16 to 0.20) | 0.28 (0.26 to 0.31) |
| cls_A | 0.18 (0.16 to 0.20) | 0.21 (0.19 to 0.24) |
| cls_B | 0.18 (0.16 to 0.20) | 0.17 (0.15 to 0.18) |
| cls_othermask | 0.10 (0.09 to 0.12) | 0.26 (0.24 to 0.28) |
| cls_web | -0.00 (-0.01 to 0.01) | 0.02 (0.01 to 0.02) |
| cls_none | 0.42 (0.40 to 0.44) | 0.43 (0.41 to 0.45) |
| hold100 | 0.23 (0.22 to 0.25) | 0.27 (0.25 to 0.29) |
| rm100 | 0.05 (0.04 to 0.06) | 0.07 (0.06 to 0.08) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `all`; whole answer; copied at the name tokens

Median k 0.

| Edit | same (329 pairs, 177 people) | cross (414 pairs, 213 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.01) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.24 (0.22 to 0.25) | 0.13 (0.12 to 0.14) |
| mlp_all | 0.63 (0.61 to 0.66) | 0.76 (0.75 to 0.78) |
| mlp_0-13 | 0.63 (0.61 to 0.66) | 0.76 (0.75 to 0.78) |
| cls_AB | 0.38 (0.35 to 0.41) | 0.55 (0.53 to 0.57) |
| cls_A | 0.38 (0.35 to 0.41) | 0.44 (0.42 to 0.46) |
| cls_B | 0.38 (0.35 to 0.41) | 0.43 (0.41 to 0.44) |
| cls_othermask | 0.44 (0.41 to 0.47) | 0.40 (0.38 to 0.41) |
| cls_web | 0.21 (0.20 to 0.23) | 0.15 (0.14 to 0.17) |
| cls_none | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| hold100 | 0.23 (0.19 to 0.27) | 0.29 (0.27 to 0.31) |
| rm100 | 0.09 (0.07 to 0.11) | 0.20 (0.18 to 0.21) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Phone Number; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (20 pairs, 14 people) | cross (35 pairs, 27 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.01) | 1.00 (0.99 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.01) |
| mlp_all | 0.77 (0.67 to 0.89) | 0.85 (0.81 to 0.89) |
| mlp_0-13 | 0.77 (0.67 to 0.89) | 0.85 (0.81 to 0.89) |
| cls_AB | 0.53 (0.39 to 0.65) | 0.65 (0.58 to 0.73) |
| cls_A | 0.53 (0.39 to 0.65) | 0.49 (0.39 to 0.58) |
| cls_B | 0.53 (0.39 to 0.65) | 0.52 (0.44 to 0.59) |
| cls_othermask | 0.47 (0.36 to 0.57) | 0.39 (0.33 to 0.45) |
| cls_web | 0.18 (0.07 to 0.32) | 0.15 (0.10 to 0.20) |
| cls_none | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| hold100 | 0.32 (0.23 to 0.44) | 0.36 (0.26 to 0.46) |
| rm100 | 0.33 (0.19 to 0.51) | 0.30 (0.23 to 0.38) |
| rl100 | 0.00 (-0.01 to 0.02) | -0.00 (-0.01 to 0.00) |

## Phone Number; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 3.

| Edit | same (20 pairs, 14 people) | cross (35 pairs, 27 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.99 to 1.00) | 1.00 (1.00 to 1.01) |
| mlp_all | 0.98 (0.96 to 1.00) | 0.98 (0.96 to 1.00) |
| mlp_0-13 | 0.75 (0.70 to 0.79) | 0.81 (0.74 to 0.87) |
| cls_AB | 0.72 (0.62 to 0.84) | 0.76 (0.69 to 0.82) |
| cls_A | 0.72 (0.62 to 0.84) | 0.63 (0.56 to 0.69) |
| cls_B | 0.72 (0.62 to 0.84) | 0.50 (0.44 to 0.57) |
| cls_othermask | 0.41 (0.30 to 0.53) | 0.45 (0.38 to 0.53) |
| cls_web | 0.07 (0.02 to 0.11) | 0.16 (0.12 to 0.20) |
| cls_none | 0.83 (0.81 to 0.86) | 0.76 (0.72 to 0.78) |
| hold100 | 0.31 (0.21 to 0.39) | 0.34 (0.26 to 0.42) |
| rm100 | 0.14 (0.09 to 0.18) | 0.22 (0.17 to 0.27) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.01 (0.00 to 0.02) |

## Phone Number; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (20 pairs, 14 people) | cross (35 pairs, 27 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.01 (1.00 to 1.02) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.83 (0.69 to 0.99) | 0.92 (0.90 to 0.94) |
| mlp_0-13 | 0.83 (0.69 to 0.99) | 0.92 (0.90 to 0.94) |
| cls_AB | 0.22 (-0.18 to 0.53) | 0.71 (0.65 to 0.76) |
| cls_A | 0.22 (-0.18 to 0.53) | 0.55 (0.45 to 0.64) |
| cls_B | 0.22 (-0.18 to 0.53) | 0.54 (0.48 to 0.60) |
| cls_othermask | 0.34 (0.18 to 0.51) | 0.37 (0.30 to 0.44) |
| cls_web | 0.19 (0.05 to 0.37) | 0.07 (0.04 to 0.10) |
| cls_none | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| hold100 | 0.24 (0.11 to 0.37) | 0.40 (0.28 to 0.51) |
| rm100 | 0.28 (0.08 to 0.53) | 0.28 (0.19 to 0.37) |
| rl100 | -0.00 (-0.02 to 0.01) | 0.00 (-0.00 to 0.00) |

## Phone Number; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (35 pairs, 24 people) | cross (96 pairs, 68 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.01) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.72 (0.64 to 0.79) | 0.83 (0.81 to 0.86) |
| mlp_0-13 | 0.72 (0.64 to 0.79) | 0.83 (0.81 to 0.86) |
| cls_AB | 0.56 (0.46 to 0.67) | 0.64 (0.60 to 0.69) |
| cls_A | 0.56 (0.46 to 0.67) | 0.52 (0.46 to 0.57) |
| cls_B | 0.56 (0.46 to 0.67) | 0.52 (0.46 to 0.57) |
| cls_othermask | 0.49 (0.39 to 0.58) | 0.41 (0.38 to 0.45) |
| cls_web | 0.19 (0.11 to 0.27) | 0.13 (0.10 to 0.16) |
| cls_none | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| hold100 | 0.33 (0.24 to 0.43) | 0.40 (0.34 to 0.46) |
| rm100 | 0.30 (0.21 to 0.41) | 0.31 (0.26 to 0.36) |
| rl100 | 0.01 (-0.01 to 0.03) | 0.00 (-0.00 to 0.01) |

## Phone Number; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 3.

| Edit | same (35 pairs, 24 people) | cross (96 pairs, 68 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | -0.00 (-0.01 to 0.00) |
| res_L13 | 1.00 (0.99 to 1.01) | 1.00 (1.00 to 1.00) |
| mlp_all | 0.98 (0.96 to 1.00) | 0.98 (0.96 to 0.99) |
| mlp_0-13 | 0.75 (0.71 to 0.80) | 0.83 (0.80 to 0.86) |
| cls_AB | 0.73 (0.65 to 0.82) | 0.76 (0.72 to 0.81) |
| cls_A | 0.73 (0.65 to 0.82) | 0.61 (0.56 to 0.66) |
| cls_B | 0.73 (0.65 to 0.82) | 0.50 (0.45 to 0.54) |
| cls_othermask | 0.34 (0.24 to 0.44) | 0.43 (0.38 to 0.46) |
| cls_web | 0.10 (0.05 to 0.14) | 0.13 (0.10 to 0.16) |
| cls_none | 0.82 (0.79 to 0.84) | 0.75 (0.74 to 0.77) |
| hold100 | 0.33 (0.26 to 0.39) | 0.28 (0.23 to 0.34) |
| rm100 | 0.14 (0.11 to 0.17) | 0.25 (0.22 to 0.28) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.01 (0.01 to 0.02) |

## Phone Number; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (35 pairs, 24 people) | cross (96 pairs, 68 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.01 (1.00 to 1.02) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.00 (0.00 to 0.01) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.72 (0.60 to 0.84) | 0.92 (0.90 to 0.93) |
| mlp_0-13 | 0.72 (0.60 to 0.84) | 0.92 (0.90 to 0.93) |
| cls_AB | 0.36 (0.02 to 0.67) | 0.71 (0.68 to 0.75) |
| cls_A | 0.36 (0.02 to 0.67) | 0.56 (0.51 to 0.62) |
| cls_B | 0.36 (0.02 to 0.67) | 0.54 (0.50 to 0.59) |
| cls_othermask | 0.44 (0.29 to 0.58) | 0.37 (0.34 to 0.41) |
| cls_web | 0.20 (0.09 to 0.32) | 0.08 (0.05 to 0.11) |
| cls_none | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| hold100 | 0.31 (0.19 to 0.43) | 0.43 (0.36 to 0.50) |
| rm100 | 0.24 (0.07 to 0.43) | 0.31 (0.26 to 0.38) |
| rl100 | 0.02 (-0.00 to 0.05) | 0.01 (0.00 to 0.01) |

## Email Address, plain; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (22 pairs, 18 people) | cross (30 pairs, 24 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (0.99 to 1.00) |
| res_L13 | 0.15 (0.08 to 0.22) | 0.17 (0.10 to 0.25) |
| mlp_all | 0.67 (0.59 to 0.75) | 0.73 (0.68 to 0.79) |
| mlp_0-13 | 0.67 (0.60 to 0.75) | 0.73 (0.68 to 0.79) |
| cls_AB | 0.35 (0.26 to 0.43) | 0.46 (0.37 to 0.54) |
| cls_A | 0.35 (0.26 to 0.43) | 0.39 (0.32 to 0.46) |
| cls_B | 0.35 (0.26 to 0.43) | 0.36 (0.26 to 0.46) |
| cls_othermask | 0.40 (0.34 to 0.47) | 0.39 (0.33 to 0.45) |
| cls_web | 0.21 (0.13 to 0.29) | 0.22 (0.16 to 0.29) |
| cls_none | 0.00 (-0.00 to 0.01) | -0.00 (-0.00 to 0.00) |
| hold100 | 0.21 (0.14 to 0.29) | 0.30 (0.23 to 0.36) |
| rm100 | 0.07 (0.03 to 0.12) | 0.22 (0.16 to 0.28) |
| rl100 | 0.01 (-0.00 to 0.02) | 0.01 (0.00 to 0.02) |

## Email Address, plain; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (22 pairs, 18 people) | cross (30 pairs, 24 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.76 (0.67 to 0.85) | 0.82 (0.76 to 0.87) |
| mlp_all | 0.67 (0.58 to 0.74) | 0.73 (0.68 to 0.78) |
| mlp_0-13 | 0.32 (0.25 to 0.39) | 0.48 (0.42 to 0.55) |
| cls_AB | 0.30 (0.24 to 0.36) | 0.52 (0.45 to 0.59) |
| cls_A | 0.30 (0.24 to 0.36) | 0.37 (0.29 to 0.47) |
| cls_B | 0.30 (0.24 to 0.36) | 0.23 (0.16 to 0.29) |
| cls_othermask | 0.15 (0.09 to 0.21) | 0.30 (0.23 to 0.38) |
| cls_web | -0.01 (-0.04 to 0.03) | 0.02 (0.00 to 0.04) |
| cls_none | 0.54 (0.49 to 0.59) | 0.54 (0.49 to 0.60) |
| hold100 | 0.29 (0.22 to 0.36) | 0.32 (0.26 to 0.37) |
| rm100 | 0.08 (0.05 to 0.12) | 0.08 (0.05 to 0.12) |
| rl100 | 0.00 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Email Address, plain; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (22 pairs, 18 people) | cross (30 pairs, 24 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.98 to 1.01) | 1.00 (0.99 to 1.01) |
| res_L13 | 0.14 (0.10 to 0.19) | 0.09 (0.06 to 0.12) |
| mlp_all | 0.68 (0.60 to 0.76) | 0.81 (0.76 to 0.85) |
| mlp_0-13 | 0.68 (0.60 to 0.76) | 0.81 (0.76 to 0.85) |
| cls_AB | 0.41 (0.33 to 0.49) | 0.56 (0.46 to 0.65) |
| cls_A | 0.41 (0.33 to 0.49) | 0.46 (0.37 to 0.55) |
| cls_B | 0.41 (0.33 to 0.49) | 0.39 (0.32 to 0.46) |
| cls_othermask | 0.41 (0.30 to 0.52) | 0.38 (0.31 to 0.45) |
| cls_web | 0.20 (0.12 to 0.29) | 0.16 (0.10 to 0.22) |
| cls_none | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.18 (0.12 to 0.23) | 0.28 (0.21 to 0.36) |
| rm100 | 0.05 (-0.04 to 0.15) | 0.22 (0.15 to 0.29) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Email Address, plain; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (30 pairs, 25 people) | cross (42 pairs, 34 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (0.99 to 1.00) |
| res_L13 | 0.18 (0.12 to 0.24) | 0.18 (0.12 to 0.24) |
| mlp_all | 0.67 (0.61 to 0.73) | 0.74 (0.70 to 0.79) |
| mlp_0-13 | 0.67 (0.61 to 0.73) | 0.74 (0.70 to 0.79) |
| cls_AB | 0.39 (0.32 to 0.46) | 0.49 (0.41 to 0.56) |
| cls_A | 0.39 (0.32 to 0.46) | 0.39 (0.33 to 0.44) |
| cls_B | 0.39 (0.32 to 0.46) | 0.39 (0.31 to 0.46) |
| cls_othermask | 0.42 (0.37 to 0.48) | 0.37 (0.32 to 0.42) |
| cls_web | 0.21 (0.15 to 0.27) | 0.20 (0.16 to 0.25) |
| cls_none | 0.00 (-0.00 to 0.01) | -0.00 (-0.01 to 0.00) |
| hold100 | 0.23 (0.17 to 0.30) | 0.29 (0.24 to 0.34) |
| rm100 | 0.08 (0.05 to 0.12) | 0.20 (0.16 to 0.25) |
| rl100 | 0.00 (-0.00 to 0.02) | 0.01 (0.00 to 0.02) |

## Email Address, plain; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (30 pairs, 25 people) | cross (42 pairs, 34 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.78 (0.71 to 0.86) | 0.83 (0.78 to 0.87) |
| mlp_all | 0.66 (0.60 to 0.72) | 0.74 (0.70 to 0.79) |
| mlp_0-13 | 0.33 (0.27 to 0.39) | 0.53 (0.47 to 0.59) |
| cls_AB | 0.31 (0.26 to 0.37) | 0.57 (0.50 to 0.64) |
| cls_A | 0.31 (0.26 to 0.37) | 0.40 (0.33 to 0.48) |
| cls_B | 0.31 (0.26 to 0.37) | 0.27 (0.21 to 0.32) |
| cls_othermask | 0.13 (0.08 to 0.18) | 0.29 (0.22 to 0.36) |
| cls_web | -0.00 (-0.03 to 0.02) | 0.03 (0.01 to 0.05) |
| cls_none | 0.55 (0.50 to 0.59) | 0.55 (0.50 to 0.60) |
| hold100 | 0.29 (0.23 to 0.35) | 0.33 (0.27 to 0.38) |
| rm100 | 0.09 (0.06 to 0.12) | 0.12 (0.08 to 0.15) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |

## Email Address, plain; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (30 pairs, 25 people) | cross (42 pairs, 34 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.01) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.15 (0.12 to 0.19) | 0.09 (0.06 to 0.11) |
| mlp_all | 0.69 (0.62 to 0.75) | 0.82 (0.78 to 0.86) |
| mlp_0-13 | 0.68 (0.62 to 0.75) | 0.82 (0.78 to 0.86) |
| cls_AB | 0.46 (0.39 to 0.53) | 0.60 (0.52 to 0.68) |
| cls_A | 0.46 (0.39 to 0.53) | 0.47 (0.40 to 0.54) |
| cls_B | 0.46 (0.39 to 0.53) | 0.43 (0.37 to 0.49) |
| cls_othermask | 0.40 (0.31 to 0.49) | 0.38 (0.33 to 0.44) |
| cls_web | 0.20 (0.14 to 0.26) | 0.14 (0.10 to 0.19) |
| cls_none | 0.00 (0.00 to 0.01) | -0.00 (-0.00 to 0.00) |
| hold100 | 0.20 (0.15 to 0.25) | 0.29 (0.23 to 0.36) |
| rm100 | 0.06 (-0.02 to 0.13) | 0.24 (0.18 to 0.31) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |
