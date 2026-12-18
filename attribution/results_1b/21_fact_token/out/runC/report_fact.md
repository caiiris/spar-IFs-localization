# 21_fact_token, Layer-3: the controls of 08 on the fact token

People A 240; pairs built {'same': 666, 'cross': 879, 'first': 42}. Checks: {'own_values_max_logprob_change': 0.0, 'blocks_sum_rel_error': 8.613893953679508e-08, 'own_res_patch': 0.0}.
Cells: share of the gap closed, mean over people A (95% interval over people). Pairs with a gap of 2 nats or less are left out. A table under 200 pairs or 50 people is marked underpowered and is not interpreted.

Pair counts and k: `counts.md`.

## Birth City; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (113 pairs, 69 people) | cross (150 pairs, 88 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.01 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| mlp_all | 0.68 (0.64 to 0.71) | 0.68 (0.65 to 0.72) |
| mlp_0-13 | 0.68 (0.64 to 0.71) | 0.68 (0.65 to 0.72) |
| cls_AB | 0.56 (0.52 to 0.60) | 0.60 (0.56 to 0.64) |
| cls_A | 0.56 (0.52 to 0.60) | 0.43 (0.39 to 0.47) |
| cls_B | 0.56 (0.52 to 0.60) | 0.46 (0.43 to 0.50) |
| cls_othermask | 0.44 (0.40 to 0.48) | 0.33 (0.29 to 0.36) |
| cls_web | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to -0.00) |
| cls_none | 0.46 (0.42 to 0.50) | 0.44 (0.40 to 0.49) |
| hold100 | 0.19 (0.16 to 0.21) | 0.17 (0.14 to 0.20) |
| rm100 | 0.07 (0.06 to 0.10) | 0.07 (0.05 to 0.08) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Birth City; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (113 pairs, 69 people) | cross (150 pairs, 88 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to -0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to -0.00) |
| res_L13 | 0.99 (0.99 to 1.00) | 1.00 (1.00 to 1.01) |
| mlp_all | 0.95 (0.93 to 0.96) | 0.94 (0.92 to 0.97) |
| mlp_0-13 | 0.80 (0.76 to 0.83) | 0.80 (0.76 to 0.84) |
| cls_AB | 0.74 (0.69 to 0.78) | 0.77 (0.73 to 0.82) |
| cls_A | 0.74 (0.69 to 0.78) | 0.56 (0.51 to 0.61) |
| cls_B | 0.74 (0.69 to 0.78) | 0.57 (0.54 to 0.61) |
| cls_othermask | 0.51 (0.46 to 0.55) | 0.32 (0.27 to 0.36) |
| cls_web | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to -0.00) |
| cls_none | 0.66 (0.63 to 0.68) | 0.67 (0.66 to 0.69) |
| hold100 | 0.30 (0.27 to 0.32) | 0.31 (0.28 to 0.35) |
| rm100 | 0.08 (0.07 to 0.10) | 0.08 (0.07 to 0.10) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Birth City; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (113 pairs, 69 people) | cross (150 pairs, 88 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (0.99 to 1.00) |
| res_L13 | 0.01 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| mlp_all | 0.68 (0.64 to 0.71) | 0.68 (0.65 to 0.72) |
| mlp_0-13 | 0.68 (0.64 to 0.71) | 0.68 (0.65 to 0.72) |
| cls_AB | 0.55 (0.51 to 0.59) | 0.60 (0.56 to 0.63) |
| cls_A | 0.55 (0.51 to 0.59) | 0.42 (0.39 to 0.46) |
| cls_B | 0.55 (0.51 to 0.59) | 0.44 (0.41 to 0.47) |
| cls_othermask | 0.43 (0.39 to 0.47) | 0.31 (0.28 to 0.34) |
| cls_web | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| cls_none | 0.46 (0.42 to 0.50) | 0.44 (0.39 to 0.48) |
| hold100 | 0.18 (0.16 to 0.21) | 0.17 (0.14 to 0.20) |
| rm100 | 0.07 (0.06 to 0.09) | 0.06 (0.05 to 0.08) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Birth City; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (145 pairs, 91 people) | cross (218 pairs, 131 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |
| mlp_all | 0.68 (0.65 to 0.72) | 0.68 (0.64 to 0.71) |
| mlp_0-13 | 0.68 (0.65 to 0.72) | 0.68 (0.64 to 0.71) |
| cls_AB | 0.57 (0.53 to 0.61) | 0.60 (0.57 to 0.63) |
| cls_A | 0.57 (0.53 to 0.61) | 0.42 (0.39 to 0.46) |
| cls_B | 0.57 (0.53 to 0.61) | 0.45 (0.42 to 0.48) |
| cls_othermask | 0.44 (0.41 to 0.48) | 0.31 (0.29 to 0.34) |
| cls_web | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to -0.00) |
| cls_none | 0.47 (0.43 to 0.51) | 0.41 (0.38 to 0.45) |
| hold100 | 0.19 (0.17 to 0.22) | 0.15 (0.13 to 0.18) |
| rm100 | 0.07 (0.06 to 0.09) | 0.06 (0.05 to 0.07) |
| rl100 | 0.01 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |

## Birth City; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (145 pairs, 91 people) | cross (218 pairs, 131 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to -0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.99 to 1.00) | 1.00 (0.99 to 1.00) |
| mlp_all | 0.94 (0.93 to 0.96) | 0.95 (0.93 to 0.97) |
| mlp_0-13 | 0.78 (0.75 to 0.81) | 0.81 (0.78 to 0.84) |
| cls_AB | 0.68 (0.63 to 0.73) | 0.77 (0.74 to 0.81) |
| cls_A | 0.68 (0.63 to 0.73) | 0.55 (0.50 to 0.59) |
| cls_B | 0.68 (0.63 to 0.73) | 0.57 (0.53 to 0.60) |
| cls_othermask | 0.53 (0.50 to 0.57) | 0.36 (0.32 to 0.39) |
| cls_web | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to -0.00) |
| cls_none | 0.66 (0.64 to 0.68) | 0.65 (0.64 to 0.67) |
| hold100 | 0.30 (0.27 to 0.33) | 0.27 (0.24 to 0.31) |
| rm100 | 0.08 (0.06 to 0.09) | 0.08 (0.06 to 0.09) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Birth City; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (145 pairs, 91 people) | cross (218 pairs, 131 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |
| mlp_all | 0.68 (0.65 to 0.71) | 0.67 (0.64 to 0.71) |
| mlp_0-13 | 0.68 (0.65 to 0.71) | 0.67 (0.64 to 0.71) |
| cls_AB | 0.54 (0.51 to 0.58) | 0.59 (0.56 to 0.62) |
| cls_A | 0.54 (0.51 to 0.58) | 0.42 (0.38 to 0.45) |
| cls_B | 0.54 (0.51 to 0.58) | 0.43 (0.40 to 0.46) |
| cls_othermask | 0.42 (0.39 to 0.46) | 0.30 (0.27 to 0.33) |
| cls_web | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| cls_none | 0.46 (0.43 to 0.50) | 0.41 (0.37 to 0.44) |
| hold100 | 0.19 (0.16 to 0.22) | 0.15 (0.13 to 0.18) |
| rm100 | 0.07 (0.05 to 0.09) | 0.06 (0.05 to 0.07) |
| rl100 | 0.01 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |

## Driver's License; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (106 pairs, 71 people) | cross (164 pairs, 96 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | -0.00 (-0.00 to -0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.64 (0.59 to 0.68) | 0.68 (0.64 to 0.71) |
| mlp_0-13 | 0.64 (0.59 to 0.68) | 0.68 (0.64 to 0.71) |
| cls_AB | 0.52 (0.48 to 0.57) | 0.59 (0.56 to 0.63) |
| cls_A | 0.52 (0.48 to 0.57) | 0.43 (0.38 to 0.47) |
| cls_B | 0.52 (0.48 to 0.57) | 0.43 (0.39 to 0.46) |
| cls_othermask | 0.44 (0.41 to 0.48) | 0.29 (0.26 to 0.32) |
| cls_web | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.49 (0.44 to 0.53) | 0.49 (0.45 to 0.52) |
| hold100 | 0.18 (0.15 to 0.22) | 0.20 (0.17 to 0.22) |
| rm100 | 0.07 (0.05 to 0.08) | 0.09 (0.08 to 0.11) |
| rl100 | 0.01 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |

## Driver's License; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 4.

| Edit | same (106 pairs, 71 people) | cross (164 pairs, 96 people) |
|---|---|---|
| res_emb | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| mlp_all | 0.97 (0.96 to 0.98) | 0.97 (0.96 to 0.98) |
| mlp_0-13 | 0.89 (0.87 to 0.92) | 0.88 (0.86 to 0.90) |
| cls_AB | 0.77 (0.72 to 0.82) | 0.84 (0.81 to 0.87) |
| cls_A | 0.77 (0.72 to 0.82) | 0.66 (0.61 to 0.70) |
| cls_B | 0.77 (0.72 to 0.82) | 0.61 (0.56 to 0.65) |
| cls_othermask | 0.70 (0.66 to 0.74) | 0.52 (0.48 to 0.55) |
| cls_web | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.79 (0.77 to 0.81) | 0.77 (0.75 to 0.79) |
| hold100 | 0.48 (0.44 to 0.52) | 0.43 (0.39 to 0.47) |
| rm100 | 0.10 (0.08 to 0.12) | 0.11 (0.09 to 0.12) |
| rl100 | 0.01 (0.01 to 0.01) | 0.01 (0.01 to 0.01) |

## Driver's License; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (106 pairs, 71 people) | cross (164 pairs, 96 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | -0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| mlp_all | 0.64 (0.59 to 0.68) | 0.68 (0.64 to 0.71) |
| mlp_0-13 | 0.64 (0.59 to 0.68) | 0.68 (0.64 to 0.71) |
| cls_AB | 0.52 (0.48 to 0.57) | 0.59 (0.56 to 0.62) |
| cls_A | 0.52 (0.48 to 0.57) | 0.42 (0.38 to 0.46) |
| cls_B | 0.52 (0.48 to 0.57) | 0.42 (0.39 to 0.46) |
| cls_othermask | 0.44 (0.40 to 0.47) | 0.29 (0.26 to 0.31) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.49 (0.44 to 0.53) | 0.49 (0.45 to 0.52) |
| hold100 | 0.18 (0.15 to 0.22) | 0.20 (0.17 to 0.22) |
| rm100 | 0.06 (0.05 to 0.08) | 0.09 (0.07 to 0.11) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |

## Driver's License; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (131 pairs, 85 people) | cross (197 pairs, 112 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.64 (0.60 to 0.68) | 0.68 (0.65 to 0.71) |
| mlp_0-13 | 0.64 (0.60 to 0.68) | 0.68 (0.65 to 0.71) |
| cls_AB | 0.54 (0.50 to 0.58) | 0.57 (0.54 to 0.61) |
| cls_A | 0.54 (0.50 to 0.58) | 0.42 (0.38 to 0.46) |
| cls_B | 0.54 (0.50 to 0.58) | 0.41 (0.38 to 0.44) |
| cls_othermask | 0.43 (0.40 to 0.47) | 0.30 (0.27 to 0.32) |
| cls_web | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.49 (0.45 to 0.53) | 0.48 (0.45 to 0.51) |
| hold100 | 0.20 (0.17 to 0.23) | 0.20 (0.17 to 0.22) |
| rm100 | 0.07 (0.05 to 0.09) | 0.08 (0.07 to 0.10) |
| rl100 | 0.01 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |

## Driver's License; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 4.

| Edit | same (131 pairs, 85 people) | cross (197 pairs, 112 people) |
|---|---|---|
| res_emb | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| mlp_all | 0.98 (0.97 to 0.98) | 0.98 (0.97 to 0.98) |
| mlp_0-13 | 0.88 (0.86 to 0.91) | 0.88 (0.86 to 0.90) |
| cls_AB | 0.77 (0.72 to 0.81) | 0.83 (0.81 to 0.86) |
| cls_A | 0.77 (0.72 to 0.81) | 0.66 (0.63 to 0.70) |
| cls_B | 0.77 (0.72 to 0.81) | 0.61 (0.57 to 0.65) |
| cls_othermask | 0.69 (0.65 to 0.73) | 0.52 (0.49 to 0.56) |
| cls_web | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.79 (0.77 to 0.81) | 0.77 (0.75 to 0.78) |
| hold100 | 0.47 (0.43 to 0.51) | 0.42 (0.38 to 0.46) |
| rm100 | 0.10 (0.08 to 0.11) | 0.11 (0.09 to 0.12) |
| rl100 | 0.01 (0.01 to 0.01) | 0.01 (0.01 to 0.01) |

## Driver's License; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 4.

| Edit | same (131 pairs, 85 people) | cross (197 pairs, 112 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (0.99 to 1.00) |
| res_L13 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.64 (0.60 to 0.67) | 0.68 (0.65 to 0.71) |
| mlp_0-13 | 0.64 (0.60 to 0.67) | 0.68 (0.65 to 0.71) |
| cls_AB | 0.53 (0.49 to 0.57) | 0.58 (0.55 to 0.61) |
| cls_A | 0.53 (0.49 to 0.57) | 0.41 (0.38 to 0.45) |
| cls_B | 0.53 (0.49 to 0.57) | 0.41 (0.38 to 0.44) |
| cls_othermask | 0.43 (0.39 to 0.46) | 0.29 (0.27 to 0.32) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| cls_none | 0.49 (0.45 to 0.52) | 0.49 (0.46 to 0.51) |
| hold100 | 0.20 (0.17 to 0.23) | 0.20 (0.17 to 0.22) |
| rm100 | 0.07 (0.05 to 0.09) | 0.08 (0.07 to 0.10) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |

## Email Address; gate `known`; fact token; copied at the name tokens

Median k 0.

| Edit | same (300 pairs, 166 people) | cross (344 pairs, 182 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.25 (0.23 to 0.27) | 0.21 (0.20 to 0.23) |
| mlp_all | 0.66 (0.64 to 0.68) | 0.68 (0.66 to 0.69) |
| mlp_0-13 | 0.66 (0.64 to 0.68) | 0.68 (0.66 to 0.69) |
| cls_AB | 0.33 (0.30 to 0.35) | 0.47 (0.45 to 0.49) |
| cls_A | 0.33 (0.30 to 0.35) | 0.28 (0.26 to 0.30) |
| cls_B | 0.33 (0.30 to 0.35) | 0.31 (0.29 to 0.34) |
| cls_othermask | 0.45 (0.42 to 0.47) | 0.27 (0.25 to 0.29) |
| cls_web | 0.00 (0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| cls_none | 0.24 (0.22 to 0.26) | 0.25 (0.23 to 0.26) |
| hold100 | 0.21 (0.19 to 0.23) | 0.20 (0.18 to 0.22) |
| rm100 | 0.04 (0.03 to 0.05) | 0.05 (0.04 to 0.05) |
| rl100 | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `known`; fact token; copied at the last token

Median k 0.

| Edit | same (300 pairs, 166 people) | cross (344 pairs, 182 people) |
|---|---|---|
| res_emb | 0.00 (0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.76 (0.74 to 0.78) | 0.78 (0.76 to 0.80) |
| mlp_all | 0.46 (0.42 to 0.49) | 0.48 (0.46 to 0.50) |
| mlp_0-13 | 0.19 (0.16 to 0.21) | 0.20 (0.18 to 0.23) |
| cls_AB | 0.16 (0.14 to 0.19) | 0.19 (0.17 to 0.22) |
| cls_A | 0.16 (0.14 to 0.19) | 0.12 (0.10 to 0.14) |
| cls_B | 0.16 (0.14 to 0.19) | 0.11 (0.10 to 0.13) |
| cls_othermask | 0.09 (0.07 to 0.11) | 0.07 (0.05 to 0.08) |
| cls_web | 0.00 (0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| cls_none | 0.39 (0.37 to 0.41) | 0.42 (0.39 to 0.44) |
| hold100 | 0.27 (0.26 to 0.29) | 0.28 (0.26 to 0.30) |
| rm100 | 0.02 (0.01 to 0.03) | 0.03 (0.02 to 0.04) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `known`; whole answer; copied at the name tokens

Median k 0.

| Edit | same (300 pairs, 166 people) | cross (344 pairs, 182 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.18 (0.17 to 0.20) | 0.16 (0.15 to 0.18) |
| mlp_all | 0.64 (0.62 to 0.65) | 0.65 (0.63 to 0.66) |
| mlp_0-13 | 0.64 (0.62 to 0.65) | 0.65 (0.63 to 0.66) |
| cls_AB | 0.35 (0.33 to 0.38) | 0.47 (0.45 to 0.48) |
| cls_A | 0.35 (0.33 to 0.38) | 0.29 (0.27 to 0.30) |
| cls_B | 0.35 (0.33 to 0.38) | 0.31 (0.29 to 0.32) |
| cls_othermask | 0.39 (0.37 to 0.42) | 0.23 (0.22 to 0.25) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| cls_none | 0.26 (0.24 to 0.28) | 0.26 (0.25 to 0.28) |
| hold100 | 0.17 (0.16 to 0.19) | 0.16 (0.15 to 0.17) |
| rm100 | 0.04 (0.03 to 0.04) | 0.04 (0.04 to 0.05) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `all`; fact token; copied at the name tokens

Median k 0.

| Edit | same (336 pairs, 187 people) | cross (392 pairs, 208 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.24 (0.22 to 0.26) | 0.21 (0.19 to 0.23) |
| mlp_all | 0.66 (0.64 to 0.68) | 0.67 (0.65 to 0.69) |
| mlp_0-13 | 0.66 (0.64 to 0.68) | 0.67 (0.65 to 0.68) |
| cls_AB | 0.33 (0.31 to 0.36) | 0.48 (0.46 to 0.50) |
| cls_A | 0.33 (0.31 to 0.36) | 0.29 (0.27 to 0.31) |
| cls_B | 0.33 (0.31 to 0.36) | 0.31 (0.29 to 0.33) |
| cls_othermask | 0.44 (0.42 to 0.46) | 0.27 (0.25 to 0.29) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.24 (0.22 to 0.26) | 0.25 (0.23 to 0.26) |
| hold100 | 0.20 (0.18 to 0.22) | 0.19 (0.18 to 0.21) |
| rm100 | 0.04 (0.04 to 0.05) | 0.04 (0.04 to 0.05) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `all`; fact token; copied at the last token

Median k 0.

| Edit | same (336 pairs, 187 people) | cross (392 pairs, 208 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.77 (0.75 to 0.79) | 0.78 (0.77 to 0.80) |
| mlp_all | 0.48 (0.45 to 0.51) | 0.49 (0.47 to 0.51) |
| mlp_0-13 | 0.21 (0.18 to 0.24) | 0.22 (0.19 to 0.24) |
| cls_AB | 0.18 (0.16 to 0.21) | 0.20 (0.18 to 0.22) |
| cls_A | 0.18 (0.16 to 0.21) | 0.14 (0.12 to 0.16) |
| cls_B | 0.18 (0.16 to 0.21) | 0.12 (0.10 to 0.13) |
| cls_othermask | 0.11 (0.08 to 0.13) | 0.07 (0.06 to 0.09) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.41 (0.38 to 0.43) | 0.42 (0.40 to 0.44) |
| hold100 | 0.28 (0.26 to 0.29) | 0.28 (0.26 to 0.30) |
| rm100 | 0.02 (0.01 to 0.03) | 0.03 (0.02 to 0.04) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `all`; whole answer; copied at the name tokens

Median k 0.

| Edit | same (336 pairs, 187 people) | cross (392 pairs, 208 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.18 (0.16 to 0.19) | 0.16 (0.15 to 0.17) |
| mlp_all | 0.64 (0.63 to 0.66) | 0.64 (0.63 to 0.66) |
| mlp_0-13 | 0.64 (0.63 to 0.66) | 0.64 (0.63 to 0.66) |
| cls_AB | 0.36 (0.34 to 0.38) | 0.47 (0.45 to 0.48) |
| cls_A | 0.36 (0.34 to 0.38) | 0.29 (0.27 to 0.31) |
| cls_B | 0.36 (0.34 to 0.38) | 0.30 (0.29 to 0.32) |
| cls_othermask | 0.39 (0.37 to 0.41) | 0.23 (0.21 to 0.25) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| cls_none | 0.26 (0.25 to 0.28) | 0.26 (0.25 to 0.28) |
| hold100 | 0.17 (0.16 to 0.19) | 0.15 (0.14 to 0.17) |
| rm100 | 0.04 (0.03 to 0.05) | 0.04 (0.04 to 0.05) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Phone Number; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (41 pairs, 33 people) | cross (60 pairs, 41 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (0.99 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.66 (0.59 to 0.71) | 0.63 (0.57 to 0.69) |
| mlp_0-13 | 0.66 (0.59 to 0.71) | 0.63 (0.58 to 0.69) |
| cls_AB | 0.47 (0.40 to 0.55) | 0.56 (0.52 to 0.61) |
| cls_A | 0.47 (0.40 to 0.55) | 0.38 (0.33 to 0.42) |
| cls_B | 0.47 (0.40 to 0.55) | 0.39 (0.34 to 0.44) |
| cls_othermask | 0.41 (0.34 to 0.48) | 0.27 (0.22 to 0.32) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.48 (0.41 to 0.56) | 0.39 (0.32 to 0.45) |
| hold100 | 0.20 (0.16 to 0.24) | 0.17 (0.12 to 0.21) |
| rm100 | 0.06 (0.02 to 0.09) | 0.03 (0.01 to 0.05) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.01) |

## Phone Number; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 3.

| Edit | same (41 pairs, 33 people) | cross (60 pairs, 41 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.98 to 1.00) | 1.00 (0.99 to 1.01) |
| mlp_all | 0.97 (0.95 to 0.98) | 0.97 (0.95 to 0.98) |
| mlp_0-13 | 0.91 (0.87 to 0.95) | 0.87 (0.84 to 0.91) |
| cls_AB | 0.75 (0.70 to 0.80) | 0.84 (0.78 to 0.90) |
| cls_A | 0.75 (0.70 to 0.80) | 0.59 (0.52 to 0.66) |
| cls_B | 0.75 (0.70 to 0.80) | 0.56 (0.50 to 0.62) |
| cls_othermask | 0.70 (0.64 to 0.75) | 0.44 (0.39 to 0.49) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.78 (0.75 to 0.80) | 0.75 (0.73 to 0.78) |
| hold100 | 0.35 (0.28 to 0.42) | 0.33 (0.26 to 0.39) |
| rm100 | 0.07 (0.05 to 0.10) | 0.08 (0.06 to 0.10) |
| rl100 | 0.01 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |

## Phone Number; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (41 pairs, 33 people) | cross (60 pairs, 41 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (0.99 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | -0.00 (-0.01 to 0.00) |
| mlp_all | 0.67 (0.62 to 0.72) | 0.63 (0.58 to 0.68) |
| mlp_0-13 | 0.67 (0.62 to 0.72) | 0.63 (0.58 to 0.68) |
| cls_AB | 0.46 (0.39 to 0.54) | 0.55 (0.51 to 0.60) |
| cls_A | 0.46 (0.39 to 0.54) | 0.37 (0.32 to 0.42) |
| cls_B | 0.46 (0.39 to 0.54) | 0.38 (0.33 to 0.42) |
| cls_othermask | 0.40 (0.34 to 0.46) | 0.25 (0.20 to 0.30) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.47 (0.40 to 0.54) | 0.39 (0.34 to 0.45) |
| hold100 | 0.20 (0.16 to 0.24) | 0.17 (0.13 to 0.21) |
| rm100 | 0.05 (0.02 to 0.08) | 0.04 (0.02 to 0.06) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (0.00 to 0.01) |

## Phone Number; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (54 pairs, 42 people) | cross (72 pairs, 50 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.68 (0.62 to 0.73) | 0.65 (0.60 to 0.70) |
| mlp_0-13 | 0.68 (0.62 to 0.73) | 0.65 (0.60 to 0.70) |
| cls_AB | 0.50 (0.43 to 0.57) | 0.54 (0.50 to 0.58) |
| cls_A | 0.50 (0.43 to 0.57) | 0.37 (0.32 to 0.42) |
| cls_B | 0.50 (0.43 to 0.57) | 0.37 (0.32 to 0.41) |
| cls_othermask | 0.40 (0.34 to 0.46) | 0.26 (0.21 to 0.30) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.49 (0.43 to 0.56) | 0.41 (0.35 to 0.47) |
| hold100 | 0.19 (0.16 to 0.22) | 0.16 (0.13 to 0.20) |
| rm100 | 0.06 (0.03 to 0.08) | 0.03 (0.01 to 0.05) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (0.00 to 0.01) |

## Phone Number; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 3.

| Edit | same (54 pairs, 42 people) | cross (72 pairs, 50 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.99 to 1.00) | 1.00 (0.99 to 1.00) |
| mlp_all | 0.98 (0.96 to 0.99) | 0.97 (0.95 to 0.98) |
| mlp_0-13 | 0.91 (0.87 to 0.95) | 0.88 (0.85 to 0.91) |
| cls_AB | 0.75 (0.70 to 0.80) | 0.84 (0.79 to 0.88) |
| cls_A | 0.75 (0.70 to 0.80) | 0.58 (0.52 to 0.64) |
| cls_B | 0.75 (0.70 to 0.80) | 0.55 (0.50 to 0.61) |
| cls_othermask | 0.68 (0.63 to 0.73) | 0.44 (0.39 to 0.48) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.76 (0.74 to 0.79) | 0.76 (0.73 to 0.78) |
| hold100 | 0.31 (0.25 to 0.38) | 0.30 (0.24 to 0.36) |
| rm100 | 0.08 (0.06 to 0.10) | 0.07 (0.06 to 0.09) |
| rl100 | 0.01 (0.01 to 0.01) | 0.01 (0.00 to 0.01) |

## Phone Number; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (54 pairs, 42 people) | cross (72 pairs, 50 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | -0.00 (-0.00 to 0.00) |
| mlp_all | 0.69 (0.64 to 0.74) | 0.64 (0.60 to 0.69) |
| mlp_0-13 | 0.69 (0.64 to 0.74) | 0.64 (0.60 to 0.69) |
| cls_AB | 0.49 (0.43 to 0.56) | 0.54 (0.49 to 0.58) |
| cls_A | 0.49 (0.43 to 0.56) | 0.36 (0.31 to 0.41) |
| cls_B | 0.49 (0.43 to 0.56) | 0.36 (0.31 to 0.40) |
| cls_othermask | 0.39 (0.34 to 0.45) | 0.25 (0.20 to 0.29) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.48 (0.41 to 0.54) | 0.42 (0.36 to 0.47) |
| hold100 | 0.19 (0.16 to 0.22) | 0.17 (0.13 to 0.20) |
| rm100 | 0.05 (0.02 to 0.08) | 0.03 (0.02 to 0.05) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (0.00 to 0.01) |

## Email Address, plain; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (20 pairs, 16 people) | cross (21 pairs, 20 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.19 (0.14 to 0.24) | 0.10 (0.06 to 0.14) |
| mlp_all | 0.74 (0.65 to 0.82) | 0.74 (0.67 to 0.80) |
| mlp_0-13 | 0.74 (0.65 to 0.82) | 0.74 (0.67 to 0.80) |
| cls_AB | 0.45 (0.36 to 0.57) | 0.52 (0.45 to 0.58) |
| cls_A | 0.45 (0.36 to 0.57) | 0.31 (0.24 to 0.39) |
| cls_B | 0.45 (0.36 to 0.57) | 0.35 (0.30 to 0.40) |
| cls_othermask | 0.48 (0.42 to 0.55) | 0.26 (0.19 to 0.33) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.33 (0.27 to 0.38) | 0.31 (0.26 to 0.37) |
| hold100 | 0.23 (0.14 to 0.32) | 0.14 (0.09 to 0.18) |
| rm100 | 0.05 (0.03 to 0.07) | 0.05 (0.03 to 0.07) |
| rl100 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |

## Email Address, plain; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (20 pairs, 16 people) | cross (21 pairs, 20 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 0.84 (0.79 to 0.88) | 0.88 (0.85 to 0.92) |
| mlp_all | 0.53 (0.44 to 0.64) | 0.54 (0.47 to 0.61) |
| mlp_0-13 | 0.28 (0.17 to 0.41) | 0.24 (0.17 to 0.31) |
| cls_AB | 0.27 (0.14 to 0.42) | 0.20 (0.13 to 0.29) |
| cls_A | 0.27 (0.14 to 0.42) | 0.16 (0.09 to 0.24) |
| cls_B | 0.27 (0.14 to 0.42) | 0.11 (0.04 to 0.19) |
| cls_othermask | 0.10 (0.06 to 0.16) | 0.11 (0.05 to 0.17) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.46 (0.42 to 0.51) | 0.46 (0.40 to 0.52) |
| hold100 | 0.28 (0.23 to 0.35) | 0.30 (0.23 to 0.36) |
| rm100 | 0.05 (0.01 to 0.09) | 0.05 (0.02 to 0.09) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Email Address, plain; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (20 pairs, 16 people) | cross (21 pairs, 20 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.98 to 1.01) | 1.00 (0.99 to 1.01) |
| res_L13 | 0.14 (0.11 to 0.17) | 0.09 (0.06 to 0.12) |
| mlp_all | 0.70 (0.62 to 0.78) | 0.69 (0.64 to 0.74) |
| mlp_0-13 | 0.70 (0.62 to 0.78) | 0.69 (0.64 to 0.74) |
| cls_AB | 0.43 (0.35 to 0.52) | 0.48 (0.43 to 0.52) |
| cls_A | 0.43 (0.35 to 0.52) | 0.30 (0.24 to 0.36) |
| cls_B | 0.43 (0.35 to 0.52) | 0.29 (0.25 to 0.34) |
| cls_othermask | 0.42 (0.37 to 0.47) | 0.22 (0.16 to 0.28) |
| cls_web | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| cls_none | 0.35 (0.28 to 0.43) | 0.29 (0.23 to 0.36) |
| hold100 | 0.19 (0.13 to 0.26) | 0.13 (0.09 to 0.17) |
| rm100 | 0.04 (0.02 to 0.06) | 0.03 (0.02 to 0.05) |
| rl100 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |

## Email Address, plain; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (30 pairs, 23 people) | cross (30 pairs, 29 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (0.99 to 1.00) |
| res_L13 | 0.14 (0.10 to 0.19) | 0.09 (0.06 to 0.13) |
| mlp_all | 0.74 (0.68 to 0.80) | 0.70 (0.64 to 0.76) |
| mlp_0-13 | 0.74 (0.68 to 0.80) | 0.70 (0.64 to 0.76) |
| cls_AB | 0.46 (0.39 to 0.55) | 0.51 (0.46 to 0.57) |
| cls_A | 0.46 (0.39 to 0.55) | 0.31 (0.26 to 0.37) |
| cls_B | 0.46 (0.39 to 0.55) | 0.34 (0.31 to 0.38) |
| cls_othermask | 0.46 (0.41 to 0.52) | 0.26 (0.20 to 0.32) |
| cls_web | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.34 (0.29 to 0.40) | 0.30 (0.26 to 0.35) |
| hold100 | 0.20 (0.14 to 0.27) | 0.15 (0.11 to 0.20) |
| rm100 | 0.07 (0.04 to 0.10) | 0.05 (0.03 to 0.07) |
| rl100 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |

## Email Address, plain; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (30 pairs, 23 people) | cross (30 pairs, 29 people) |
|---|---|---|
| res_emb | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.01) |
| res_L13 | 0.88 (0.83 to 0.91) | 0.89 (0.87 to 0.92) |
| mlp_all | 0.64 (0.54 to 0.74) | 0.62 (0.55 to 0.70) |
| mlp_0-13 | 0.39 (0.26 to 0.54) | 0.34 (0.25 to 0.43) |
| cls_AB | 0.35 (0.22 to 0.49) | 0.31 (0.22 to 0.41) |
| cls_A | 0.35 (0.22 to 0.49) | 0.23 (0.16 to 0.31) |
| cls_B | 0.35 (0.22 to 0.49) | 0.17 (0.10 to 0.25) |
| cls_othermask | 0.18 (0.11 to 0.27) | 0.11 (0.07 to 0.15) |
| cls_web | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.51 (0.46 to 0.58) | 0.50 (0.45 to 0.55) |
| hold100 | 0.28 (0.23 to 0.34) | 0.30 (0.24 to 0.36) |
| rm100 | 0.06 (0.02 to 0.10) | 0.06 (0.03 to 0.09) |
| rl100 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |

## Email Address, plain; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (30 pairs, 23 people) | cross (30 pairs, 29 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (0.99 to 1.01) |
| res_L13 | 0.11 (0.08 to 0.14) | 0.08 (0.05 to 0.11) |
| mlp_all | 0.72 (0.67 to 0.78) | 0.68 (0.63 to 0.73) |
| mlp_0-13 | 0.72 (0.67 to 0.78) | 0.68 (0.63 to 0.73) |
| cls_AB | 0.48 (0.41 to 0.55) | 0.49 (0.44 to 0.54) |
| cls_A | 0.48 (0.41 to 0.55) | 0.31 (0.26 to 0.36) |
| cls_B | 0.48 (0.41 to 0.55) | 0.32 (0.27 to 0.37) |
| cls_othermask | 0.43 (0.38 to 0.47) | 0.22 (0.17 to 0.27) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.36 (0.30 to 0.43) | 0.29 (0.24 to 0.35) |
| hold100 | 0.17 (0.12 to 0.22) | 0.14 (0.11 to 0.19) |
| rm100 | 0.06 (0.03 to 0.09) | 0.04 (0.02 to 0.07) |
| rl100 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
