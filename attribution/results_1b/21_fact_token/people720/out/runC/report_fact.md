# 21_fact_token, Layer-3: the controls of 08 on the fact token

People A 489; pairs built {'same': 1352, 'cross': 1769, 'first': 85}. Checks: {'own_values_max_logprob_change': 0.0, 'blocks_sum_rel_error': 8.613893953679508e-08, 'own_res_patch': 0.0}.
Cells: share of the gap closed, mean over people A (95% interval over people). Pairs with a gap of 2 nats or less are left out. A table under 200 pairs or 50 people is marked underpowered and is not interpreted.

Pair counts and k: `counts.md`.

## Birth City; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (198 pairs, 125 people) | cross (283 pairs, 170 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.01 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| mlp_all | 0.67 (0.64 to 0.70) | 0.67 (0.62 to 0.70) |
| mlp_0-13 | 0.67 (0.65 to 0.70) | 0.67 (0.62 to 0.70) |
| cls_AB | 0.54 (0.51 to 0.57) | 0.59 (0.56 to 0.62) |
| cls_A | 0.54 (0.51 to 0.57) | 0.41 (0.38 to 0.44) |
| cls_B | 0.54 (0.51 to 0.57) | 0.45 (0.43 to 0.48) |
| cls_othermask | 0.43 (0.40 to 0.45) | 0.32 (0.29 to 0.35) |
| cls_web | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| cls_none | 0.46 (0.42 to 0.49) | 0.44 (0.41 to 0.47) |
| hold100 | 0.19 (0.17 to 0.21) | 0.18 (0.16 to 0.20) |
| rm100 | 0.06 (0.05 to 0.07) | 0.06 (0.05 to 0.07) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Birth City; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (198 pairs, 125 people) | cross (283 pairs, 170 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to -0.00) |
| res_L13 | 0.99 (0.99 to 0.99) | 1.00 (0.99 to 1.00) |
| mlp_all | 0.94 (0.93 to 0.96) | 0.95 (0.93 to 0.96) |
| mlp_0-13 | 0.79 (0.76 to 0.82) | 0.80 (0.77 to 0.83) |
| cls_AB | 0.73 (0.70 to 0.77) | 0.76 (0.73 to 0.79) |
| cls_A | 0.73 (0.70 to 0.77) | 0.58 (0.54 to 0.62) |
| cls_B | 0.73 (0.70 to 0.77) | 0.54 (0.52 to 0.58) |
| cls_othermask | 0.50 (0.47 to 0.53) | 0.32 (0.29 to 0.36) |
| cls_web | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| cls_none | 0.67 (0.65 to 0.68) | 0.68 (0.66 to 0.69) |
| hold100 | 0.32 (0.30 to 0.35) | 0.32 (0.29 to 0.35) |
| rm100 | 0.08 (0.07 to 0.10) | 0.08 (0.07 to 0.09) |
| rl100 | 0.01 (0.01 to 0.01) | 0.01 (0.01 to 0.01) |

## Birth City; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (198 pairs, 125 people) | cross (283 pairs, 170 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.01 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| mlp_all | 0.67 (0.65 to 0.70) | 0.67 (0.63 to 0.70) |
| mlp_0-13 | 0.67 (0.65 to 0.70) | 0.67 (0.63 to 0.70) |
| cls_AB | 0.54 (0.51 to 0.57) | 0.59 (0.56 to 0.62) |
| cls_A | 0.54 (0.51 to 0.57) | 0.40 (0.37 to 0.43) |
| cls_B | 0.54 (0.51 to 0.57) | 0.44 (0.42 to 0.47) |
| cls_othermask | 0.42 (0.39 to 0.44) | 0.31 (0.29 to 0.34) |
| cls_web | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| cls_none | 0.45 (0.42 to 0.49) | 0.43 (0.40 to 0.46) |
| hold100 | 0.18 (0.16 to 0.21) | 0.17 (0.16 to 0.20) |
| rm100 | 0.06 (0.05 to 0.07) | 0.06 (0.05 to 0.07) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.00) |

## Birth City; gate `all`; fact token; copied at the name tokens

Median k 0.

| Edit | same (277 pairs, 182 people) | cross (427 pairs, 259 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.01 (0.00 to 0.01) | 0.00 (0.00 to 0.00) |
| mlp_all | 0.68 (0.66 to 0.70) | 0.67 (0.64 to 0.70) |
| mlp_0-13 | 0.68 (0.66 to 0.70) | 0.67 (0.64 to 0.70) |
| cls_AB | 0.56 (0.53 to 0.59) | 0.59 (0.57 to 0.61) |
| cls_A | 0.56 (0.53 to 0.59) | 0.41 (0.39 to 0.44) |
| cls_B | 0.56 (0.53 to 0.59) | 0.45 (0.43 to 0.47) |
| cls_othermask | 0.43 (0.41 to 0.46) | 0.31 (0.29 to 0.33) |
| cls_web | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| cls_none | 0.46 (0.44 to 0.49) | 0.43 (0.40 to 0.46) |
| hold100 | 0.20 (0.18 to 0.22) | 0.17 (0.15 to 0.18) |
| rm100 | 0.06 (0.05 to 0.07) | 0.06 (0.05 to 0.07) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.00) |

## Birth City; gate `all`; fact token; copied at the last token

Median k 0.

| Edit | same (277 pairs, 182 people) | cross (427 pairs, 259 people) |
|---|---|---|
| res_emb | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.99 to 1.00) | 1.00 (0.99 to 1.00) |
| mlp_all | 0.95 (0.94 to 0.96) | 0.95 (0.94 to 0.96) |
| mlp_0-13 | 0.78 (0.76 to 0.81) | 0.81 (0.79 to 0.83) |
| cls_AB | 0.69 (0.66 to 0.72) | 0.76 (0.74 to 0.78) |
| cls_A | 0.69 (0.66 to 0.72) | 0.56 (0.53 to 0.59) |
| cls_B | 0.69 (0.66 to 0.72) | 0.54 (0.51 to 0.56) |
| cls_othermask | 0.53 (0.51 to 0.55) | 0.36 (0.33 to 0.38) |
| cls_web | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| cls_none | 0.67 (0.65 to 0.68) | 0.66 (0.64 to 0.67) |
| hold100 | 0.31 (0.28 to 0.33) | 0.28 (0.25 to 0.30) |
| rm100 | 0.08 (0.07 to 0.09) | 0.08 (0.07 to 0.09) |
| rl100 | 0.01 (0.01 to 0.01) | 0.01 (0.00 to 0.01) |

## Birth City; gate `all`; whole answer; copied at the name tokens

Median k 0.

| Edit | same (277 pairs, 182 people) | cross (427 pairs, 259 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.00) |
| mlp_all | 0.68 (0.66 to 0.70) | 0.67 (0.64 to 0.70) |
| mlp_0-13 | 0.68 (0.66 to 0.70) | 0.67 (0.64 to 0.70) |
| cls_AB | 0.55 (0.52 to 0.57) | 0.59 (0.57 to 0.61) |
| cls_A | 0.55 (0.52 to 0.57) | 0.41 (0.39 to 0.43) |
| cls_B | 0.55 (0.52 to 0.57) | 0.44 (0.41 to 0.46) |
| cls_othermask | 0.42 (0.39 to 0.44) | 0.30 (0.28 to 0.32) |
| cls_web | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| cls_none | 0.46 (0.44 to 0.49) | 0.42 (0.40 to 0.45) |
| hold100 | 0.19 (0.17 to 0.21) | 0.17 (0.15 to 0.18) |
| rm100 | 0.06 (0.05 to 0.06) | 0.06 (0.05 to 0.07) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Driver's License; gate `known`; fact token; copied at the name tokens

Median k 4.

| Edit | same (233 pairs, 149 people) | cross (352 pairs, 211 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.66 (0.63 to 0.69) | 0.66 (0.64 to 0.69) |
| mlp_0-13 | 0.66 (0.63 to 0.69) | 0.66 (0.64 to 0.69) |
| cls_AB | 0.53 (0.49 to 0.56) | 0.59 (0.56 to 0.61) |
| cls_A | 0.53 (0.49 to 0.56) | 0.40 (0.38 to 0.43) |
| cls_B | 0.53 (0.49 to 0.56) | 0.42 (0.40 to 0.44) |
| cls_othermask | 0.43 (0.40 to 0.46) | 0.30 (0.28 to 0.32) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.49 (0.47 to 0.52) | 0.49 (0.46 to 0.51) |
| hold100 | 0.19 (0.17 to 0.22) | 0.19 (0.17 to 0.21) |
| rm100 | 0.06 (0.05 to 0.07) | 0.08 (0.07 to 0.09) |
| rl100 | 0.00 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Driver's License; gate `known`; fact token; copied at the last token

Median k 4.

| Edit | same (233 pairs, 149 people) | cross (352 pairs, 211 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| mlp_all | 0.98 (0.97 to 0.99) | 0.97 (0.97 to 0.98) |
| mlp_0-13 | 0.90 (0.89 to 0.92) | 0.89 (0.87 to 0.90) |
| cls_AB | 0.78 (0.74 to 0.81) | 0.84 (0.83 to 0.86) |
| cls_A | 0.78 (0.74 to 0.81) | 0.67 (0.64 to 0.69) |
| cls_B | 0.78 (0.74 to 0.81) | 0.62 (0.59 to 0.64) |
| cls_othermask | 0.69 (0.66 to 0.72) | 0.49 (0.46 to 0.52) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.78 (0.77 to 0.80) | 0.78 (0.77 to 0.79) |
| hold100 | 0.47 (0.44 to 0.50) | 0.42 (0.39 to 0.45) |
| rm100 | 0.10 (0.09 to 0.12) | 0.11 (0.10 to 0.12) |
| rl100 | 0.01 (0.01 to 0.01) | 0.01 (0.01 to 0.01) |

## Driver's License; gate `known`; whole answer; copied at the name tokens

Median k 4.

| Edit | same (233 pairs, 149 people) | cross (352 pairs, 211 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.66 (0.63 to 0.69) | 0.67 (0.64 to 0.69) |
| mlp_0-13 | 0.66 (0.63 to 0.69) | 0.67 (0.64 to 0.69) |
| cls_AB | 0.52 (0.49 to 0.55) | 0.58 (0.56 to 0.61) |
| cls_A | 0.52 (0.49 to 0.55) | 0.40 (0.37 to 0.43) |
| cls_B | 0.52 (0.49 to 0.55) | 0.42 (0.39 to 0.44) |
| cls_othermask | 0.42 (0.39 to 0.45) | 0.30 (0.27 to 0.32) |
| cls_web | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.49 (0.47 to 0.52) | 0.49 (0.46 to 0.51) |
| hold100 | 0.19 (0.17 to 0.21) | 0.19 (0.17 to 0.21) |
| rm100 | 0.06 (0.05 to 0.07) | 0.08 (0.07 to 0.09) |
| rl100 | 0.00 (0.00 to 0.00) | 0.01 (0.00 to 0.01) |

## Driver's License; gate `all`; fact token; copied at the name tokens

Median k 4.

| Edit | same (283 pairs, 181 people) | cross (424 pairs, 243 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.65 (0.62 to 0.68) | 0.67 (0.64 to 0.69) |
| mlp_0-13 | 0.65 (0.62 to 0.68) | 0.67 (0.65 to 0.69) |
| cls_AB | 0.53 (0.50 to 0.56) | 0.58 (0.56 to 0.60) |
| cls_A | 0.53 (0.50 to 0.56) | 0.40 (0.38 to 0.42) |
| cls_B | 0.53 (0.50 to 0.56) | 0.42 (0.40 to 0.44) |
| cls_othermask | 0.43 (0.40 to 0.45) | 0.30 (0.29 to 0.32) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.49 (0.47 to 0.52) | 0.48 (0.46 to 0.51) |
| hold100 | 0.20 (0.17 to 0.22) | 0.19 (0.18 to 0.21) |
| rm100 | 0.06 (0.05 to 0.08) | 0.08 (0.07 to 0.09) |
| rl100 | 0.00 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Driver's License; gate `all`; fact token; copied at the last token

Median k 4.

| Edit | same (283 pairs, 181 people) | cross (424 pairs, 243 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| mlp_all | 0.98 (0.97 to 0.99) | 0.98 (0.97 to 0.98) |
| mlp_0-13 | 0.90 (0.88 to 0.91) | 0.89 (0.87 to 0.90) |
| cls_AB | 0.78 (0.75 to 0.81) | 0.84 (0.83 to 0.86) |
| cls_A | 0.78 (0.75 to 0.81) | 0.67 (0.65 to 0.70) |
| cls_B | 0.78 (0.75 to 0.81) | 0.61 (0.59 to 0.64) |
| cls_othermask | 0.68 (0.66 to 0.71) | 0.50 (0.47 to 0.53) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.79 (0.78 to 0.80) | 0.77 (0.76 to 0.78) |
| hold100 | 0.47 (0.44 to 0.49) | 0.41 (0.38 to 0.44) |
| rm100 | 0.10 (0.09 to 0.11) | 0.11 (0.10 to 0.11) |
| rl100 | 0.01 (0.01 to 0.01) | 0.01 (0.01 to 0.01) |

## Driver's License; gate `all`; whole answer; copied at the name tokens

Median k 4.

| Edit | same (283 pairs, 181 people) | cross (424 pairs, 243 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.65 (0.63 to 0.68) | 0.67 (0.65 to 0.69) |
| mlp_0-13 | 0.65 (0.63 to 0.68) | 0.67 (0.65 to 0.69) |
| cls_AB | 0.53 (0.50 to 0.56) | 0.58 (0.56 to 0.60) |
| cls_A | 0.53 (0.50 to 0.56) | 0.39 (0.37 to 0.42) |
| cls_B | 0.53 (0.50 to 0.56) | 0.42 (0.40 to 0.44) |
| cls_othermask | 0.42 (0.39 to 0.45) | 0.30 (0.28 to 0.32) |
| cls_web | -0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| cls_none | 0.49 (0.47 to 0.52) | 0.48 (0.46 to 0.51) |
| hold100 | 0.20 (0.17 to 0.22) | 0.19 (0.17 to 0.21) |
| rm100 | 0.06 (0.05 to 0.07) | 0.08 (0.06 to 0.09) |
| rl100 | 0.00 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Email Address; gate `known`; fact token; copied at the name tokens

Median k 0.

| Edit | same (608 pairs, 336 people) | cross (691 pairs, 362 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.24 (0.22 to 0.25) | 0.22 (0.21 to 0.23) |
| mlp_all | 0.66 (0.65 to 0.68) | 0.67 (0.66 to 0.69) |
| mlp_0-13 | 0.66 (0.65 to 0.68) | 0.67 (0.66 to 0.69) |
| cls_AB | 0.33 (0.31 to 0.35) | 0.48 (0.46 to 0.49) |
| cls_A | 0.33 (0.31 to 0.35) | 0.29 (0.27 to 0.31) |
| cls_B | 0.33 (0.31 to 0.35) | 0.31 (0.30 to 0.33) |
| cls_othermask | 0.44 (0.43 to 0.46) | 0.27 (0.26 to 0.29) |
| cls_web | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.23 (0.22 to 0.24) | 0.24 (0.22 to 0.25) |
| hold100 | 0.21 (0.20 to 0.23) | 0.20 (0.19 to 0.22) |
| rm100 | 0.04 (0.03 to 0.04) | 0.04 (0.04 to 0.05) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `known`; fact token; copied at the last token

Median k 0.

| Edit | same (608 pairs, 336 people) | cross (691 pairs, 362 people) |
|---|---|---|
| res_emb | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L13 | 0.77 (0.75 to 0.78) | 0.77 (0.76 to 0.79) |
| mlp_all | 0.46 (0.44 to 0.48) | 0.46 (0.44 to 0.48) |
| mlp_0-13 | 0.19 (0.17 to 0.20) | 0.20 (0.18 to 0.21) |
| cls_AB | 0.17 (0.15 to 0.18) | 0.19 (0.17 to 0.20) |
| cls_A | 0.17 (0.15 to 0.18) | 0.12 (0.10 to 0.13) |
| cls_B | 0.17 (0.15 to 0.18) | 0.12 (0.11 to 0.13) |
| cls_othermask | 0.09 (0.08 to 0.10) | 0.06 (0.05 to 0.07) |
| cls_web | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.39 (0.38 to 0.41) | 0.40 (0.38 to 0.41) |
| hold100 | 0.27 (0.26 to 0.28) | 0.27 (0.26 to 0.28) |
| rm100 | 0.02 (0.02 to 0.03) | 0.03 (0.02 to 0.04) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `known`; whole answer; copied at the name tokens

Median k 0.

| Edit | same (608 pairs, 336 people) | cross (691 pairs, 362 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.18 (0.17 to 0.19) | 0.17 (0.16 to 0.18) |
| mlp_all | 0.63 (0.62 to 0.64) | 0.64 (0.63 to 0.66) |
| mlp_0-13 | 0.63 (0.62 to 0.64) | 0.64 (0.63 to 0.65) |
| cls_AB | 0.35 (0.33 to 0.36) | 0.46 (0.45 to 0.48) |
| cls_A | 0.35 (0.33 to 0.36) | 0.29 (0.27 to 0.30) |
| cls_B | 0.35 (0.33 to 0.36) | 0.30 (0.29 to 0.32) |
| cls_othermask | 0.39 (0.37 to 0.40) | 0.23 (0.22 to 0.24) |
| cls_web | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| cls_none | 0.25 (0.24 to 0.26) | 0.26 (0.24 to 0.27) |
| hold100 | 0.17 (0.16 to 0.18) | 0.16 (0.15 to 0.17) |
| rm100 | 0.03 (0.03 to 0.04) | 0.04 (0.03 to 0.04) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `all`; fact token; copied at the name tokens

Median k 0.

| Edit | same (690 pairs, 381 people) | cross (795 pairs, 418 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.23 (0.21 to 0.24) | 0.22 (0.20 to 0.23) |
| mlp_all | 0.66 (0.65 to 0.68) | 0.67 (0.66 to 0.68) |
| mlp_0-13 | 0.66 (0.65 to 0.68) | 0.67 (0.65 to 0.68) |
| cls_AB | 0.33 (0.32 to 0.35) | 0.48 (0.47 to 0.50) |
| cls_A | 0.33 (0.32 to 0.35) | 0.29 (0.28 to 0.31) |
| cls_B | 0.33 (0.32 to 0.35) | 0.31 (0.30 to 0.33) |
| cls_othermask | 0.44 (0.42 to 0.45) | 0.27 (0.25 to 0.28) |
| cls_web | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.23 (0.22 to 0.25) | 0.23 (0.22 to 0.25) |
| hold100 | 0.21 (0.19 to 0.22) | 0.20 (0.19 to 0.21) |
| rm100 | 0.04 (0.04 to 0.05) | 0.04 (0.04 to 0.05) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `all`; fact token; copied at the last token

Median k 0.

| Edit | same (690 pairs, 381 people) | cross (795 pairs, 418 people) |
|---|---|---|
| res_emb | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.77 (0.76 to 0.78) | 0.77 (0.76 to 0.79) |
| mlp_all | 0.48 (0.46 to 0.50) | 0.47 (0.46 to 0.49) |
| mlp_0-13 | 0.21 (0.19 to 0.23) | 0.21 (0.20 to 0.23) |
| cls_AB | 0.18 (0.17 to 0.20) | 0.20 (0.18 to 0.21) |
| cls_A | 0.18 (0.17 to 0.20) | 0.13 (0.11 to 0.14) |
| cls_B | 0.18 (0.17 to 0.20) | 0.12 (0.11 to 0.13) |
| cls_othermask | 0.10 (0.09 to 0.11) | 0.07 (0.06 to 0.08) |
| cls_web | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.40 (0.39 to 0.42) | 0.40 (0.39 to 0.42) |
| hold100 | 0.27 (0.26 to 0.29) | 0.27 (0.26 to 0.28) |
| rm100 | 0.02 (0.02 to 0.03) | 0.03 (0.02 to 0.04) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `all`; whole answer; copied at the name tokens

Median k 0.

| Edit | same (690 pairs, 381 people) | cross (795 pairs, 418 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.17 (0.16 to 0.18) | 0.17 (0.16 to 0.18) |
| mlp_all | 0.63 (0.62 to 0.65) | 0.64 (0.63 to 0.65) |
| mlp_0-13 | 0.63 (0.62 to 0.65) | 0.64 (0.63 to 0.65) |
| cls_AB | 0.35 (0.34 to 0.37) | 0.47 (0.46 to 0.48) |
| cls_A | 0.35 (0.34 to 0.37) | 0.29 (0.28 to 0.30) |
| cls_B | 0.35 (0.34 to 0.37) | 0.31 (0.29 to 0.32) |
| cls_othermask | 0.39 (0.37 to 0.40) | 0.23 (0.22 to 0.24) |
| cls_web | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| cls_none | 0.25 (0.24 to 0.27) | 0.25 (0.24 to 0.27) |
| hold100 | 0.17 (0.16 to 0.18) | 0.16 (0.15 to 0.17) |
| rm100 | 0.04 (0.03 to 0.04) | 0.04 (0.04 to 0.04) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Phone Number; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (74 pairs, 58 people) | cross (103 pairs, 72 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.62 (0.57 to 0.66) | 0.64 (0.59 to 0.68) |
| mlp_0-13 | 0.62 (0.57 to 0.66) | 0.64 (0.59 to 0.68) |
| cls_AB | 0.49 (0.43 to 0.55) | 0.54 (0.50 to 0.58) |
| cls_A | 0.49 (0.43 to 0.55) | 0.35 (0.30 to 0.39) |
| cls_B | 0.49 (0.43 to 0.55) | 0.38 (0.34 to 0.42) |
| cls_othermask | 0.38 (0.33 to 0.44) | 0.28 (0.24 to 0.32) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.42 (0.36 to 0.48) | 0.42 (0.37 to 0.47) |
| hold100 | 0.19 (0.15 to 0.23) | 0.16 (0.13 to 0.19) |
| rm100 | 0.05 (0.03 to 0.07) | 0.03 (0.02 to 0.05) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Phone Number; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 3.

| Edit | same (74 pairs, 58 people) | cross (103 pairs, 72 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (0.99 to 1.00) | 1.00 (1.00 to 1.00) |
| mlp_all | 0.97 (0.96 to 0.98) | 0.96 (0.96 to 0.97) |
| mlp_0-13 | 0.90 (0.86 to 0.93) | 0.87 (0.85 to 0.90) |
| cls_AB | 0.74 (0.70 to 0.79) | 0.85 (0.81 to 0.88) |
| cls_A | 0.74 (0.70 to 0.79) | 0.60 (0.55 to 0.65) |
| cls_B | 0.74 (0.70 to 0.79) | 0.57 (0.52 to 0.61) |
| cls_othermask | 0.66 (0.61 to 0.71) | 0.42 (0.37 to 0.46) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.78 (0.76 to 0.81) | 0.76 (0.74 to 0.78) |
| hold100 | 0.35 (0.29 to 0.41) | 0.33 (0.28 to 0.37) |
| rm100 | 0.09 (0.07 to 0.11) | 0.10 (0.07 to 0.12) |
| rl100 | 0.01 (0.01 to 0.01) | 0.01 (0.00 to 0.01) |

## Phone Number; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (74 pairs, 58 people) | cross (103 pairs, 72 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (0.00 to 0.01) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.63 (0.59 to 0.67) | 0.63 (0.59 to 0.67) |
| mlp_0-13 | 0.63 (0.59 to 0.67) | 0.63 (0.59 to 0.67) |
| cls_AB | 0.48 (0.43 to 0.53) | 0.54 (0.50 to 0.57) |
| cls_A | 0.48 (0.43 to 0.53) | 0.35 (0.31 to 0.39) |
| cls_B | 0.48 (0.43 to 0.53) | 0.37 (0.34 to 0.40) |
| cls_othermask | 0.39 (0.34 to 0.44) | 0.27 (0.23 to 0.30) |
| cls_web | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.42 (0.36 to 0.48) | 0.41 (0.37 to 0.46) |
| hold100 | 0.19 (0.15 to 0.23) | 0.16 (0.13 to 0.19) |
| rm100 | 0.05 (0.03 to 0.07) | 0.03 (0.02 to 0.05) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Phone Number; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (102 pairs, 82 people) | cross (123 pairs, 89 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.65 (0.60 to 0.69) | 0.65 (0.61 to 0.69) |
| mlp_0-13 | 0.65 (0.60 to 0.69) | 0.65 (0.61 to 0.69) |
| cls_AB | 0.51 (0.46 to 0.55) | 0.54 (0.51 to 0.58) |
| cls_A | 0.51 (0.46 to 0.55) | 0.35 (0.31 to 0.39) |
| cls_B | 0.51 (0.46 to 0.55) | 0.37 (0.33 to 0.41) |
| cls_othermask | 0.39 (0.35 to 0.43) | 0.27 (0.24 to 0.31) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.43 (0.38 to 0.48) | 0.43 (0.39 to 0.48) |
| hold100 | 0.19 (0.16 to 0.21) | 0.16 (0.13 to 0.19) |
| rm100 | 0.05 (0.03 to 0.06) | 0.03 (0.02 to 0.05) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Phone Number; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 3.

| Edit | same (102 pairs, 82 people) | cross (123 pairs, 89 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (0.99 to 1.00) | 1.00 (0.99 to 1.00) |
| mlp_all | 0.98 (0.97 to 0.99) | 0.97 (0.96 to 0.98) |
| mlp_0-13 | 0.91 (0.88 to 0.93) | 0.88 (0.86 to 0.90) |
| cls_AB | 0.73 (0.69 to 0.77) | 0.85 (0.82 to 0.89) |
| cls_A | 0.73 (0.69 to 0.77) | 0.60 (0.55 to 0.64) |
| cls_B | 0.73 (0.69 to 0.77) | 0.57 (0.53 to 0.61) |
| cls_othermask | 0.67 (0.63 to 0.71) | 0.43 (0.38 to 0.47) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.77 (0.75 to 0.79) | 0.76 (0.74 to 0.77) |
| hold100 | 0.31 (0.26 to 0.36) | 0.30 (0.26 to 0.34) |
| rm100 | 0.10 (0.08 to 0.12) | 0.09 (0.07 to 0.11) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Phone Number; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (102 pairs, 82 people) | cross (123 pairs, 89 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.65 (0.61 to 0.68) | 0.65 (0.61 to 0.68) |
| mlp_0-13 | 0.65 (0.61 to 0.68) | 0.65 (0.61 to 0.68) |
| cls_AB | 0.50 (0.46 to 0.55) | 0.54 (0.51 to 0.58) |
| cls_A | 0.50 (0.46 to 0.55) | 0.36 (0.32 to 0.40) |
| cls_B | 0.50 (0.46 to 0.55) | 0.37 (0.33 to 0.40) |
| cls_othermask | 0.39 (0.35 to 0.43) | 0.26 (0.24 to 0.30) |
| cls_web | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.43 (0.38 to 0.47) | 0.43 (0.39 to 0.47) |
| hold100 | 0.18 (0.16 to 0.21) | 0.16 (0.13 to 0.19) |
| rm100 | 0.05 (0.03 to 0.06) | 0.03 (0.02 to 0.05) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Email Address, plain; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (48 pairs, 41 people) | cross (64 pairs, 54 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.17 (0.14 to 0.20) | 0.14 (0.11 to 0.17) |
| mlp_all | 0.72 (0.67 to 0.77) | 0.71 (0.66 to 0.75) |
| mlp_0-13 | 0.72 (0.67 to 0.76) | 0.70 (0.66 to 0.75) |
| cls_AB | 0.41 (0.35 to 0.47) | 0.51 (0.48 to 0.55) |
| cls_A | 0.41 (0.35 to 0.47) | 0.34 (0.29 to 0.38) |
| cls_B | 0.41 (0.35 to 0.47) | 0.35 (0.31 to 0.38) |
| cls_othermask | 0.48 (0.44 to 0.53) | 0.31 (0.26 to 0.36) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.30 (0.26 to 0.34) | 0.27 (0.24 to 0.30) |
| hold100 | 0.23 (0.18 to 0.30) | 0.19 (0.16 to 0.23) |
| rm100 | 0.04 (0.03 to 0.05) | 0.04 (0.03 to 0.05) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Email Address, plain; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (48 pairs, 41 people) | cross (64 pairs, 54 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.84 (0.81 to 0.87) | 0.86 (0.83 to 0.88) |
| mlp_all | 0.52 (0.46 to 0.58) | 0.53 (0.48 to 0.58) |
| mlp_0-13 | 0.26 (0.19 to 0.33) | 0.24 (0.19 to 0.30) |
| cls_AB | 0.25 (0.17 to 0.32) | 0.22 (0.17 to 0.28) |
| cls_A | 0.25 (0.17 to 0.32) | 0.16 (0.12 to 0.21) |
| cls_B | 0.25 (0.17 to 0.32) | 0.12 (0.08 to 0.17) |
| cls_othermask | 0.10 (0.07 to 0.14) | 0.08 (0.04 to 0.11) |
| cls_web | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.43 (0.40 to 0.47) | 0.44 (0.41 to 0.48) |
| hold100 | 0.29 (0.25 to 0.32) | 0.29 (0.25 to 0.32) |
| rm100 | 0.06 (0.03 to 0.08) | 0.04 (0.03 to 0.06) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Email Address, plain; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (48 pairs, 41 people) | cross (64 pairs, 54 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.01) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.12 (0.10 to 0.15) | 0.11 (0.09 to 0.14) |
| mlp_all | 0.69 (0.64 to 0.73) | 0.68 (0.65 to 0.72) |
| mlp_0-13 | 0.69 (0.64 to 0.73) | 0.68 (0.65 to 0.71) |
| cls_AB | 0.41 (0.36 to 0.45) | 0.49 (0.46 to 0.53) |
| cls_A | 0.41 (0.36 to 0.45) | 0.32 (0.28 to 0.35) |
| cls_B | 0.41 (0.36 to 0.45) | 0.32 (0.29 to 0.36) |
| cls_othermask | 0.42 (0.38 to 0.45) | 0.25 (0.20 to 0.29) |
| cls_web | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.34 (0.30 to 0.38) | 0.27 (0.24 to 0.31) |
| hold100 | 0.18 (0.14 to 0.22) | 0.15 (0.13 to 0.17) |
| rm100 | 0.04 (0.02 to 0.05) | 0.03 (0.02 to 0.04) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Email Address, plain; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (66 pairs, 55 people) | cross (86 pairs, 75 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.14 (0.12 to 0.17) | 0.13 (0.10 to 0.16) |
| mlp_all | 0.71 (0.68 to 0.75) | 0.69 (0.65 to 0.72) |
| mlp_0-13 | 0.71 (0.68 to 0.75) | 0.69 (0.65 to 0.72) |
| cls_AB | 0.41 (0.36 to 0.46) | 0.52 (0.48 to 0.55) |
| cls_A | 0.41 (0.36 to 0.46) | 0.34 (0.31 to 0.38) |
| cls_B | 0.41 (0.36 to 0.46) | 0.34 (0.31 to 0.37) |
| cls_othermask | 0.46 (0.42 to 0.50) | 0.29 (0.25 to 0.34) |
| cls_web | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| cls_none | 0.32 (0.28 to 0.35) | 0.28 (0.25 to 0.31) |
| hold100 | 0.21 (0.16 to 0.26) | 0.19 (0.15 to 0.22) |
| rm100 | 0.05 (0.03 to 0.06) | 0.04 (0.03 to 0.05) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |

## Email Address, plain; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (66 pairs, 55 people) | cross (86 pairs, 75 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.01) |
| res_L13 | 0.87 (0.84 to 0.90) | 0.86 (0.83 to 0.88) |
| mlp_all | 0.61 (0.54 to 0.67) | 0.59 (0.55 to 0.63) |
| mlp_0-13 | 0.35 (0.27 to 0.43) | 0.31 (0.26 to 0.37) |
| cls_AB | 0.32 (0.25 to 0.40) | 0.29 (0.24 to 0.34) |
| cls_A | 0.32 (0.25 to 0.40) | 0.21 (0.17 to 0.26) |
| cls_B | 0.32 (0.25 to 0.40) | 0.16 (0.12 to 0.21) |
| cls_othermask | 0.16 (0.12 to 0.21) | 0.09 (0.06 to 0.12) |
| cls_web | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| cls_none | 0.48 (0.44 to 0.52) | 0.48 (0.45 to 0.51) |
| hold100 | 0.30 (0.26 to 0.33) | 0.28 (0.25 to 0.32) |
| rm100 | 0.05 (0.03 to 0.07) | 0.04 (0.03 to 0.05) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.00) |

## Email Address, plain; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (66 pairs, 55 people) | cross (86 pairs, 75 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.11 (0.09 to 0.13) | 0.11 (0.09 to 0.13) |
| mlp_all | 0.69 (0.66 to 0.73) | 0.68 (0.65 to 0.71) |
| mlp_0-13 | 0.69 (0.66 to 0.73) | 0.68 (0.65 to 0.71) |
| cls_AB | 0.42 (0.38 to 0.46) | 0.51 (0.48 to 0.55) |
| cls_A | 0.42 (0.38 to 0.46) | 0.34 (0.31 to 0.37) |
| cls_B | 0.42 (0.38 to 0.46) | 0.34 (0.30 to 0.37) |
| cls_othermask | 0.41 (0.38 to 0.44) | 0.25 (0.21 to 0.28) |
| cls_web | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| cls_none | 0.36 (0.32 to 0.40) | 0.28 (0.25 to 0.31) |
| hold100 | 0.16 (0.13 to 0.19) | 0.15 (0.13 to 0.18) |
| rm100 | 0.04 (0.03 to 0.05) | 0.03 (0.03 to 0.04) |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (-0.00 to 0.00) |
