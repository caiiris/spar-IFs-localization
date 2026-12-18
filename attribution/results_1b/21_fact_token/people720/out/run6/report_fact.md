# 21_fact_token, Neuron: the controls of 08 on the fact token

People A 720; pairs built {'same': 1958, 'cross': 3186, 'first': 192}. Checks: {'own_values_max_logprob_change': 0.0, 'blocks_sum_rel_error': 9.051839811036189e-08, 'own_res_patch': 0.0}.
Cells: share of the gap closed, mean over people A (95% interval over people). Pairs with a gap of 2 nats or less are left out. A table under 200 pairs or 50 people is marked underpowered and is not interpreted.

Pair counts and k: `counts.md`.

## Birth City; gate `known`; fact token; copied at the name tokens

Median k 0.

| Edit | same (347 pairs, 222 people) | cross (631 pairs, 348 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.01 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| mlp_all | 0.75 (0.72 to 0.77) | 0.83 (0.82 to 0.85) |
| mlp_0-13 | 0.75 (0.73 to 0.77) | 0.83 (0.82 to 0.85) |
| cls_AB | 0.53 (0.50 to 0.56) | 0.59 (0.58 to 0.61) |
| cls_A | 0.53 (0.50 to 0.56) | 0.53 (0.51 to 0.55) |
| cls_B | 0.53 (0.50 to 0.56) | 0.49 (0.48 to 0.51) |
| cls_othermask | 0.48 (0.45 to 0.51) | 0.41 (0.39 to 0.43) |
| cls_web | 0.20 (0.18 to 0.23) | 0.16 (0.14 to 0.17) |
| cls_none | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.32 (0.29 to 0.35) | 0.39 (0.37 to 0.41) |
| rm100 | 0.26 (0.23 to 0.28) | 0.29 (0.27 to 0.31) |
| rl100 | 0.01 (0.01 to 0.02) | 0.01 (0.01 to 0.02) |

## Birth City; gate `known`; fact token; copied at the last token

Median k 0.

| Edit | same (347 pairs, 222 people) | cross (631 pairs, 348 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| res_L0 | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.99 (0.99 to 1.00) | 1.00 (0.99 to 1.00) |
| mlp_all | 0.96 (0.95 to 0.96) | 0.96 (0.95 to 0.96) |
| mlp_0-13 | 0.77 (0.74 to 0.79) | 0.80 (0.79 to 0.81) |
| cls_AB | 0.67 (0.65 to 0.70) | 0.73 (0.72 to 0.75) |
| cls_A | 0.67 (0.65 to 0.70) | 0.55 (0.53 to 0.57) |
| cls_B | 0.67 (0.65 to 0.70) | 0.46 (0.45 to 0.48) |
| cls_othermask | 0.36 (0.33 to 0.39) | 0.42 (0.41 to 0.44) |
| cls_web | 0.07 (0.06 to 0.09) | 0.12 (0.11 to 0.13) |
| cls_none | 0.74 (0.72 to 0.75) | 0.69 (0.68 to 0.70) |
| hold100 | 0.38 (0.36 to 0.40) | 0.45 (0.43 to 0.47) |
| rm100 | 0.15 (0.13 to 0.16) | 0.22 (0.21 to 0.23) |
| rl100 | 0.01 (0.01 to 0.01) | 0.01 (0.01 to 0.02) |

## Birth City; gate `known`; whole answer; copied at the name tokens

Median k 0.

| Edit | same (347 pairs, 222 people) | cross (631 pairs, 348 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.00) |
| mlp_all | 0.75 (0.73 to 0.78) | 0.88 (0.87 to 0.89) |
| mlp_0-13 | 0.75 (0.73 to 0.77) | 0.88 (0.87 to 0.89) |
| cls_AB | 0.55 (0.52 to 0.59) | 0.66 (0.64 to 0.67) |
| cls_A | 0.55 (0.52 to 0.59) | 0.56 (0.54 to 0.58) |
| cls_B | 0.55 (0.52 to 0.59) | 0.52 (0.50 to 0.54) |
| cls_othermask | 0.48 (0.44 to 0.51) | 0.38 (0.36 to 0.39) |
| cls_web | 0.19 (0.17 to 0.22) | 0.12 (0.11 to 0.14) |
| cls_none | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| hold100 | 0.32 (0.29 to 0.35) | 0.39 (0.37 to 0.42) |
| rm100 | 0.26 (0.23 to 0.29) | 0.29 (0.27 to 0.31) |
| rl100 | 0.01 (0.01 to 0.02) | 0.01 (0.01 to 0.02) |

## Birth City; gate `all`; fact token; copied at the name tokens

Median k 0.

| Edit | same (472 pairs, 302 people) | cross (859 pairs, 465 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| mlp_all | 0.74 (0.72 to 0.76) | 0.84 (0.83 to 0.85) |
| mlp_0-13 | 0.74 (0.72 to 0.76) | 0.84 (0.83 to 0.85) |
| cls_AB | 0.53 (0.51 to 0.56) | 0.59 (0.58 to 0.61) |
| cls_A | 0.53 (0.51 to 0.56) | 0.53 (0.52 to 0.55) |
| cls_B | 0.53 (0.51 to 0.56) | 0.50 (0.48 to 0.51) |
| cls_othermask | 0.48 (0.46 to 0.51) | 0.41 (0.40 to 0.42) |
| cls_web | 0.19 (0.17 to 0.21) | 0.15 (0.13 to 0.16) |
| cls_none | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.31 (0.28 to 0.34) | 0.40 (0.38 to 0.42) |
| rm100 | 0.26 (0.24 to 0.28) | 0.30 (0.29 to 0.32) |
| rl100 | 0.01 (0.01 to 0.02) | 0.01 (0.01 to 0.02) |

## Birth City; gate `all`; fact token; copied at the last token

Median k 0.

| Edit | same (472 pairs, 302 people) | cross (859 pairs, 465 people) |
|---|---|---|
| res_emb | -0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| res_L0 | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (0.99 to 1.00) | 0.99 (0.99 to 1.00) |
| mlp_all | 0.97 (0.96 to 0.97) | 0.96 (0.95 to 0.96) |
| mlp_0-13 | 0.79 (0.76 to 0.81) | 0.81 (0.80 to 0.82) |
| cls_AB | 0.68 (0.66 to 0.71) | 0.73 (0.72 to 0.75) |
| cls_A | 0.68 (0.66 to 0.71) | 0.56 (0.54 to 0.58) |
| cls_B | 0.68 (0.66 to 0.71) | 0.47 (0.46 to 0.49) |
| cls_othermask | 0.36 (0.34 to 0.39) | 0.43 (0.42 to 0.44) |
| cls_web | 0.08 (0.07 to 0.10) | 0.12 (0.11 to 0.13) |
| cls_none | 0.75 (0.74 to 0.76) | 0.69 (0.68 to 0.70) |
| hold100 | 0.37 (0.35 to 0.39) | 0.43 (0.41 to 0.45) |
| rm100 | 0.15 (0.14 to 0.16) | 0.22 (0.21 to 0.23) |
| rl100 | 0.01 (0.01 to 0.01) | 0.01 (0.01 to 0.02) |

## Birth City; gate `all`; whole answer; copied at the name tokens

Median k 0.

| Edit | same (472 pairs, 302 people) | cross (859 pairs, 465 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.00) |
| mlp_all | 0.74 (0.72 to 0.76) | 0.88 (0.87 to 0.89) |
| mlp_0-13 | 0.74 (0.72 to 0.76) | 0.88 (0.87 to 0.89) |
| cls_AB | 0.55 (0.51 to 0.58) | 0.65 (0.63 to 0.66) |
| cls_A | 0.55 (0.51 to 0.58) | 0.56 (0.54 to 0.58) |
| cls_B | 0.55 (0.51 to 0.58) | 0.52 (0.51 to 0.53) |
| cls_othermask | 0.48 (0.44 to 0.51) | 0.38 (0.36 to 0.39) |
| cls_web | 0.18 (0.15 to 0.20) | 0.12 (0.11 to 0.13) |
| cls_none | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.30 (0.28 to 0.33) | 0.40 (0.38 to 0.42) |
| rm100 | 0.25 (0.22 to 0.28) | 0.30 (0.28 to 0.32) |
| rl100 | 0.01 (0.01 to 0.02) | 0.01 (0.01 to 0.02) |

## Driver's License; gate `known`; fact token; copied at the name tokens

Median k 4.

| Edit | same (247 pairs, 167 people) | cross (507 pairs, 280 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| mlp_all | 0.66 (0.63 to 0.69) | 0.79 (0.77 to 0.81) |
| mlp_0-13 | 0.66 (0.63 to 0.69) | 0.79 (0.77 to 0.81) |
| cls_AB | 0.49 (0.46 to 0.53) | 0.58 (0.56 to 0.60) |
| cls_A | 0.49 (0.46 to 0.53) | 0.51 (0.49 to 0.53) |
| cls_B | 0.49 (0.46 to 0.53) | 0.50 (0.48 to 0.52) |
| cls_othermask | 0.46 (0.44 to 0.49) | 0.43 (0.42 to 0.45) |
| cls_web | 0.17 (0.14 to 0.20) | 0.15 (0.13 to 0.17) |
| cls_none | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.29 (0.25 to 0.33) | 0.38 (0.35 to 0.41) |
| rm100 | 0.26 (0.23 to 0.29) | 0.31 (0.29 to 0.33) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.01 to 0.02) |

## Driver's License; gate `known`; fact token; copied at the last token

Median k 4.

| Edit | same (247 pairs, 167 people) | cross (507 pairs, 280 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| res_L13 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| mlp_all | 1.00 (0.99 to 1.00) | 0.99 (0.98 to 0.99) |
| mlp_0-13 | 0.86 (0.84 to 0.88) | 0.86 (0.84 to 0.87) |
| cls_AB | 0.74 (0.70 to 0.77) | 0.74 (0.72 to 0.76) |
| cls_A | 0.74 (0.70 to 0.77) | 0.58 (0.56 to 0.60) |
| cls_B | 0.74 (0.70 to 0.77) | 0.50 (0.48 to 0.51) |
| cls_othermask | 0.44 (0.41 to 0.47) | 0.48 (0.46 to 0.50) |
| cls_web | 0.15 (0.13 to 0.18) | 0.20 (0.19 to 0.22) |
| cls_none | 0.84 (0.83 to 0.85) | 0.78 (0.77 to 0.79) |
| hold100 | 0.39 (0.36 to 0.41) | 0.49 (0.47 to 0.52) |
| rm100 | 0.17 (0.15 to 0.19) | 0.24 (0.23 to 0.26) |
| rl100 | 0.01 (0.01 to 0.01) | 0.02 (0.02 to 0.02) |

## Driver's License; gate `known`; whole answer; copied at the name tokens

Median k 4.

| Edit | same (247 pairs, 167 people) | cross (507 pairs, 280 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.67 (0.64 to 0.71) | 0.91 (0.91 to 0.92) |
| mlp_0-13 | 0.67 (0.64 to 0.71) | 0.91 (0.91 to 0.92) |
| cls_AB | 0.49 (0.43 to 0.54) | 0.70 (0.69 to 0.72) |
| cls_A | 0.49 (0.43 to 0.54) | 0.58 (0.56 to 0.61) |
| cls_B | 0.49 (0.43 to 0.54) | 0.55 (0.53 to 0.56) |
| cls_othermask | 0.47 (0.41 to 0.53) | 0.36 (0.34 to 0.38) |
| cls_web | 0.16 (0.12 to 0.20) | 0.08 (0.07 to 0.10) |
| cls_none | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.31 (0.25 to 0.37) | 0.39 (0.36 to 0.42) |
| rm100 | 0.28 (0.22 to 0.33) | 0.32 (0.29 to 0.34) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.01 to 0.01) |

## Driver's License; gate `all`; fact token; copied at the name tokens

Median k 4.

| Edit | same (400 pairs, 264 people) | cross (762 pairs, 411 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.64 (0.62 to 0.67) | 0.79 (0.78 to 0.81) |
| mlp_0-13 | 0.64 (0.62 to 0.67) | 0.79 (0.78 to 0.81) |
| cls_AB | 0.50 (0.48 to 0.53) | 0.60 (0.59 to 0.62) |
| cls_A | 0.50 (0.48 to 0.53) | 0.52 (0.51 to 0.54) |
| cls_B | 0.50 (0.48 to 0.53) | 0.52 (0.50 to 0.53) |
| cls_othermask | 0.47 (0.45 to 0.49) | 0.45 (0.44 to 0.46) |
| cls_web | 0.17 (0.15 to 0.20) | 0.15 (0.14 to 0.17) |
| cls_none | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.31 (0.28 to 0.34) | 0.39 (0.37 to 0.41) |
| rm100 | 0.29 (0.27 to 0.32) | 0.32 (0.30 to 0.34) |
| rl100 | 0.01 (0.01 to 0.01) | 0.01 (0.01 to 0.02) |

## Driver's License; gate `all`; fact token; copied at the last token

Median k 4.

| Edit | same (400 pairs, 264 people) | cross (762 pairs, 411 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| res_L0 | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| mlp_all | 0.99 (0.99 to 1.00) | 0.99 (0.98 to 0.99) |
| mlp_0-13 | 0.87 (0.85 to 0.89) | 0.86 (0.85 to 0.87) |
| cls_AB | 0.74 (0.71 to 0.76) | 0.73 (0.72 to 0.75) |
| cls_A | 0.74 (0.71 to 0.76) | 0.58 (0.56 to 0.59) |
| cls_B | 0.74 (0.71 to 0.76) | 0.50 (0.49 to 0.52) |
| cls_othermask | 0.45 (0.43 to 0.48) | 0.48 (0.47 to 0.50) |
| cls_web | 0.15 (0.14 to 0.17) | 0.21 (0.20 to 0.22) |
| cls_none | 0.83 (0.82 to 0.84) | 0.78 (0.77 to 0.79) |
| hold100 | 0.39 (0.36 to 0.41) | 0.47 (0.45 to 0.50) |
| rm100 | 0.16 (0.15 to 0.17) | 0.25 (0.24 to 0.26) |
| rl100 | 0.01 (0.01 to 0.01) | 0.02 (0.02 to 0.02) |

## Driver's License; gate `all`; whole answer; copied at the name tokens

Median k 4.

| Edit | same (400 pairs, 264 people) | cross (762 pairs, 411 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.01) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.66 (0.63 to 0.69) | 0.91 (0.91 to 0.92) |
| mlp_0-13 | 0.66 (0.63 to 0.69) | 0.91 (0.91 to 0.92) |
| cls_AB | 0.49 (0.43 to 0.54) | 0.71 (0.69 to 0.72) |
| cls_A | 0.49 (0.43 to 0.54) | 0.59 (0.57 to 0.61) |
| cls_B | 0.49 (0.43 to 0.54) | 0.55 (0.54 to 0.57) |
| cls_othermask | 0.51 (0.45 to 0.56) | 0.36 (0.35 to 0.38) |
| cls_web | 0.17 (0.13 to 0.21) | 0.09 (0.08 to 0.10) |
| cls_none | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| hold100 | 0.34 (0.29 to 0.40) | 0.39 (0.37 to 0.42) |
| rm100 | 0.32 (0.28 to 0.37) | 0.32 (0.30 to 0.35) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.01 to 0.01) |

## Email Address; gate `known`; fact token; copied at the name tokens

Median k 0.

| Edit | same (689 pairs, 378 people) | cross (869 pairs, 445 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.32 (0.30 to 0.34) | 0.30 (0.29 to 0.31) |
| mlp_all | 0.60 (0.58 to 0.61) | 0.65 (0.64 to 0.66) |
| mlp_0-13 | 0.60 (0.58 to 0.61) | 0.65 (0.64 to 0.66) |
| cls_AB | 0.35 (0.34 to 0.37) | 0.41 (0.40 to 0.42) |
| cls_A | 0.35 (0.34 to 0.37) | 0.35 (0.34 to 0.36) |
| cls_B | 0.35 (0.34 to 0.37) | 0.33 (0.32 to 0.34) |
| cls_othermask | 0.42 (0.41 to 0.44) | 0.41 (0.40 to 0.42) |
| cls_web | 0.25 (0.24 to 0.26) | 0.24 (0.23 to 0.25) |
| cls_none | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| hold100 | 0.27 (0.25 to 0.28) | 0.30 (0.29 to 0.31) |
| rm100 | 0.09 (0.08 to 0.10) | 0.13 (0.12 to 0.14) |
| rl100 | 0.00 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Email Address; gate `known`; fact token; copied at the last token

Median k 0.

| Edit | same (689 pairs, 378 people) | cross (869 pairs, 445 people) |
|---|---|---|
| res_emb | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| res_L0 | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.68 (0.66 to 0.69) | 0.71 (0.69 to 0.72) |
| mlp_all | 0.49 (0.48 to 0.51) | 0.53 (0.52 to 0.55) |
| mlp_0-13 | 0.19 (0.17 to 0.20) | 0.26 (0.24 to 0.27) |
| cls_AB | 0.17 (0.16 to 0.19) | 0.27 (0.25 to 0.29) |
| cls_A | 0.17 (0.16 to 0.19) | 0.21 (0.19 to 0.23) |
| cls_B | 0.17 (0.16 to 0.19) | 0.17 (0.15 to 0.18) |
| cls_othermask | 0.10 (0.09 to 0.12) | 0.23 (0.22 to 0.25) |
| cls_web | 0.01 (0.00 to 0.01) | 0.01 (0.01 to 0.02) |
| cls_none | 0.42 (0.41 to 0.44) | 0.42 (0.41 to 0.44) |
| hold100 | 0.24 (0.22 to 0.25) | 0.28 (0.26 to 0.29) |
| rm100 | 0.04 (0.04 to 0.05) | 0.06 (0.05 to 0.07) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `known`; whole answer; copied at the name tokens

Median k 0.

| Edit | same (689 pairs, 378 people) | cross (869 pairs, 445 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.01 (1.01 to 1.01) | 1.01 (1.00 to 1.01) |
| res_L13 | 0.24 (0.23 to 0.25) | 0.13 (0.13 to 0.14) |
| mlp_all | 0.63 (0.62 to 0.64) | 0.77 (0.76 to 0.78) |
| mlp_0-13 | 0.63 (0.61 to 0.64) | 0.77 (0.76 to 0.78) |
| cls_AB | 0.37 (0.35 to 0.39) | 0.56 (0.55 to 0.57) |
| cls_A | 0.37 (0.35 to 0.39) | 0.45 (0.44 to 0.46) |
| cls_B | 0.37 (0.35 to 0.39) | 0.41 (0.40 to 0.42) |
| cls_othermask | 0.46 (0.44 to 0.47) | 0.39 (0.38 to 0.40) |
| cls_web | 0.23 (0.21 to 0.24) | 0.16 (0.15 to 0.16) |
| cls_none | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| hold100 | 0.22 (0.20 to 0.24) | 0.30 (0.29 to 0.32) |
| rm100 | 0.09 (0.08 to 0.10) | 0.19 (0.18 to 0.20) |
| rl100 | 0.00 (0.00 to 0.01) | 0.01 (0.01 to 0.01) |

## Email Address; gate `all`; fact token; copied at the name tokens

Median k 0.

| Edit | same (992 pairs, 534 people) | cross (1219 pairs, 626 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.32 (0.30 to 0.33) | 0.29 (0.28 to 0.30) |
| mlp_all | 0.60 (0.59 to 0.61) | 0.65 (0.64 to 0.66) |
| mlp_0-13 | 0.60 (0.59 to 0.61) | 0.65 (0.64 to 0.66) |
| cls_AB | 0.35 (0.34 to 0.36) | 0.41 (0.40 to 0.42) |
| cls_A | 0.35 (0.34 to 0.36) | 0.35 (0.34 to 0.36) |
| cls_B | 0.35 (0.34 to 0.36) | 0.32 (0.31 to 0.33) |
| cls_othermask | 0.43 (0.42 to 0.44) | 0.41 (0.40 to 0.42) |
| cls_web | 0.25 (0.24 to 0.26) | 0.23 (0.22 to 0.24) |
| cls_none | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| hold100 | 0.27 (0.26 to 0.29) | 0.30 (0.29 to 0.31) |
| rm100 | 0.09 (0.09 to 0.10) | 0.14 (0.13 to 0.14) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |

## Email Address; gate `all`; fact token; copied at the last token

Median k 0.

| Edit | same (992 pairs, 534 people) | cross (1219 pairs, 626 people) |
|---|---|---|
| res_emb | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| res_L0 | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.68 (0.67 to 0.69) | 0.71 (0.70 to 0.73) |
| mlp_all | 0.49 (0.48 to 0.50) | 0.54 (0.53 to 0.55) |
| mlp_0-13 | 0.18 (0.17 to 0.19) | 0.27 (0.25 to 0.28) |
| cls_AB | 0.17 (0.16 to 0.18) | 0.28 (0.26 to 0.29) |
| cls_A | 0.17 (0.16 to 0.18) | 0.21 (0.20 to 0.23) |
| cls_B | 0.17 (0.16 to 0.18) | 0.17 (0.16 to 0.18) |
| cls_othermask | 0.10 (0.09 to 0.11) | 0.24 (0.23 to 0.25) |
| cls_web | 0.01 (0.00 to 0.01) | 0.01 (0.01 to 0.02) |
| cls_none | 0.43 (0.42 to 0.44) | 0.43 (0.42 to 0.44) |
| hold100 | 0.24 (0.23 to 0.25) | 0.27 (0.26 to 0.28) |
| rm100 | 0.04 (0.04 to 0.05) | 0.06 (0.06 to 0.07) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Email Address; gate `all`; whole answer; copied at the name tokens

Median k 0.

| Edit | same (992 pairs, 534 people) | cross (1219 pairs, 626 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.01 (1.00 to 1.01) | 1.01 (1.00 to 1.01) |
| res_L13 | 0.24 (0.23 to 0.25) | 0.13 (0.12 to 0.13) |
| mlp_all | 0.63 (0.62 to 0.65) | 0.77 (0.76 to 0.77) |
| mlp_0-13 | 0.63 (0.62 to 0.65) | 0.77 (0.76 to 0.77) |
| cls_AB | 0.37 (0.35 to 0.39) | 0.55 (0.54 to 0.56) |
| cls_A | 0.37 (0.35 to 0.39) | 0.45 (0.44 to 0.46) |
| cls_B | 0.37 (0.35 to 0.39) | 0.41 (0.40 to 0.42) |
| cls_othermask | 0.45 (0.44 to 0.47) | 0.39 (0.38 to 0.40) |
| cls_web | 0.22 (0.21 to 0.24) | 0.15 (0.15 to 0.16) |
| cls_none | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| hold100 | 0.22 (0.21 to 0.24) | 0.31 (0.29 to 0.32) |
| rm100 | 0.09 (0.08 to 0.10) | 0.20 (0.19 to 0.21) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.01 to 0.01) |

## Phone Number; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (39 pairs, 30 people) | cross (120 pairs, 87 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.01) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.75 (0.69 to 0.82) | 0.85 (0.83 to 0.88) |
| mlp_0-13 | 0.76 (0.69 to 0.82) | 0.85 (0.82 to 0.88) |
| cls_AB | 0.55 (0.46 to 0.65) | 0.63 (0.58 to 0.67) |
| cls_A | 0.55 (0.46 to 0.65) | 0.51 (0.46 to 0.56) |
| cls_B | 0.55 (0.46 to 0.65) | 0.50 (0.46 to 0.53) |
| cls_othermask | 0.50 (0.43 to 0.57) | 0.40 (0.37 to 0.44) |
| cls_web | 0.15 (0.08 to 0.22) | 0.17 (0.14 to 0.21) |
| cls_none | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| hold100 | 0.29 (0.23 to 0.36) | 0.39 (0.33 to 0.44) |
| rm100 | 0.25 (0.17 to 0.34) | 0.33 (0.28 to 0.38) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.00 to 0.02) |

## Phone Number; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 3.

| Edit | same (39 pairs, 30 people) | cross (120 pairs, 87 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 1.00 (0.99 to 1.00) | 1.00 (0.99 to 1.00) |
| mlp_all | 0.98 (0.96 to 1.01) | 0.99 (0.98 to 1.00) |
| mlp_0-13 | 0.78 (0.73 to 0.82) | 0.84 (0.81 to 0.87) |
| cls_AB | 0.67 (0.54 to 0.78) | 0.75 (0.71 to 0.79) |
| cls_A | 0.67 (0.54 to 0.78) | 0.61 (0.57 to 0.64) |
| cls_B | 0.67 (0.54 to 0.78) | 0.50 (0.46 to 0.53) |
| cls_othermask | 0.42 (0.33 to 0.51) | 0.46 (0.42 to 0.49) |
| cls_web | 0.09 (0.05 to 0.14) | 0.13 (0.10 to 0.15) |
| cls_none | 0.86 (0.83 to 0.88) | 0.79 (0.77 to 0.81) |
| hold100 | 0.34 (0.27 to 0.41) | 0.35 (0.31 to 0.40) |
| rm100 | 0.17 (0.15 to 0.20) | 0.23 (0.21 to 0.26) |
| rl100 | 0.01 (-0.00 to 0.01) | 0.01 (0.01 to 0.02) |

## Phone Number; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 3.

| Edit | same (39 pairs, 30 people) | cross (120 pairs, 87 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.01) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.01) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.79 (0.70 to 0.89) | 0.92 (0.91 to 0.94) |
| mlp_0-13 | 0.79 (0.70 to 0.90) | 0.92 (0.91 to 0.94) |
| cls_AB | 0.53 (0.29 to 0.75) | 0.75 (0.72 to 0.78) |
| cls_A | 0.53 (0.29 to 0.75) | 0.57 (0.52 to 0.63) |
| cls_B | 0.53 (0.29 to 0.75) | 0.55 (0.51 to 0.59) |
| cls_othermask | 0.43 (0.32 to 0.54) | 0.36 (0.33 to 0.40) |
| cls_web | 0.17 (0.08 to 0.26) | 0.09 (0.07 to 0.12) |
| cls_none | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| hold100 | 0.28 (0.19 to 0.38) | 0.41 (0.35 to 0.48) |
| rm100 | 0.27 (0.12 to 0.44) | 0.31 (0.25 to 0.36) |
| rl100 | 0.00 (-0.01 to 0.01) | 0.01 (0.00 to 0.02) |

## Phone Number; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 2.

| Edit | same (94 pairs, 74 people) | cross (346 pairs, 241 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | -0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| mlp_all | 0.67 (0.62 to 0.72) | 0.85 (0.84 to 0.87) |
| mlp_0-13 | 0.67 (0.62 to 0.72) | 0.85 (0.84 to 0.87) |
| cls_AB | 0.51 (0.44 to 0.57) | 0.63 (0.60 to 0.65) |
| cls_A | 0.51 (0.44 to 0.57) | 0.53 (0.50 to 0.56) |
| cls_B | 0.51 (0.44 to 0.57) | 0.51 (0.48 to 0.53) |
| cls_othermask | 0.46 (0.40 to 0.51) | 0.43 (0.40 to 0.45) |
| cls_web | 0.19 (0.14 to 0.24) | 0.15 (0.13 to 0.17) |
| cls_none | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| hold100 | 0.30 (0.24 to 0.36) | 0.38 (0.35 to 0.42) |
| rm100 | 0.25 (0.20 to 0.30) | 0.33 (0.30 to 0.36) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.01 to 0.01) |

## Phone Number; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 2.

| Edit | same (94 pairs, 74 people) | cross (346 pairs, 241 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.01) |
| res_L13 | 1.00 (0.99 to 1.00) | 1.00 (1.00 to 1.00) |
| mlp_all | 0.98 (0.96 to 0.99) | 0.98 (0.97 to 0.98) |
| mlp_0-13 | 0.77 (0.72 to 0.82) | 0.85 (0.83 to 0.86) |
| cls_AB | 0.66 (0.60 to 0.73) | 0.76 (0.74 to 0.79) |
| cls_A | 0.66 (0.60 to 0.73) | 0.61 (0.58 to 0.63) |
| cls_B | 0.66 (0.60 to 0.73) | 0.49 (0.46 to 0.51) |
| cls_othermask | 0.38 (0.31 to 0.45) | 0.43 (0.41 to 0.45) |
| cls_web | 0.08 (0.05 to 0.12) | 0.13 (0.12 to 0.14) |
| cls_none | 0.85 (0.83 to 0.88) | 0.77 (0.76 to 0.78) |
| hold100 | 0.31 (0.27 to 0.35) | 0.28 (0.26 to 0.31) |
| rm100 | 0.16 (0.13 to 0.18) | 0.25 (0.23 to 0.26) |
| rl100 | 0.01 (0.00 to 0.01) | 0.01 (0.01 to 0.02) |

## Phone Number; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 2.

| Edit | same (94 pairs, 74 people) | cross (346 pairs, 241 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (0.99 to 1.01) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| mlp_all | 0.70 (0.64 to 0.76) | 0.92 (0.91 to 0.93) |
| mlp_0-13 | 0.70 (0.64 to 0.76) | 0.92 (0.91 to 0.93) |
| cls_AB | 0.50 (0.35 to 0.63) | 0.71 (0.69 to 0.74) |
| cls_A | 0.50 (0.35 to 0.63) | 0.58 (0.55 to 0.61) |
| cls_B | 0.50 (0.35 to 0.63) | 0.54 (0.52 to 0.57) |
| cls_othermask | 0.45 (0.35 to 0.55) | 0.38 (0.36 to 0.40) |
| cls_web | 0.18 (0.11 to 0.25) | 0.09 (0.07 to 0.10) |
| cls_none | 0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) |
| hold100 | 0.31 (0.21 to 0.41) | 0.39 (0.35 to 0.42) |
| rm100 | 0.25 (0.16 to 0.33) | 0.32 (0.29 to 0.35) |
| rl100 | 0.00 (-0.00 to 0.01) | 0.01 (0.01 to 0.02) |

## Email Address, plain; gate `known`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (73 pairs, 60 people) | cross (102 pairs, 80 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.21 (0.17 to 0.25) | 0.20 (0.16 to 0.24) |
| mlp_all | 0.64 (0.60 to 0.68) | 0.72 (0.69 to 0.75) |
| mlp_0-13 | 0.64 (0.60 to 0.68) | 0.72 (0.69 to 0.75) |
| cls_AB | 0.43 (0.38 to 0.48) | 0.44 (0.39 to 0.48) |
| cls_A | 0.43 (0.38 to 0.48) | 0.41 (0.37 to 0.45) |
| cls_B | 0.43 (0.38 to 0.48) | 0.36 (0.32 to 0.41) |
| cls_othermask | 0.43 (0.39 to 0.47) | 0.40 (0.37 to 0.44) |
| cls_web | 0.23 (0.19 to 0.27) | 0.23 (0.20 to 0.27) |
| cls_none | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| hold100 | 0.26 (0.22 to 0.31) | 0.32 (0.28 to 0.36) |
| rm100 | 0.11 (0.08 to 0.15) | 0.20 (0.16 to 0.23) |
| rl100 | 0.00 (0.00 to 0.00) | 0.01 (0.01 to 0.02) |

## Email Address, plain; gate `known`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (73 pairs, 60 people) | cross (102 pairs, 80 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| res_L13 | 0.78 (0.74 to 0.82) | 0.80 (0.76 to 0.84) |
| mlp_all | 0.65 (0.60 to 0.69) | 0.70 (0.66 to 0.74) |
| mlp_0-13 | 0.32 (0.28 to 0.37) | 0.44 (0.39 to 0.48) |
| cls_AB | 0.32 (0.28 to 0.36) | 0.46 (0.41 to 0.51) |
| cls_A | 0.32 (0.28 to 0.36) | 0.35 (0.30 to 0.40) |
| cls_B | 0.32 (0.28 to 0.36) | 0.24 (0.20 to 0.28) |
| cls_othermask | 0.12 (0.08 to 0.16) | 0.28 (0.23 to 0.33) |
| cls_web | 0.01 (-0.01 to 0.03) | 0.01 (-0.00 to 0.03) |
| cls_none | 0.52 (0.49 to 0.56) | 0.52 (0.48 to 0.55) |
| hold100 | 0.30 (0.26 to 0.34) | 0.35 (0.32 to 0.39) |
| rm100 | 0.06 (0.04 to 0.08) | 0.10 (0.08 to 0.12) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.01) |

## Email Address, plain; gate `known`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (73 pairs, 60 people) | cross (102 pairs, 80 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.01 (1.00 to 1.02) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.18 (0.15 to 0.21) | 0.09 (0.07 to 0.10) |
| mlp_all | 0.69 (0.65 to 0.72) | 0.82 (0.79 to 0.84) |
| mlp_0-13 | 0.68 (0.64 to 0.72) | 0.82 (0.79 to 0.84) |
| cls_AB | 0.43 (0.38 to 0.48) | 0.58 (0.54 to 0.63) |
| cls_A | 0.43 (0.38 to 0.48) | 0.51 (0.46 to 0.55) |
| cls_B | 0.43 (0.38 to 0.48) | 0.42 (0.39 to 0.45) |
| cls_othermask | 0.43 (0.38 to 0.49) | 0.39 (0.36 to 0.42) |
| cls_web | 0.21 (0.18 to 0.25) | 0.17 (0.14 to 0.19) |
| cls_none | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.00) |
| hold100 | 0.23 (0.19 to 0.27) | 0.31 (0.27 to 0.36) |
| rm100 | 0.11 (0.07 to 0.16) | 0.22 (0.18 to 0.25) |
| rl100 | 0.00 (0.00 to 0.00) | 0.01 (0.00 to 0.02) |

## Email Address, plain; gate `all`; fact token; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (98 pairs, 80 people) | cross (136 pairs, 109 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L13 | 0.21 (0.18 to 0.24) | 0.20 (0.17 to 0.23) |
| mlp_all | 0.65 (0.62 to 0.68) | 0.73 (0.70 to 0.76) |
| mlp_0-13 | 0.65 (0.61 to 0.68) | 0.73 (0.70 to 0.75) |
| cls_AB | 0.44 (0.40 to 0.47) | 0.45 (0.41 to 0.49) |
| cls_A | 0.44 (0.40 to 0.47) | 0.41 (0.37 to 0.45) |
| cls_B | 0.44 (0.40 to 0.47) | 0.38 (0.34 to 0.42) |
| cls_othermask | 0.44 (0.41 to 0.48) | 0.41 (0.37 to 0.44) |
| cls_web | 0.23 (0.20 to 0.26) | 0.24 (0.21 to 0.28) |
| cls_none | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) |
| hold100 | 0.27 (0.23 to 0.31) | 0.32 (0.28 to 0.35) |
| rm100 | 0.11 (0.08 to 0.14) | 0.19 (0.16 to 0.22) |
| rl100 | 0.00 (0.00 to 0.01) | 0.01 (0.01 to 0.02) |

## Email Address, plain; gate `all`; fact token; copied at the last token (UNDERPOWERED)

Median k 0.

| Edit | same (98 pairs, 80 people) | cross (136 pairs, 109 people) |
|---|---|---|
| res_emb | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L0 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) |
| res_L13 | 0.79 (0.75 to 0.82) | 0.81 (0.78 to 0.84) |
| mlp_all | 0.67 (0.63 to 0.70) | 0.72 (0.68 to 0.75) |
| mlp_0-13 | 0.35 (0.31 to 0.39) | 0.47 (0.43 to 0.51) |
| cls_AB | 0.34 (0.30 to 0.37) | 0.48 (0.43 to 0.53) |
| cls_A | 0.34 (0.30 to 0.37) | 0.37 (0.33 to 0.42) |
| cls_B | 0.34 (0.30 to 0.37) | 0.25 (0.21 to 0.28) |
| cls_othermask | 0.11 (0.07 to 0.15) | 0.28 (0.24 to 0.32) |
| cls_web | 0.02 (0.00 to 0.03) | 0.02 (0.01 to 0.03) |
| cls_none | 0.54 (0.51 to 0.57) | 0.52 (0.49 to 0.55) |
| hold100 | 0.29 (0.26 to 0.33) | 0.34 (0.31 to 0.37) |
| rm100 | 0.07 (0.06 to 0.10) | 0.10 (0.08 to 0.12) |
| rl100 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.01) |

## Email Address, plain; gate `all`; whole answer; copied at the name tokens (UNDERPOWERED)

Median k 0.

| Edit | same (98 pairs, 80 people) | cross (136 pairs, 109 people) |
|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| res_L0 | 1.01 (1.00 to 1.02) | 1.00 (1.00 to 1.01) |
| res_L13 | 0.17 (0.15 to 0.20) | 0.08 (0.07 to 0.10) |
| mlp_all | 0.69 (0.65 to 0.72) | 0.82 (0.80 to 0.84) |
| mlp_0-13 | 0.69 (0.65 to 0.72) | 0.82 (0.80 to 0.84) |
| cls_AB | 0.47 (0.41 to 0.51) | 0.60 (0.56 to 0.64) |
| cls_A | 0.47 (0.41 to 0.51) | 0.50 (0.46 to 0.54) |
| cls_B | 0.47 (0.41 to 0.51) | 0.44 (0.41 to 0.47) |
| cls_othermask | 0.44 (0.39 to 0.50) | 0.38 (0.35 to 0.42) |
| cls_web | 0.21 (0.18 to 0.25) | 0.16 (0.13 to 0.18) |
| cls_none | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.00) |
| hold100 | 0.25 (0.21 to 0.29) | 0.32 (0.28 to 0.35) |
| rm100 | 0.12 (0.08 to 0.16) | 0.21 (0.18 to 0.25) |
| rl100 | 0.00 (0.00 to 0.01) | 0.01 (0.00 to 0.01) |
