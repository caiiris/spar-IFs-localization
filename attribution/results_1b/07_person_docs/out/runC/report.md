# N2 (documents), Layer-3

People A: 298; pairs built {'same': 1650, 'cross': 1652, 'first': 89}; {'docs': 577, 'no_same_length': 13775}. Harness checks: {'own_values_max_logprob_change': 0.0, 'blocks_sum_rel_error': 8.8468581793677e-08, 'own_res_patch': 0.0, 'emb_patch_vs_a_text': 2.765655517578125e-05}.
Pairs with a gap of 2 nats or less are left out. Cells: share of the gap closed, mean over people A (95% interval over people).

## Copied at the name tokens

| Edit | same (968 pairs, 260 people) | cross (987 pairs, 257 people) | first (73 pairs, 52 people) | same against cross, Holm p |
|---|---|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 1 |
| res_L0 | 1.00 (0.99 to 1.00) | 0.99 (0.99 to 1.00) | 1.01 (0.99 to 1.02) | 1 |
| res_L4 | 0.95 (0.93 to 0.97) | 0.95 (0.93 to 0.98) | 0.99 (0.95 to 1.02) | 1 |
| res_L8 | 0.90 (0.88 to 0.93) | 0.91 (0.88 to 0.94) | 0.97 (0.95 to 1.00) | 1 |
| res_L13 | 0.02 (0.02 to 0.03) | 0.02 (0.01 to 0.03) | 0.01 (-0.00 to 0.03) | 1 |
| attn_L0 | 0.04 (0.01 to 0.07) | 0.06 (0.03 to 0.10) | 0.04 (-0.02 to 0.10) | 1 |
| mlp_all | 0.53 (0.48 to 0.58) | 0.53 (0.49 to 0.58) | 0.65 (0.56 to 0.75) | 1 |
| mlp_0-13 | 0.53 (0.48 to 0.57) | 0.53 (0.49 to 0.58) | 0.65 (0.56 to 0.75) | 1 |
| mlp_14-15 | 0.00 (0.00 to 0.00) | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) | 1 |
| cls_AB | 0.35 (0.31 to 0.39) | 0.43 (0.39 to 0.47) | 0.56 (0.46 to 0.66) | 0.035 |
| cls_A | 0.35 (0.31 to 0.39) | 0.35 (0.31 to 0.39) | 0.46 (0.36 to 0.56) | 1 |
| cls_B | 0.35 (0.31 to 0.39) | 0.16 (0.11 to 0.20) | 0.30 (0.20 to 0.39) | 2.9e-14 |
| cls_othermask | 0.23 (0.19 to 0.27) | 0.13 (0.09 to 0.17) | 0.26 (0.18 to 0.34) | 0.00028 |
| cls_web | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) | -0.00 (-0.00 to 0.00) | 1 |
| cls_none | 0.27 (0.22 to 0.32) | 0.28 (0.22 to 0.33) | 0.28 (0.17 to 0.40) | 1 |
| top10 | 0.53 (0.50 to 0.55) | 0.52 (0.50 to 0.55) | 0.57 (0.50 to 0.65) | 1 |
| hold10 | 0.21 (0.19 to 0.23) | 0.22 (0.20 to 0.24) | 0.16 (0.11 to 0.20) | 1 |
| rl10 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) | 1 |
| rm10 | 0.01 (0.00 to 0.02) | 0.01 (0.00 to 0.01) | -0.00 (-0.02 to 0.01) | 1 |
| top100 | 1.06 (1.01 to 1.11) | 1.07 (1.02 to 1.12) | 0.91 (0.81 to 1.03) | 1 |
| hold100 | 0.53 (0.49 to 0.56) | 0.57 (0.53 to 0.61) | 0.45 (0.36 to 0.55) | 1 |
| rl100 | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) | -0.00 (-0.01 to 0.00) | 1 |
| rm100 | 0.01 (-0.01 to 0.02) | 0.00 (-0.01 to 0.01) | 0.03 (-0.01 to 0.06) | 1 |
| top1000 | 1.32 (1.24 to 1.41) | 1.29 (1.22 to 1.37) | 0.94 (0.81 to 1.08) | 1 |
| hold1000 | 0.99 (0.93 to 1.05) | 1.05 (0.99 to 1.12) | 0.78 (0.67 to 0.90) | 1 |
| rl1000 | 0.01 (0.01 to 0.02) | 0.02 (0.01 to 0.02) | 0.03 (0.01 to 0.05) | 1 |
| rm1000 | -0.15 (-0.18 to -0.12) | -0.17 (-0.21 to -0.14) | -0.04 (-0.10 to 0.01) | 1 |

### By size of the gap (P5), name

| Gap (nats) | Edit | same | cross |
|---|---|---|---|
| 2 to 5 | mlp_all | 0.44 (352 pairs) | 0.47 (365 pairs) |
| 2 to 5 | cls_AB | 0.30 (352 pairs) | 0.40 (365 pairs) |
| 2 to 5 | hold100 | 0.60 (352 pairs) | 0.67 (365 pairs) |
| 2 to 5 | rm100 | -0.03 (352 pairs) | -0.03 (365 pairs) |
| 2 to 5 | res_L0 | 1.00 (352 pairs) | 1.00 (365 pairs) |
| 5 to 10 | mlp_all | 0.50 (357 pairs) | 0.53 (375 pairs) |
| 5 to 10 | cls_AB | 0.37 (357 pairs) | 0.44 (375 pairs) |
| 5 to 10 | hold100 | 0.51 (357 pairs) | 0.50 (375 pairs) |
| 5 to 10 | rm100 | 0.02 (357 pairs) | 0.02 (375 pairs) |
| 5 to 10 | res_L0 | 0.99 (357 pairs) | 1.00 (375 pairs) |
| 10 to more | mlp_all | 0.67 (259 pairs) | 0.65 (247 pairs) |
| 10 to more | cls_AB | 0.43 (259 pairs) | 0.48 (247 pairs) |
| 10 to more | hold100 | 0.42 (259 pairs) | 0.46 (247 pairs) |
| 10 to more | rm100 | 0.03 (259 pairs) | 0.02 (247 pairs) |
| 10 to more | res_L0 | 1.00 (259 pairs) | 1.00 (247 pairs) |
