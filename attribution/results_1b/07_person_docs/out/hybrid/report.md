# N2 (documents), Hybrid

People A: 298; pairs built {'same': 1650, 'cross': 1652, 'first': 89}; {'docs': 577, 'no_same_length': 13775}. Harness checks: {'own_values_max_logprob_change': 0.0, 'blocks_sum_rel_error': 8.15367044992854e-08, 'own_res_patch': 0.0, 'emb_patch_vs_a_text': 5.7220458984375e-06}.
Pairs with a gap of 2 nats or less are left out. Cells: share of the gap closed, mean over people A (95% interval over people).

## Copied at the name tokens

| Edit | same (600 pairs, 218 people) | cross (558 pairs, 207 people) | first (61 pairs, 45 people) | same against cross, Holm p |
|---|---|---|---|---|
| res_emb | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 1 |
| res_L0 | 0.99 (0.97 to 1.00) | 0.98 (0.96 to 0.99) | 0.98 (0.95 to 1.02) | 1 |
| res_L4 | 0.87 (0.84 to 0.91) | 0.85 (0.81 to 0.90) | 0.93 (0.85 to 1.00) | 1 |
| res_L8 | 0.78 (0.73 to 0.82) | 0.78 (0.73 to 0.82) | 0.91 (0.81 to 1.00) | 1 |
| res_L13 | 0.10 (0.08 to 0.13) | 0.11 (0.08 to 0.13) | 0.02 (-0.00 to 0.05) | 1 |
| attn_L0 | 0.05 (-0.01 to 0.10) | 0.03 (-0.03 to 0.09) | -0.03 (-0.14 to 0.08) | 1 |
| mlp_all | 0.50 (0.43 to 0.56) | 0.44 (0.34 to 0.54) | 0.69 (0.54 to 0.82) | 1 |
| mlp_0-13 | 0.49 (0.43 to 0.56) | 0.44 (0.33 to 0.53) | 0.68 (0.54 to 0.82) | 1 |
| mlp_14-15 | 0.01 (0.01 to 0.02) | 0.01 (0.01 to 0.02) | 0.00 (-0.00 to 0.01) | 1 |
| cls_AB | 0.10 (0.02 to 0.17) | -0.02 (-0.11 to 0.07) | 0.26 (0.05 to 0.44) | 1 |
| cls_A | 0.10 (0.02 to 0.17) | 0.03 (-0.07 to 0.11) | 0.20 (-0.01 to 0.37) | 1 |
| cls_B | 0.10 (0.02 to 0.17) | -0.02 (-0.12 to 0.06) | 0.22 (0.02 to 0.36) | 0.5 |
| cls_othermask | -0.04 (-0.13 to 0.04) | -0.06 (-0.16 to 0.02) | 0.23 (0.07 to 0.37) | 1 |
| cls_web | -0.53 (-0.69 to -0.38) | -0.58 (-0.77 to -0.41) | 0.09 (-0.21 to 0.33) | 1 |
| cls_none | 0.19 (0.12 to 0.26) | 0.19 (0.10 to 0.28) | 0.36 (0.24 to 0.48) | 1 |
| top10 | 0.65 (0.61 to 0.70) | 0.65 (0.61 to 0.71) | 0.72 (0.61 to 0.85) | 1 |
| hold10 | 0.29 (0.26 to 0.33) | 0.31 (0.27 to 0.34) | 0.34 (0.25 to 0.45) | 1 |
| rl10 | -0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) | 1 |
| rm10 | 0.01 (-0.00 to 0.03) | 0.00 (-0.01 to 0.02) | 0.01 (-0.02 to 0.04) | 1 |
| top100 | 1.06 (0.99 to 1.14) | 1.06 (0.99 to 1.15) | 0.94 (0.78 to 1.14) | 1 |
| hold100 | 0.64 (0.59 to 0.70) | 0.65 (0.58 to 0.71) | 0.60 (0.48 to 0.73) | 1 |
| rl100 | 0.00 (-0.00 to 0.00) | 0.00 (-0.00 to 0.00) | 0.01 (0.00 to 0.01) | 1 |
| rm100 | -0.01 (-0.04 to 0.02) | -0.02 (-0.05 to 0.01) | -0.00 (-0.08 to 0.07) | 1 |
| top1000 | 1.48 (1.37 to 1.60) | 1.48 (1.36 to 1.61) | 1.16 (0.91 to 1.47) | 1 |
| hold1000 | 1.10 (1.01 to 1.21) | 1.18 (1.06 to 1.30) | 0.90 (0.73 to 1.09) | 1 |
| rl1000 | 0.01 (0.00 to 0.03) | 0.01 (-0.00 to 0.03) | 0.03 (-0.01 to 0.06) | 1 |
| rm1000 | -0.22 (-0.28 to -0.16) | -0.24 (-0.29 to -0.19) | -0.18 (-0.31 to -0.07) | 1 |

### By size of the gap (P5), name

| Gap (nats) | Edit | same | cross |
|---|---|---|---|
| 2 to 5 | mlp_all | 0.43 (305 pairs) | 0.29 (277 pairs) |
| 2 to 5 | cls_AB | -0.03 (305 pairs) | -0.26 (277 pairs) |
| 2 to 5 | hold100 | 0.70 (305 pairs) | 0.67 (277 pairs) |
| 2 to 5 | rm100 | -0.06 (305 pairs) | -0.08 (277 pairs) |
| 2 to 5 | res_L0 | 0.98 (305 pairs) | 0.97 (277 pairs) |
| 5 to 10 | mlp_all | 0.45 (182 pairs) | 0.42 (167 pairs) |
| 5 to 10 | cls_AB | 0.02 (182 pairs) | 0.01 (167 pairs) |
| 5 to 10 | hold100 | 0.55 (182 pairs) | 0.61 (167 pairs) |
| 5 to 10 | rm100 | 0.02 (182 pairs) | 0.03 (167 pairs) |
| 5 to 10 | res_L0 | 0.98 (182 pairs) | 1.00 (167 pairs) |
| 10 to more | mlp_all | 0.70 (113 pairs) | 0.70 (114 pairs) |
| 10 to more | cls_AB | 0.31 (113 pairs) | 0.18 (114 pairs) |
| 10 to more | hold100 | 0.53 (113 pairs) | 0.57 (114 pairs) |
| 10 to more | rm100 | 0.08 (113 pairs) | 0.05 (114 pairs) |
| 10 to more | res_L0 | 0.99 (113 pairs) | 1.00 (114 pairs) |
