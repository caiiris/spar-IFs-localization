# Neuron: parts and swaps

Trained groups [0, 1, 2, 3, 4, 5]; untrained with prompts []. Mean over trained groups (range).

| Part | Whose questions | M2 pooled | M2 within layer | M3 within layer |
|---|---|---|---|---|
| act | own | 0.57 (0.56 to 0.59) | 0.60 (0.59 to 0.62) | 0.95 (0.95 to 0.95) |
| act | other | 0.49 (0.47 to 0.50) | 0.48 (0.46 to 0.50) | 0.91 (0.90 to 0.91) |
| err | own | 0.55 (0.53 to 0.56) | 0.64 (0.60 to 0.67) | 0.92 (0.89 to 0.93) |
| err | other | 0.49 (0.48 to 0.51) | 0.47 (0.45 to 0.50) | 0.88 (0.87 to 0.89) |
| joint | own | 0.64 (0.63 to 0.65) | 0.66 (0.65 to 0.67) | 0.97 (0.97 to 0.98) |
| joint | other | 0.47 (0.45 to 0.49) | 0.47 (0.45 to 0.49) | 0.94 (0.93 to 0.94) |
| |attr| | own | 0.73 (0.72 to 0.74) | 0.74 (0.73 to 0.76) | 0.94 (0.92 to 0.94) |
| |attr| | other | 0.45 (0.43 to 0.52) | 0.45 (0.42 to 0.53) | 0.81 (0.79 to 0.85) |
| wdown | none | 0.50 (0.45 to 0.52) | 0.50 (0.43 to 0.53) | 0.94 (0.93 to 0.95) |

| act from | err from | M2 pooled | M2 within layer | M3 within layer |
|---|---|---|---|---|
| own | own | 0.60 (0.59 to 0.61) | 0.64 (0.63 to 0.65) | 0.97 (0.97 to 0.97) |
| own | other | 0.57 (0.56 to 0.58) | 0.59 (0.57 to 0.60) | 0.96 (0.96 to 0.96) |
| other | own | 0.51 (0.50 to 0.52) | 0.52 (0.50 to 0.54) | 0.94 (0.94 to 0.95) |
| other | other | 0.48 (0.47 to 0.49) | 0.47 (0.45 to 0.49) | 0.93 (0.93 to 0.94) |

Split-half Spearman (X4): act 1.00, err 1.00, joint 0.99, |attr| 0.94

Decision on m2_layer: both; AUROC - 0.5: own|own +0.139, own|other +0.092, other|own +0.025, other|other -0.028
