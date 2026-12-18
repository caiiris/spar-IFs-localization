# Hybrid: parts and swaps

Trained groups [0, 3, 5]; untrained with prompts [1, 2, 4]. Mean over trained groups (range).

| Part | Whose questions | M2 pooled | M2 within layer | M3 within layer |
|---|---|---|---|---|
| act | own | 0.50 (0.41 to 0.64) |  | 0.69 (0.66 to 0.71) |
| act | other | 0.50 (0.41 to 0.63) |  | 0.68 (0.66 to 0.70) |
| act | untr | 0.50 (0.41 to 0.64) |  | 0.68 (0.65 to 0.70) |
| err | own | 0.49 (0.39 to 0.68) |  | 0.89 (0.88 to 0.90) |
| err | other | 0.51 (0.41 to 0.70) |  | 0.89 (0.88 to 0.89) |
| err | untr | 0.50 (0.40 to 0.70) |  | 0.90 (0.89 to 0.91) |
| joint | own | 0.50 (0.46 to 0.56) |  | 0.75 (0.74 to 0.79) |
| joint | other | 0.50 (0.46 to 0.56) |  | 0.75 (0.73 to 0.78) |
| joint | untr | 0.50 (0.47 to 0.55) |  | 0.76 (0.74 to 0.80) |
| |attr| | own | 0.50 (0.43 to 0.61) |  | 0.58 (0.56 to 0.60) |
| |attr| | other | 0.50 (0.44 to 0.58) |  | 0.61 (0.60 to 0.62) |
| |attr| | untr | 0.50 (0.46 to 0.53) |  | 0.61 (0.60 to 0.63) |
| wdown | none | 0.50 (0.43 to 0.54) |  | 0.90 (0.89 to 0.91) |

| act from | err from | M2 pooled | M2 within layer | M3 within layer |
|---|---|---|---|---|
| own | own | 0.50 (0.41 to 0.55) |  | 0.76 (0.75 to 0.79) |
| own | other | 0.51 (0.43 to 0.56) |  | 0.76 (0.75 to 0.79) |
| own | untr | 0.51 (0.43 to 0.56) |  | 0.77 (0.75 to 0.79) |
| other | own | 0.49 (0.40 to 0.54) |  | 0.76 (0.74 to 0.78) |
| other | other | 0.50 (0.42 to 0.56) |  | 0.76 (0.75 to 0.78) |
| other | untr | 0.50 (0.42 to 0.55) |  | 0.76 (0.75 to 0.78) |
| untr | own | 0.49 (0.40 to 0.55) |  | 0.76 (0.74 to 0.78) |
| untr | other | 0.50 (0.42 to 0.56) |  | 0.76 (0.74 to 0.78) |
| untr | untr | 0.50 (0.42 to 0.55) |  | 0.76 (0.75 to 0.78) |

Split-half Spearman (X4): act 1.00, err 1.00, joint 0.99, |attr| 0.88

Decision on m2: nothing to split (own x own within 0.05 of chance); AUROC - 0.5: own|own -0.004, own|other +0.011, other|own -0.013, other|other +0.002
