# 32_reset_name: damage against the share of the reset neurons inside the group's mask, person by person (written by `lab1b/window8_summary.py: name_inmask`, CPU)

For each person the 100 scored neurons are reset. `in-mask share`: how many of the 100 are in the person's group's mask. Spearman correlation over people between that share
and the rise in loss (nats) of each set of prompts, with a 95% bootstrap interval over people; then the mean rise for the people in the lowest, middle and highest third of the share.
This is observational: people differ in more than the share. The direct test is the `--split` run (reset the in-mask and the outside neurons separately).

## Neuron

### Score: gradient norm. In-mask share: mean 0.67, range 0.13 to 0.91, thirds cut at 0.64 and 0.78

| Prompts | People | Spearman with the in-mask share | Lowest third | Middle third | Highest third |
|---|---|---|---|---|---|
| the person | 120 | +0.13 (-0.05 to +0.31) | 3.08 (2.70 to 3.47) n=43 | 3.45 (3.05 to 3.88) n=38 | 3.58 (3.22 to 3.95) n=39 |
| same last name | 61 | -0.33 (-0.55 to -0.08) | 2.35 (1.81 to 2.88) n=23 | 2.04 (1.53 to 2.53) n=19 | 1.46 (0.84 to 2.13) n=19 |
| same last name, above the random reset | 61 | -0.31 (-0.54 to -0.04) | 2.06 (1.48 to 2.63) n=23 | 1.70 (1.21 to 2.18) n=19 | 1.31 (0.69 to 1.95) n=19 |
| same first name | 79 | -0.05 (-0.29 to +0.18) | 0.77 (0.41 to 1.16) n=29 | 0.56 (0.32 to 0.82) n=24 | 0.53 (0.24 to 0.86) n=26 |
| group-mates sharing no name | 120 | +0.49 (+0.33 to +0.63) | 1.11 (0.91 to 1.32) n=43 | 1.39 (1.23 to 1.55) n=38 | 1.71 (1.55 to 1.88) n=39 |
| same last name ÷ the person (ratio of means) | 61 | | 0.70 (0.49 to 0.96) | 0.56 (0.46 to 0.66) | 0.39 (0.23 to 0.58) |

### Score: first-order. In-mask share: mean 0.71, range 0.11 to 0.96, thirds cut at 0.66 and 0.82

| Prompts | People | Spearman with the in-mask share | Lowest third | Middle third | Highest third |
|---|---|---|---|---|---|
| the person | 120 | -0.06 (-0.25 to +0.14) | 2.64 (2.28 to 3.03) n=41 | 2.86 (2.49 to 3.28) n=40 | 2.51 (2.06 to 2.97) n=39 |
| same last name | 61 | -0.29 (-0.51 to -0.03) | 2.48 (1.93 to 2.99) n=27 | 2.04 (1.38 to 2.74) n=21 | 1.45 (0.77 to 2.16) n=13 |
| same last name, above the random reset | 61 | -0.29 (-0.51 to -0.04) | 2.14 (1.66 to 2.60) n=27 | 1.81 (1.14 to 2.56) n=21 | 1.27 (0.55 to 2.01) n=13 |
| same first name | 79 | -0.18 (-0.41 to +0.06) | 0.71 (0.41 to 1.07) n=31 | 0.80 (0.45 to 1.18) n=24 | 0.34 (0.17 to 0.52) n=24 |
| group-mates sharing no name | 120 | +0.14 (-0.06 to +0.32) | 0.85 (0.72 to 1.00) n=41 | 0.80 (0.74 to 0.85) n=40 | 0.90 (0.82 to 0.99) n=39 |
| same last name ÷ the person (ratio of means) | 61 | | 0.84 (0.65 to 1.06) | 0.70 (0.44 to 1.03) | 0.44 (0.24 to 0.64) |

## Layer-3

### Score: gradient norm. In-mask share: mean 0.12, range 0.01 to 0.28, thirds cut at 0.08 and 0.15

| Prompts | People | Spearman with the in-mask share | Lowest third | Middle third | Highest third |
|---|---|---|---|---|---|
| the person | 60 | +0.28 (+0.01 to +0.51) | 0.20 (0.10 to 0.31) n=20 | 0.38 (0.25 to 0.53) n=23 | 0.34 (0.20 to 0.50) n=17 |
| same last name | 25 | +0.34 (-0.01 to +0.60) | 0.04 (0.02 to 0.06) n=9 | 0.08 (-0.00 to 0.18) n=7 | 0.07 (0.04 to 0.11) n=9 |
| same last name, above the random reset | 25 | +0.31 (-0.04 to +0.61) | 0.03 (0.01 to 0.05) n=9 | 0.08 (-0.01 to 0.18) n=7 | 0.06 (0.02 to 0.10) n=9 |
| same first name | 40 | +0.36 (+0.01 to +0.61) | 0.04 (0.00 to 0.11) n=14 | 0.02 (-0.01 to 0.05) n=15 | 0.09 (0.05 to 0.12) n=11 |
| group-mates sharing no name | 60 | +0.44 (+0.20 to +0.65) | 0.01 (0.00 to 0.01) n=20 | 0.02 (0.01 to 0.04) n=23 | 0.06 (0.03 to 0.10) n=17 |
| same last name ÷ the person (ratio of means) | 25 | | 0.15 (0.10 to 0.32) | 0.19 (-0.00 to 0.66) | 0.27 (0.10 to 0.72) |

### Score: first-order. In-mask share: mean 0.20, range 0.04 to 0.44, thirds cut at 0.16 and 0.24

| Prompts | People | Spearman with the in-mask share | Lowest third | Middle third | Highest third |
|---|---|---|---|---|---|
| the person | 60 | +0.18 (-0.09 to +0.42) | 0.36 (0.24 to 0.48) n=22 | 0.71 (0.51 to 0.92) n=18 | 0.45 (0.33 to 0.60) n=20 |
| same last name | 25 | +0.33 (-0.13 to +0.67) | 0.05 (0.02 to 0.10) n=9 | 0.10 (0.03 to 0.22) n=8 | 0.12 (0.07 to 0.17) n=8 |
| same last name, above the random reset | 25 | +0.30 (-0.14 to +0.64) | 0.05 (0.01 to 0.10) n=9 | 0.09 (0.01 to 0.20) n=8 | 0.11 (0.06 to 0.15) n=8 |
| same first name | 40 | +0.19 (-0.14 to +0.51) | 0.06 (0.02 to 0.12) n=14 | 0.04 (0.01 to 0.06) n=12 | 0.08 (0.04 to 0.12) n=14 |
| group-mates sharing no name | 60 | +0.43 (+0.20 to +0.61) | 0.02 (0.01 to 0.04) n=22 | 0.03 (0.01 to 0.04) n=18 | 0.06 (0.04 to 0.08) n=20 |
| same last name ÷ the person (ratio of means) | 25 | | 0.11 (0.04 to 0.21) | 0.12 (0.03 to 0.35) | 0.23 (0.09 to 0.56) |

## Hybrid

### Score: gradient norm. In-mask share: mean 0.16, range 0.02 to 0.31, thirds cut at 0.13 and 0.19

| Prompts | People | Spearman with the in-mask share | Lowest third | Middle third | Highest third |
|---|---|---|---|---|---|
| the person | 60 | +0.40 (+0.15 to +0.62) | 0.71 (0.55 to 0.91) n=20 | 1.07 (0.88 to 1.27) n=20 | 1.26 (0.96 to 1.58) n=20 |
| same last name | 25 | +0.24 (-0.20 to +0.65) | 0.23 (0.11 to 0.38) n=8 | 0.43 (0.21 to 0.62) n=6 | 0.27 (0.16 to 0.37) n=11 |
| same last name, above the random reset | 25 | +0.23 (-0.20 to +0.59) | 0.18 (0.05 to 0.35) n=8 | 0.36 (0.14 to 0.58) n=6 | 0.23 (0.11 to 0.33) n=11 |
| same first name | 40 | +0.07 (-0.28 to +0.39) | 0.14 (0.06 to 0.24) n=13 | 0.10 (0.02 to 0.21) n=12 | 0.21 (0.08 to 0.39) n=15 |
| group-mates sharing no name | 60 | +0.50 (+0.27 to +0.68) | 0.07 (0.04 to 0.09) n=20 | 0.10 (0.07 to 0.13) n=20 | 0.17 (0.12 to 0.22) n=20 |
| same last name ÷ the person (ratio of means) | 25 | | 0.25 (0.12 to 0.45) | 0.32 (0.15 to 0.53) | 0.23 (0.12 to 0.38) |

### Score: first-order. In-mask share: mean 0.28, range 0.09 to 0.40, thirds cut at 0.25 and 0.32

| Prompts | People | Spearman with the in-mask share | Lowest third | Middle third | Highest third |
|---|---|---|---|---|---|
| the person | 60 | +0.29 (+0.04 to +0.52) | 1.10 (0.83 to 1.38) n=20 | 1.35 (1.14 to 1.56) n=22 | 1.57 (1.27 to 1.92) n=18 |
| same last name | 25 | +0.16 (-0.25 to +0.62) | 0.40 (0.12 to 0.73) n=6 | 0.31 (0.16 to 0.51) n=11 | 0.49 (0.32 to 0.68) n=8 |
| same last name, above the random reset | 25 | +0.15 (-0.27 to +0.58) | 0.35 (0.04 to 0.68) n=6 | 0.26 (0.07 to 0.48) n=11 | 0.43 (0.25 to 0.63) n=8 |
| same first name | 40 | +0.16 (-0.15 to +0.45) | 0.12 (0.05 to 0.21) n=10 | 0.28 (0.11 to 0.48) n=17 | 0.23 (0.14 to 0.34) n=13 |
| group-mates sharing no name | 60 | +0.50 (+0.27 to +0.69) | 0.09 (0.06 to 0.11) n=20 | 0.14 (0.10 to 0.17) n=22 | 0.22 (0.17 to 0.28) n=18 |
| same last name ÷ the person (ratio of means) | 25 | | 0.26 (0.09 to 0.54) | 0.22 (0.10 to 0.37) | 0.28 (0.16 to 0.44) |

