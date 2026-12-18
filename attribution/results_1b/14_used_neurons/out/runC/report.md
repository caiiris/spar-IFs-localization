# N6, Layer-3: one neuron at a time

Change of the group's mean answer loss (nats), mean over the sampled neurons of the class (and the largest).

| Group | Class | Neurons | reset@0.05 | reset@0.25 | mean |
|---|---|---|---|---|---|
| 0 | own | 150 | -0.00000 (+0.0003) | +0.00004 (+0.0015) | -0.00003 (+0.0089) |
| 0 | other | 150 | +0.00000 (+0.0003) | +0.00003 (+0.0009) | +0.00004 (+0.0048) |
| 3 | own | 150 | +0.00001 (+0.0005) | +0.00005 (+0.0022) | +0.00012 (+0.0043) |
| 3 | other | 150 | +0.00001 (+0.0003) | +0.00004 (+0.0015) | +0.00022 (+0.0040) |
| 5 | own | 150 | +0.00000 (+0.0002) | +0.00003 (+0.0011) | +0.00015 (+0.0043) |
| 5 | other | 150 | +0.00000 (+0.0002) | +0.00002 (+0.0011) | +0.00022 (+0.0102) |

## Does one neuron's effect tell the group's neurons from the others? (AUROC, own mask against the class; chance 0.50)

| Group | Against | reset@0.05 | reset@0.25 | mean | firstorder | gradnorm | snip | fisher |
|---|---|---|---|---|---|---|---|---|
| 0 | other | 0.50 | 0.50 | 0.48 | 0.65 | 0.58 | 0.57 | 0.55 |
| 3 | other | 0.50 | 0.50 | 0.47 | 0.65 | 0.41 | 0.43 | 0.45 |
| 5 | other | 0.49 | 0.50 | 0.52 | 0.68 | 0.36 | 0.36 | 0.48 |

## Rank correlation between the measures, over the sampled neurons of the group's own mask (mean over groups)

| | reset@0.05 | reset@0.25 | mean | firstorder | gradnorm | snip | fisher | actchange_last | act_diff_last |
|---|---|---|---|---|---|---|---|---|---|
| reset@0.05 | 1.00 | 0.97 | 0.35 | 0.23 | 0.03 | 0.03 | 0.06 | -0.02 | 0.06 |
| reset@0.25 | 0.97 | 1.00 | 0.39 | 0.23 | 0.07 | 0.07 | 0.10 | -0.00 | 0.06 |
| mean | 0.35 | 0.39 | 1.00 | 0.16 | 0.05 | 0.04 | 0.01 | -0.02 | 0.07 |
| firstorder | 0.23 | 0.23 | 0.16 | 1.00 | 0.17 | 0.19 | 0.23 | 0.10 | 0.12 |
| gradnorm | 0.03 | 0.07 | 0.05 | 0.17 | 1.00 | 0.98 | 0.67 | 0.12 | 0.05 |
| snip | 0.03 | 0.07 | 0.04 | 0.19 | 0.98 | 1.00 | 0.71 | 0.14 | 0.07 |
| fisher | 0.06 | 0.10 | 0.01 | 0.23 | 0.67 | 0.71 | 1.00 | 0.42 | 0.06 |
| actchange_last | -0.02 | -0.00 | -0.02 | 0.10 | 0.12 | 0.14 | 0.42 | 1.00 | 0.05 |
| act_diff_last | 0.06 | 0.06 | 0.07 | 0.12 | 0.05 | 0.07 | 0.06 | 0.05 | 1.00 |
