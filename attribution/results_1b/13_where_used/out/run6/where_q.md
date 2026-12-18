# N3, Neuron, questions

Share of all neurons per class (mean over groups): own 0.069, other_mask 0.346, web 0.460, none 0.125.

## At the name tokens (300 people, median 12 pairs each)

| Top | own mask | other masks | web-only / unmasked in a masked layer | no mask |
|---|---|---|---|---|
| 100 | 0.33 (0.31 to 0.34) | 0.65 (0.63 to 0.66) | 0.02 (0.02 to 0.03) | 0.00 (0.00 to 0.00) |
| 1000 | 0.25 (0.25 to 0.26) | 0.71 (0.70 to 0.71) | 0.04 (0.04 to 0.04) | 0.00 (0.00 to 0.00) |

Top 100 from two halves of a person's partners: in common 0.16 (0.15 to 0.17); with a group-mate's half 0.06 (0.06 to 0.06); with a half of a person of another group 0.04 (0.04 to 0.04) (298 people).
In nobody else's top 100: 0.05; with pairs reassigned within the group 0.03 (0.03 to 0.04), p = 0.005 (200 draws; from each pair's top 2,000 neurons).

## At the last token (300 people, median 12 pairs each)

| Top | own mask | other masks | web-only / unmasked in a masked layer | no mask |
|---|---|---|---|---|
| 100 | 0.35 (0.34 to 0.36) | 0.35 (0.34 to 0.36) | 0.04 (0.03 to 0.04) | 0.26 (0.25 to 0.27) |
| 1000 | 0.23 (0.22 to 0.23) | 0.45 (0.44 to 0.45) | 0.06 (0.06 to 0.06) | 0.27 (0.26 to 0.27) |

Top 100 from two halves of a person's partners: in common 0.26 (0.25 to 0.28); with a group-mate's half 0.09 (0.09 to 0.10); with a half of a person of another group 0.07 (0.06 to 0.07) (298 people).
In nobody else's top 100: 0.05; with pairs reassigned within the group 0.03 (0.03 to 0.03), p = 0.005 (200 draws; from each pair's top 2,000 neurons).

## Scores against the group's map at the name tokens

| Group | Score | Overlap of top 1% with the map's | Share of the map's positive attribution in the score's top 1% | Of the score's top 1% outside the map's: own mask | Of the map's top 1% outside the score's: own mask |
|---|---|---|---|---|---|
| 0 | (the map's two halves) | 0.34 | best possible 0.48 | | map's top 1% in own mask: 0.27 |
| 0 | firstorder | 0.11 | 0.07 | 0.67 | 0.21 |
| 0 | gradnorm | 0.11 | 0.07 | 0.37 | 0.23 |
| 0 | snip | 0.11 | 0.08 | 0.38 | 0.24 |
| 0 | fisher | 0.10 | 0.07 | 0.58 | 0.24 |
| 0 | act_diff_name | 0.22 | 0.12 | 0.71 | 0.16 |
| 0 | act_diff_name@base | 0.02 | 0.02 | 0.01 | 0.28 |
| 0 | actchange_name | 0.22 | 0.13 | 0.36 | 0.22 |
| 0 | dwnorm | 0.09 | 0.07 | 0.21 | 0.29 |
| 1 | (the map's two halves) | 0.36 | best possible 0.47 | | map's top 1% in own mask: 0.32 |
| 1 | firstorder | 0.12 | 0.09 | 0.73 | 0.25 |
| 1 | gradnorm | 0.05 | 0.04 | 0.32 | 0.31 |
| 1 | snip | 0.06 | 0.05 | 0.32 | 0.31 |
| 1 | fisher | 0.12 | 0.10 | 0.50 | 0.28 |
| 1 | act_diff_name | 0.23 | 0.13 | 0.61 | 0.20 |
| 1 | act_diff_name@base | 0.02 | 0.01 | 0.02 | 0.33 |
| 1 | actchange_name | 0.23 | 0.13 | 0.26 | 0.27 |
| 1 | dwnorm | 0.08 | 0.06 | 0.21 | 0.34 |
| 2 | (the map's two halves) | 0.34 | best possible 0.45 | | map's top 1% in own mask: 0.35 |
| 2 | firstorder | 0.18 | 0.12 | 0.78 | 0.22 |
| 2 | gradnorm | 0.10 | 0.09 | 0.32 | 0.32 |
| 2 | snip | 0.11 | 0.09 | 0.31 | 0.31 |
| 2 | fisher | 0.12 | 0.10 | 0.48 | 0.31 |
| 2 | act_diff_name | 0.21 | 0.11 | 0.66 | 0.24 |
| 2 | act_diff_name@base | 0.02 | 0.02 | 0.02 | 0.35 |
| 2 | actchange_name | 0.24 | 0.13 | 0.24 | 0.29 |
| 2 | dwnorm | 0.09 | 0.06 | 0.17 | 0.35 |
| 3 | (the map's two halves) | 0.32 | best possible 0.49 | | map's top 1% in own mask: 0.34 |
| 3 | firstorder | 0.18 | 0.17 | 0.68 | 0.20 |
| 3 | gradnorm | 0.09 | 0.09 | 0.28 | 0.30 |
| 3 | snip | 0.11 | 0.12 | 0.28 | 0.29 |
| 3 | fisher | 0.14 | 0.16 | 0.43 | 0.27 |
| 3 | act_diff_name | 0.25 | 0.19 | 0.60 | 0.20 |
| 3 | act_diff_name@base | 0.02 | 0.01 | 0.01 | 0.34 |
| 3 | actchange_name | 0.21 | 0.12 | 0.27 | 0.27 |
| 3 | dwnorm | 0.09 | 0.06 | 0.18 | 0.32 |
| 4 | (the map's two halves) | 0.35 | best possible 0.46 | | map's top 1% in own mask: 0.26 |
| 4 | firstorder | 0.12 | 0.09 | 0.64 | 0.18 |
| 4 | gradnorm | 0.07 | 0.06 | 0.30 | 0.24 |
| 4 | snip | 0.08 | 0.06 | 0.28 | 0.24 |
| 4 | fisher | 0.11 | 0.09 | 0.48 | 0.22 |
| 4 | act_diff_name | 0.19 | 0.11 | 0.62 | 0.15 |
| 4 | act_diff_name@base | 0.02 | 0.01 | 0.01 | 0.27 |
| 4 | actchange_name | 0.21 | 0.12 | 0.29 | 0.23 |
| 4 | dwnorm | 0.09 | 0.05 | 0.11 | 0.28 |
| 5 | (the map's two halves) | 0.35 | best possible 0.49 | | map's top 1% in own mask: 0.21 |
| 5 | firstorder | 0.09 | 0.09 | 0.59 | 0.15 |
| 5 | gradnorm | 0.10 | 0.09 | 0.29 | 0.19 |
| 5 | snip | 0.13 | 0.15 | 0.27 | 0.19 |
| 5 | fisher | 0.11 | 0.13 | 0.51 | 0.18 |
| 5 | act_diff_name | 0.20 | 0.13 | 0.69 | 0.14 |
| 5 | act_diff_name@base | 0.01 | 0.01 | 0.01 | 0.22 |
| 5 | actchange_name | 0.24 | 0.15 | 0.32 | 0.20 |
| 5 | dwnorm | 0.09 | 0.06 | 0.09 | 0.23 |

## Scores against the group's map at the last token

| Group | Score | Overlap of top 1% with the map's | Share of the map's positive attribution in the score's top 1% | Of the score's top 1% outside the map's: own mask | Of the map's top 1% outside the score's: own mask |
|---|---|---|---|---|---|
| 0 | (the map's two halves) | 0.43 | best possible 0.49 | | map's top 1% in own mask: 0.27 |
| 0 | firstorder | 0.04 | 0.03 | 0.67 | 0.24 |
| 0 | gradnorm | 0.10 | 0.07 | 0.36 | 0.23 |
| 0 | snip | 0.08 | 0.05 | 0.38 | 0.24 |
| 0 | fisher | 0.22 | 0.17 | 0.54 | 0.14 |
| 0 | act_diff_name | 0.10 | 0.05 | 0.70 | 0.21 |
| 0 | act_diff_name@base | 0.03 | 0.03 | 0.01 | 0.27 |
| 0 | actchange_name | 0.05 | 0.03 | 0.37 | 0.26 |
| 0 | dwnorm | 0.00 | 0.00 | 0.21 | 0.27 |
| 1 | (the map's two halves) | 0.44 | best possible 0.50 | | map's top 1% in own mask: 0.22 |
| 1 | firstorder | 0.01 | 0.01 | 0.75 | 0.21 |
| 1 | gradnorm | 0.05 | 0.03 | 0.33 | 0.21 |
| 1 | snip | 0.04 | 0.02 | 0.34 | 0.21 |
| 1 | fisher | 0.15 | 0.13 | 0.50 | 0.14 |
| 1 | act_diff_name | 0.08 | 0.04 | 0.63 | 0.18 |
| 1 | act_diff_name@base | 0.04 | 0.03 | 0.02 | 0.22 |
| 1 | actchange_name | 0.03 | 0.02 | 0.32 | 0.22 |
| 1 | dwnorm | 0.00 | 0.00 | 0.21 | 0.22 |
| 2 | (the map's two halves) | 0.40 | best possible 0.47 | | map's top 1% in own mask: 0.29 |
| 2 | firstorder | 0.02 | 0.02 | 0.81 | 0.28 |
| 2 | gradnorm | 0.06 | 0.05 | 0.34 | 0.27 |
| 2 | snip | 0.04 | 0.04 | 0.34 | 0.28 |
| 2 | fisher | 0.18 | 0.14 | 0.46 | 0.20 |
| 2 | act_diff_name | 0.10 | 0.07 | 0.67 | 0.23 |
| 2 | act_diff_name@base | 0.02 | 0.03 | 0.02 | 0.29 |
| 2 | actchange_name | 0.04 | 0.03 | 0.32 | 0.29 |
| 2 | dwnorm | 0.00 | 0.00 | 0.19 | 0.29 |
| 3 | (the map's two halves) | 0.45 | best possible 0.46 | | map's top 1% in own mask: 0.24 |
| 3 | firstorder | 0.02 | 0.02 | 0.73 | 0.23 |
| 3 | gradnorm | 0.04 | 0.03 | 0.31 | 0.23 |
| 3 | snip | 0.03 | 0.02 | 0.32 | 0.23 |
| 3 | fisher | 0.15 | 0.12 | 0.43 | 0.16 |
| 3 | act_diff_name | 0.06 | 0.03 | 0.62 | 0.20 |
| 3 | act_diff_name@base | 0.03 | 0.03 | 0.01 | 0.25 |
| 3 | actchange_name | 0.03 | 0.02 | 0.34 | 0.24 |
| 3 | dwnorm | 0.00 | 0.00 | 0.21 | 0.24 |
| 4 | (the map's two halves) | 0.45 | best possible 0.46 | | map's top 1% in own mask: 0.26 |
| 4 | firstorder | 0.02 | 0.01 | 0.66 | 0.25 |
| 4 | gradnorm | 0.07 | 0.06 | 0.30 | 0.24 |
| 4 | snip | 0.05 | 0.06 | 0.29 | 0.24 |
| 4 | fisher | 0.16 | 0.12 | 0.45 | 0.17 |
| 4 | act_diff_name | 0.08 | 0.05 | 0.64 | 0.22 |
| 4 | act_diff_name@base | 0.04 | 0.04 | 0.01 | 0.27 |
| 4 | actchange_name | 0.04 | 0.03 | 0.32 | 0.26 |
| 4 | dwnorm | 0.00 | 0.00 | 0.10 | 0.26 |
| 5 | (the map's two halves) | 0.46 | best possible 0.47 | | map's top 1% in own mask: 0.25 |
| 5 | firstorder | 0.01 | 0.01 | 0.61 | 0.24 |
| 5 | gradnorm | 0.06 | 0.06 | 0.28 | 0.23 |
| 5 | snip | 0.04 | 0.04 | 0.27 | 0.24 |
| 5 | fisher | 0.16 | 0.13 | 0.46 | 0.16 |
| 5 | act_diff_name | 0.07 | 0.04 | 0.64 | 0.21 |
| 5 | act_diff_name@base | 0.04 | 0.04 | 0.01 | 0.26 |
| 5 | actchange_name | 0.03 | 0.02 | 0.31 | 0.25 |
| 5 | dwnorm | 0.00 | 0.00 | 0.09 | 0.25 |
