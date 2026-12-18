# N3, Neuron, documents

Share of all neurons per class (mean over groups): own 0.069, other_mask 0.346, web 0.460, none 0.125.

## At the name tokens (295 people, median 12 pairs each)

| Top | own mask | other masks | web-only / unmasked in a masked layer | no mask |
|---|---|---|---|---|
| 100 | 0.32 (0.30 to 0.34) | 0.67 (0.65 to 0.69) | 0.01 (0.01 to 0.02) | 0.00 (0.00 to 0.00) |
| 1000 | 0.23 (0.22 to 0.24) | 0.72 (0.71 to 0.73) | 0.04 (0.04 to 0.05) | 0.00 (0.00 to 0.00) |

Top 100 from two halves of a person's partners: in common 0.21 (0.20 to 0.23); with a group-mate's half 0.07 (0.07 to 0.08); with a half of a person of another group 0.06 (0.05 to 0.06) (292 people).
In nobody else's top 100: 0.06; with pairs reassigned within the group 0.05 (0.04 to 0.05), p = 0.005 (200 draws; from each pair's top 2,000 neurons).

## Scores against the group's map at the name tokens

| Group | Score | Overlap of top 1% with the map's | Share of the map's positive attribution in the score's top 1% | Of the score's top 1% outside the map's: own mask | Of the map's top 1% outside the score's: own mask |
|---|---|---|---|---|---|
| 0 | (the map's two halves) | 0.37 | best possible 0.51 | | map's top 1% in own mask: 0.31 |
| 0 | firstorder | 0.12 | 0.11 | 0.65 | 0.23 |
| 0 | gradnorm | 0.10 | 0.09 | 0.36 | 0.26 |
| 0 | snip | 0.10 | 0.10 | 0.37 | 0.27 |
| 0 | fisher | 0.09 | 0.08 | 0.57 | 0.27 |
| 0 | act_diff_name | 0.22 | 0.15 | 0.68 | 0.17 |
| 0 | act_diff_name@base | 0.01 | 0.00 | 0.02 | 0.31 |
| 0 | actchange_name | 0.24 | 0.19 | 0.30 | 0.20 |
| 0 | dwnorm | 0.10 | 0.11 | 0.20 | 0.31 |
| 1 | (the map's two halves) | 0.35 | best possible 0.52 | | map's top 1% in own mask: 0.27 |
| 1 | firstorder | 0.12 | 0.10 | 0.73 | 0.19 |
| 1 | gradnorm | 0.06 | 0.06 | 0.32 | 0.25 |
| 1 | snip | 0.07 | 0.07 | 0.32 | 0.25 |
| 1 | fisher | 0.09 | 0.08 | 0.50 | 0.23 |
| 1 | act_diff_name | 0.19 | 0.12 | 0.60 | 0.16 |
| 1 | act_diff_name@base | 0.01 | 0.01 | 0.02 | 0.27 |
| 1 | actchange_name | 0.21 | 0.15 | 0.25 | 0.19 |
| 1 | dwnorm | 0.09 | 0.09 | 0.20 | 0.28 |
| 2 | (the map's two halves) | 0.32 | best possible 0.51 | | map's top 1% in own mask: 0.21 |
| 2 | firstorder | 0.14 | 0.09 | 0.80 | 0.10 |
| 2 | gradnorm | 0.09 | 0.07 | 0.32 | 0.17 |
| 2 | snip | 0.11 | 0.08 | 0.32 | 0.17 |
| 2 | fisher | 0.09 | 0.06 | 0.49 | 0.17 |
| 2 | act_diff_name | 0.16 | 0.10 | 0.65 | 0.09 |
| 2 | act_diff_name@base | 0.01 | 0.01 | 0.02 | 0.21 |
| 2 | actchange_name | 0.18 | 0.12 | 0.24 | 0.12 |
| 2 | dwnorm | 0.10 | 0.09 | 0.19 | 0.22 |
| 3 | (the map's two halves) | 0.33 | best possible 0.59 | | map's top 1% in own mask: 0.24 |
| 3 | firstorder | 0.13 | 0.12 | 0.71 | 0.14 |
| 3 | gradnorm | 0.09 | 0.10 | 0.30 | 0.21 |
| 3 | snip | 0.12 | 0.11 | 0.32 | 0.21 |
| 3 | fisher | 0.10 | 0.09 | 0.47 | 0.21 |
| 3 | act_diff_name | 0.19 | 0.14 | 0.64 | 0.15 |
| 3 | act_diff_name@base | 0.01 | 0.00 | 0.01 | 0.24 |
| 3 | actchange_name | 0.19 | 0.15 | 0.30 | 0.17 |
| 3 | dwnorm | 0.12 | 0.14 | 0.19 | 0.23 |
| 4 | (the map's two halves) | 0.38 | best possible 0.55 | | map's top 1% in own mask: 0.29 |
| 4 | firstorder | 0.14 | 0.15 | 0.63 | 0.19 |
| 4 | gradnorm | 0.09 | 0.07 | 0.29 | 0.25 |
| 4 | snip | 0.10 | 0.10 | 0.26 | 0.25 |
| 4 | fisher | 0.09 | 0.08 | 0.48 | 0.25 |
| 4 | act_diff_name | 0.16 | 0.10 | 0.61 | 0.18 |
| 4 | act_diff_name@base | 0.00 | 0.00 | 0.01 | 0.29 |
| 4 | actchange_name | 0.19 | 0.16 | 0.24 | 0.20 |
| 4 | dwnorm | 0.12 | 0.13 | 0.08 | 0.29 |
| 5 | (the map's two halves) | 0.33 | best possible 0.53 | | map's top 1% in own mask: 0.29 |
| 5 | firstorder | 0.18 | 0.16 | 0.55 | 0.16 |
| 5 | gradnorm | 0.11 | 0.10 | 0.26 | 0.25 |
| 5 | snip | 0.13 | 0.12 | 0.24 | 0.25 |
| 5 | fisher | 0.11 | 0.12 | 0.49 | 0.25 |
| 5 | act_diff_name | 0.21 | 0.15 | 0.62 | 0.15 |
| 5 | act_diff_name@base | 0.00 | 0.00 | 0.01 | 0.29 |
| 5 | actchange_name | 0.24 | 0.16 | 0.22 | 0.20 |
| 5 | dwnorm | 0.10 | 0.07 | 0.09 | 0.30 |
