# N3, Layer-3, questions

Share of all neurons per class (mean over groups): own 0.188, other_mask 0.375, web 0.000, none 0.438.

## At the name tokens (300 people, median 12 pairs each)

| Top | own mask | other masks | web-only / unmasked in a masked layer | no mask |
|---|---|---|---|---|
| 100 | 0.17 (0.16 to 0.18) | 0.31 (0.30 to 0.32) | 0.00 (0.00 to 0.00) | 0.52 (0.51 to 0.54) |
| 1000 | 0.12 (0.12 to 0.13) | 0.24 (0.23 to 0.25) | 0.00 (0.00 to 0.00) | 0.64 (0.63 to 0.65) |

Top 100 from two halves of a person's partners: in common 0.14 (0.13 to 0.14); with a group-mate's half 0.04 (0.04 to 0.04); with a half of a person of another group 0.04 (0.04 to 0.04) (293 people).
In nobody else's top 100: 0.19; with pairs reassigned within the group 0.12 (0.12 to 0.12), p = 0.005 (200 draws; from each pair's top 2,000 neurons).

## At the last token (300 people, median 12 pairs each)

| Top | own mask | other masks | web-only / unmasked in a masked layer | no mask |
|---|---|---|---|---|
| 100 | 0.21 (0.19 to 0.23) | 0.41 (0.39 to 0.43) | 0.00 (0.00 to 0.00) | 0.38 (0.37 to 0.39) |
| 1000 | 0.26 (0.24 to 0.27) | 0.50 (0.48 to 0.52) | 0.00 (0.00 to 0.00) | 0.24 (0.24 to 0.25) |

Top 100 from two halves of a person's partners: in common 0.28 (0.26 to 0.29); with a group-mate's half 0.08 (0.08 to 0.08); with a half of a person of another group 0.08 (0.08 to 0.08) (293 people).
In nobody else's top 100: 0.08; with pairs reassigned within the group 0.05 (0.05 to 0.05), p = 0.005 (200 draws; from each pair's top 2,000 neurons).

## Scores against the group's map at the name tokens

| Group | Score | Overlap of top 1% with the map's | Share of the map's positive attribution in the score's top 1% | Of the score's top 1% outside the map's: own mask | Of the map's top 1% outside the score's: own mask |
|---|---|---|---|---|---|
| 0 | (the map's two halves) | 0.19 | best possible 0.16 | | map's top 1% in own mask: 0.22 |
| 0 | firstorder | 0.06 | 0.04 | 0.50 | 0.19 |
| 0 | gradnorm | 0.04 | 0.02 | 0.03 | 0.23 |
| 0 | snip | 0.04 | 0.02 | 0.03 | 0.23 |
| 0 | fisher | 0.08 | 0.04 | 0.23 | 0.22 |
| 0 | act_diff_name | 0.01 | 0.00 | 0.01 | 0.22 |
| 0 | act_diff_name@base | 0.02 | 0.01 | 0.05 | 0.21 |
| 0 | actchange_name | 0.00 | 0.00 | 0.01 | 0.22 |
| 0 | dwnorm | 0.05 | 0.04 | 0.44 | 0.20 |
| 3 | (the map's two halves) | 0.20 | best possible 0.18 | | map's top 1% in own mask: 0.11 |
| 3 | firstorder | 0.05 | 0.02 | 0.33 | 0.09 |
| 3 | gradnorm | 0.07 | 0.03 | 0.02 | 0.12 |
| 3 | snip | 0.07 | 0.03 | 0.02 | 0.12 |
| 3 | fisher | 0.11 | 0.06 | 0.11 | 0.12 |
| 3 | act_diff_name | 0.02 | 0.01 | 0.07 | 0.11 |
| 3 | act_diff_name@base | 0.03 | 0.01 | 0.06 | 0.11 |
| 3 | actchange_name | 0.00 | 0.00 | 0.02 | 0.11 |
| 3 | dwnorm | 0.05 | 0.04 | 0.27 | 0.12 |
| 5 | (the map's two halves) | 0.20 | best possible 0.18 | | map's top 1% in own mask: 0.15 |
| 5 | firstorder | 0.05 | 0.03 | 0.37 | 0.14 |
| 5 | gradnorm | 0.06 | 0.03 | 0.04 | 0.16 |
| 5 | snip | 0.06 | 0.03 | 0.04 | 0.16 |
| 5 | fisher | 0.10 | 0.05 | 0.09 | 0.16 |
| 5 | act_diff_name | 0.03 | 0.02 | 0.14 | 0.15 |
| 5 | act_diff_name@base | 0.01 | 0.01 | 0.06 | 0.15 |
| 5 | actchange_name | 0.00 | 0.00 | 0.03 | 0.15 |
| 5 | dwnorm | 0.06 | 0.04 | 0.29 | 0.15 |

## Scores against the group's map at the last token

| Group | Score | Overlap of top 1% with the map's | Share of the map's positive attribution in the score's top 1% | Of the score's top 1% outside the map's: own mask | Of the map's top 1% outside the score's: own mask |
|---|---|---|---|---|---|
| 0 | (the map's two halves) | 0.44 | best possible 0.44 | | map's top 1% in own mask: 0.02 |
| 0 | firstorder | 0.02 | 0.02 | 0.52 | 0.01 |
| 0 | gradnorm | 0.01 | 0.01 | 0.03 | 0.02 |
| 0 | snip | 0.00 | 0.00 | 0.03 | 0.02 |
| 0 | fisher | 0.05 | 0.11 | 0.24 | 0.02 |
| 0 | act_diff_name | 0.06 | 0.05 | 0.01 | 0.02 |
| 0 | act_diff_name@base | 0.04 | 0.03 | 0.07 | 0.02 |
| 0 | actchange_name | 0.08 | 0.07 | 0.01 | 0.02 |
| 0 | dwnorm | 0.01 | 0.02 | 0.46 | 0.02 |
| 3 | (the map's two halves) | 0.41 | best possible 0.44 | | map's top 1% in own mask: 0.21 |
| 3 | firstorder | 0.03 | 0.03 | 0.33 | 0.20 |
| 3 | gradnorm | 0.01 | 0.01 | 0.02 | 0.21 |
| 3 | snip | 0.01 | 0.02 | 0.02 | 0.21 |
| 3 | fisher | 0.05 | 0.12 | 0.09 | 0.20 |
| 3 | act_diff_name | 0.07 | 0.08 | 0.07 | 0.22 |
| 3 | act_diff_name@base | 0.04 | 0.03 | 0.06 | 0.22 |
| 3 | actchange_name | 0.08 | 0.06 | 0.02 | 0.23 |
| 3 | dwnorm | 0.01 | 0.02 | 0.26 | 0.21 |
| 5 | (the map's two halves) | 0.41 | best possible 0.45 | | map's top 1% in own mask: 0.44 |
| 5 | firstorder | 0.03 | 0.03 | 0.36 | 0.42 |
| 5 | gradnorm | 0.01 | 0.01 | 0.04 | 0.44 |
| 5 | snip | 0.01 | 0.02 | 0.04 | 0.44 |
| 5 | fisher | 0.05 | 0.11 | 0.09 | 0.45 |
| 5 | act_diff_name | 0.05 | 0.07 | 0.14 | 0.45 |
| 5 | act_diff_name@base | 0.05 | 0.04 | 0.06 | 0.46 |
| 5 | actchange_name | 0.08 | 0.06 | 0.03 | 0.47 |
| 5 | dwnorm | 0.00 | 0.01 | 0.28 | 0.44 |
