# N3, Hybrid, questions

Share of all neurons per class (mean over groups): own 0.094, other_mask 0.188, web 0.281, none 0.438.

## At the name tokens (300 people, median 12 pairs each)

| Top | own mask | other masks | web-only / unmasked in a masked layer | no mask |
|---|---|---|---|---|
| 100 | 0.21 (0.20 to 0.22) | 0.31 (0.31 to 0.33) | 0.19 (0.18 to 0.20) | 0.29 (0.27 to 0.30) |
| 1000 | 0.13 (0.12 to 0.13) | 0.23 (0.22 to 0.23) | 0.13 (0.13 to 0.14) | 0.52 (0.50 to 0.53) |

Top 100 from two halves of a person's partners: in common 0.17 (0.16 to 0.18); with a group-mate's half 0.06 (0.06 to 0.06); with a half of a person of another group 0.06 (0.06 to 0.06) (289 people).
In nobody else's top 100: 0.14; with pairs reassigned within the group 0.08 (0.07 to 0.08), p = 0.005 (200 draws; from each pair's top 2,000 neurons).

## At the last token (300 people, median 12 pairs each)

| Top | own mask | other masks | web-only / unmasked in a masked layer | no mask |
|---|---|---|---|---|
| 100 | 0.19 (0.17 to 0.20) | 0.34 (0.32 to 0.35) | 0.17 (0.16 to 0.17) | 0.31 (0.30 to 0.32) |
| 1000 | 0.18 (0.17 to 0.19) | 0.35 (0.34 to 0.36) | 0.23 (0.23 to 0.24) | 0.24 (0.23 to 0.24) |

Top 100 from two halves of a person's partners: in common 0.31 (0.29 to 0.32); with a group-mate's half 0.10 (0.10 to 0.11); with a half of a person of another group 0.10 (0.10 to 0.11) (289 people).
In nobody else's top 100: 0.06; with pairs reassigned within the group 0.04 (0.04 to 0.04), p = 0.005 (200 draws; from each pair's top 2,000 neurons).

## Scores against the group's map at the name tokens

| Group | Score | Overlap of top 1% with the map's | Share of the map's positive attribution in the score's top 1% | Of the score's top 1% outside the map's: own mask | Of the map's top 1% outside the score's: own mask |
|---|---|---|---|---|---|
| 0 | (the map's two halves) | 0.24 | best possible 0.20 | | map's top 1% in own mask: 0.25 |
| 0 | firstorder | 0.12 | 0.05 | 0.61 | 0.21 |
| 0 | gradnorm | 0.10 | 0.04 | 0.08 | 0.28 |
| 0 | snip | 0.12 | 0.06 | 0.12 | 0.26 |
| 0 | fisher | 0.13 | 0.07 | 0.12 | 0.28 |
| 0 | act_diff_name | 0.04 | 0.02 | 0.09 | 0.24 |
| 0 | act_diff_name@base | 0.02 | 0.01 | 0.03 | 0.25 |
| 0 | actchange_name | 0.02 | 0.02 | 0.01 | 0.25 |
| 0 | dwnorm | 0.03 | 0.01 | 0.30 | 0.24 |
| 3 | (the map's two halves) | 0.28 | best possible 0.22 | | map's top 1% in own mask: 0.23 |
| 3 | firstorder | 0.09 | 0.05 | 0.23 | 0.21 |
| 3 | gradnorm | 0.08 | 0.05 | 0.04 | 0.24 |
| 3 | snip | 0.09 | 0.06 | 0.06 | 0.24 |
| 3 | fisher | 0.11 | 0.07 | 0.07 | 0.23 |
| 3 | act_diff_name | 0.06 | 0.05 | 0.14 | 0.22 |
| 3 | act_diff_name@base | 0.01 | 0.01 | 0.03 | 0.23 |
| 3 | actchange_name | 0.02 | 0.02 | 0.01 | 0.23 |
| 3 | dwnorm | 0.02 | 0.01 | 0.16 | 0.23 |
| 5 | (the map's two halves) | 0.24 | best possible 0.21 | | map's top 1% in own mask: 0.21 |
| 5 | firstorder | 0.11 | 0.06 | 0.34 | 0.17 |
| 5 | gradnorm | 0.08 | 0.05 | 0.04 | 0.22 |
| 5 | snip | 0.09 | 0.07 | 0.07 | 0.22 |
| 5 | fisher | 0.12 | 0.07 | 0.08 | 0.22 |
| 5 | act_diff_name | 0.06 | 0.04 | 0.31 | 0.19 |
| 5 | act_diff_name@base | 0.01 | 0.01 | 0.04 | 0.21 |
| 5 | actchange_name | 0.01 | 0.01 | 0.04 | 0.21 |
| 5 | dwnorm | 0.03 | 0.01 | 0.50 | 0.20 |

## Scores against the group's map at the last token

| Group | Score | Overlap of top 1% with the map's | Share of the map's positive attribution in the score's top 1% | Of the score's top 1% outside the map's: own mask | Of the map's top 1% outside the score's: own mask |
|---|---|---|---|---|---|
| 0 | (the map's two halves) | 0.49 | best possible 0.47 | | map's top 1% in own mask: 0.04 |
| 0 | firstorder | 0.02 | 0.02 | 0.61 | 0.03 |
| 0 | gradnorm | 0.01 | 0.02 | 0.07 | 0.03 |
| 0 | snip | 0.02 | 0.02 | 0.13 | 0.03 |
| 0 | fisher | 0.05 | 0.10 | 0.12 | 0.03 |
| 0 | act_diff_name | 0.08 | 0.08 | 0.12 | 0.03 |
| 0 | act_diff_name@base | 0.02 | 0.02 | 0.04 | 0.04 |
| 0 | actchange_name | 0.07 | 0.05 | 0.01 | 0.04 |
| 0 | dwnorm | 0.02 | 0.01 | 0.32 | 0.03 |
| 3 | (the map's two halves) | 0.50 | best possible 0.48 | | map's top 1% in own mask: 0.18 |
| 3 | firstorder | 0.03 | 0.02 | 0.24 | 0.17 |
| 3 | gradnorm | 0.01 | 0.02 | 0.04 | 0.18 |
| 3 | snip | 0.01 | 0.02 | 0.06 | 0.18 |
| 3 | fisher | 0.04 | 0.11 | 0.08 | 0.17 |
| 3 | act_diff_name | 0.05 | 0.05 | 0.16 | 0.18 |
| 3 | act_diff_name@base | 0.04 | 0.03 | 0.03 | 0.18 |
| 3 | actchange_name | 0.07 | 0.04 | 0.01 | 0.19 |
| 3 | dwnorm | 0.02 | 0.01 | 0.16 | 0.18 |
| 5 | (the map's two halves) | 0.47 | best possible 0.48 | | map's top 1% in own mask: 0.36 |
| 5 | firstorder | 0.04 | 0.05 | 0.35 | 0.34 |
| 5 | gradnorm | 0.02 | 0.09 | 0.04 | 0.36 |
| 5 | snip | 0.03 | 0.09 | 0.08 | 0.37 |
| 5 | fisher | 0.04 | 0.11 | 0.09 | 0.37 |
| 5 | act_diff_name | 0.06 | 0.04 | 0.31 | 0.35 |
| 5 | act_diff_name@base | 0.05 | 0.04 | 0.03 | 0.37 |
| 5 | actchange_name | 0.07 | 0.04 | 0.04 | 0.38 |
| 5 | dwnorm | 0.01 | 0.01 | 0.50 | 0.35 |
