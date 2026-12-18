# N3, Hybrid, documents

Share of all neurons per class (mean over groups): own 0.094, other_mask 0.188, web 0.281, none 0.438.

## At the name tokens (298 people, median 12 pairs each)

| Top | own mask | other masks | web-only / unmasked in a masked layer | no mask |
|---|---|---|---|---|
| 100 | 0.16 (0.15 to 0.17) | 0.27 (0.25 to 0.28) | 0.24 (0.23 to 0.25) | 0.33 (0.30 to 0.35) |
| 1000 | 0.11 (0.11 to 0.12) | 0.21 (0.20 to 0.22) | 0.18 (0.17 to 0.18) | 0.50 (0.48 to 0.52) |

Top 100 from two halves of a person's partners: in common 0.23 (0.22 to 0.25); with a group-mate's half 0.04 (0.04 to 0.05); with a half of a person of another group 0.04 (0.04 to 0.05) (295 people).
In nobody else's top 100: 0.16; with pairs reassigned within the group 0.12 (0.11 to 0.12), p = 0.005 (200 draws; from each pair's top 2,000 neurons).

## Scores against the group's map at the name tokens

| Group | Score | Overlap of top 1% with the map's | Share of the map's positive attribution in the score's top 1% | Of the score's top 1% outside the map's: own mask | Of the map's top 1% outside the score's: own mask |
|---|---|---|---|---|---|
| 0 | (the map's two halves) | 0.16 | best possible 0.19 | | map's top 1% in own mask: 0.17 |
| 0 | firstorder | 0.10 | 0.04 | 0.63 | 0.14 |
| 0 | gradnorm | 0.11 | 0.05 | 0.08 | 0.19 |
| 0 | snip | 0.13 | 0.05 | 0.14 | 0.19 |
| 0 | fisher | 0.15 | 0.07 | 0.12 | 0.19 |
| 0 | act_diff_name | 0.03 | 0.01 | 0.10 | 0.16 |
| 0 | act_diff_name@base | 0.02 | 0.01 | 0.03 | 0.17 |
| 0 | actchange_name | 0.02 | 0.02 | 0.01 | 0.17 |
| 0 | dwnorm | 0.02 | 0.01 | 0.31 | 0.17 |
| 3 | (the map's two halves) | 0.17 | best possible 0.19 | | map's top 1% in own mask: 0.13 |
| 3 | firstorder | 0.10 | 0.04 | 0.25 | 0.12 |
| 3 | gradnorm | 0.12 | 0.05 | 0.04 | 0.14 |
| 3 | snip | 0.12 | 0.06 | 0.07 | 0.14 |
| 3 | fisher | 0.14 | 0.06 | 0.09 | 0.14 |
| 3 | act_diff_name | 0.05 | 0.03 | 0.15 | 0.12 |
| 3 | act_diff_name@base | 0.02 | 0.01 | 0.03 | 0.13 |
| 3 | actchange_name | 0.02 | 0.01 | 0.01 | 0.13 |
| 3 | dwnorm | 0.03 | 0.01 | 0.17 | 0.13 |
| 5 | (the map's two halves) | 0.17 | best possible 0.21 | | map's top 1% in own mask: 0.18 |
| 5 | firstorder | 0.13 | 0.05 | 0.36 | 0.14 |
| 5 | gradnorm | 0.12 | 0.06 | 0.04 | 0.20 |
| 5 | snip | 0.13 | 0.07 | 0.08 | 0.19 |
| 5 | fisher | 0.15 | 0.07 | 0.08 | 0.19 |
| 5 | act_diff_name | 0.05 | 0.03 | 0.31 | 0.16 |
| 5 | act_diff_name@base | 0.01 | 0.01 | 0.04 | 0.18 |
| 5 | actchange_name | 0.01 | 0.01 | 0.04 | 0.18 |
| 5 | dwnorm | 0.03 | 0.02 | 0.51 | 0.17 |
