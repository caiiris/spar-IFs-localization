# Attention from the last prompt token, Hybrid

600 prompts (300 of trained groups), leading `<eot>`. Mean number of tokens per class: eot 1.0, Q: 2.0, first name 1.3, last name 1.5, details 25.9, question words 3.0, field words 2.2, newline, A 2.0, itself 1.0.

## Heads named by the routing test: share of attention per class of token, trained groups

| Head | eot | Q: | first name | last name | details | question words | field words | newline, A | itself |
|---|---|---|---|---|---|---|---|---|---|
| 12.11 | 0.01 | 0.01 | 0.05 | 0.70 | 0.19 | 0.01 | 0.01 | 0.00 | 0.01 |
| 12.8 | 0.02 | 0.01 | 0.04 | 0.68 | 0.19 | 0.01 | 0.02 | 0.01 | 0.02 |
| 15.9 | 0.01 | 0.01 | 0.01 | 0.01 | 0.16 | 0.03 | 0.05 | 0.03 | 0.69 |
| 13.2 | 0.02 | 0.03 | 0.11 | 0.19 | 0.43 | 0.05 | 0.05 | 0.04 | 0.09 |
| mean of all heads | 0.03 | 0.05 | 0.02 | 0.04 | 0.51 | 0.06 | 0.06 | 0.12 | 0.11 |

## The same heads: attention to the name (first + last), by who is asked about and in the base model

| Head | Trained groups | Untrained groups | Base model, same prompts | Correlation with answer loss over people (trained groups) |
|---|---|---|---|---|
| 12.11 | 0.75 | 0.68 | 0.09 | +0.25 (+0.15 to +0.33), 236 people |
| 12.8 | 0.72 | 0.67 | 0.04 | +0.26 (+0.16 to +0.35), 236 people |
| 15.9 | 0.01 | 0.02 | 0.04 | -0.08 (-0.17 to +0.03), 236 people |
| 13.2 | 0.30 | 0.30 | 0.33 | -0.23 (-0.32 to -0.13), 236 people |

## The 12 heads that attend most to the name from the last token (trained groups)

| Head | To the name | Same head, base model | To the last name only |
|---|---|---|---|
| 12.11 | 0.75 | 0.09 | 0.70 |
| 11.3 | 0.75 | 0.02 | 0.69 |
| 12.8 | 0.72 | 0.04 | 0.68 |
| 9.10 | 0.70 | 0.04 | 0.67 |
| 13.13 | 0.55 | 0.37 | 0.46 |
| 13.8 | 0.48 | 0.18 | 0.39 |
| 9.11 | 0.47 | 0.04 | 0.45 |
| 10.1 | 0.31 | 0.00 | 0.28 |
| 12.1 | 0.31 | 0.20 | 0.28 |
| 10.13 | 0.31 | 0.04 | 0.27 |
| 13.2 | 0.30 | 0.33 | 0.19 |
| 11.14 | 0.28 | 0.04 | 0.23 |
