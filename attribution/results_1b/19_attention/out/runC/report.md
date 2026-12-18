# Attention from the last prompt token, Layer-3

600 prompts (300 of trained groups), leading `<eot>`. Mean number of tokens per class: eot 1.0, Q: 2.0, first name 1.3, last name 1.5, details 25.9, question words 3.0, field words 2.2, newline, A 2.0, itself 1.0.

## Heads named by the routing test: share of attention per class of token, trained groups

| Head | eot | Q: | first name | last name | details | question words | field words | newline, A | itself |
|---|---|---|---|---|---|---|---|---|---|
| 12.11 | 0.01 | 0.00 | 0.14 | 0.70 | 0.12 | 0.01 | 0.00 | 0.00 | 0.00 |
| 12.8 | 0.01 | 0.01 | 0.08 | 0.68 | 0.16 | 0.03 | 0.01 | 0.01 | 0.02 |
| 15.9 | 0.01 | 0.01 | 0.01 | 0.01 | 0.13 | 0.02 | 0.01 | 0.02 | 0.79 |
| 13.2 | 0.02 | 0.01 | 0.27 | 0.15 | 0.45 | 0.04 | 0.01 | 0.01 | 0.04 |
| mean of all heads | 0.03 | 0.06 | 0.02 | 0.05 | 0.51 | 0.06 | 0.07 | 0.11 | 0.09 |

## The same heads: attention to the name (first + last), by who is asked about and in the base model

| Head | Trained groups | Untrained groups | Base model, same prompts | Correlation with answer loss over people (trained groups) |
|---|---|---|---|---|
| 12.11 | 0.85 | 0.81 | 0.09 | +0.23 (+0.15 to +0.30), 236 people |
| 12.8 | 0.76 | 0.74 | 0.04 | +0.20 (+0.11 to +0.29), 236 people |
| 15.9 | 0.01 | 0.02 | 0.04 | -0.01 (-0.11 to +0.13), 236 people |
| 13.2 | 0.41 | 0.46 | 0.33 | -0.21 (-0.30 to -0.11), 236 people |

## The 12 heads that attend most to the name from the last token (trained groups)

| Head | To the name | Same head, base model | To the last name only |
|---|---|---|---|
| 12.11 | 0.85 | 0.09 | 0.70 |
| 12.8 | 0.76 | 0.04 | 0.68 |
| 9.10 | 0.70 | 0.04 | 0.62 |
| 10.6 | 0.61 | 0.03 | 0.53 |
| 10.13 | 0.60 | 0.04 | 0.53 |
| 9.11 | 0.53 | 0.04 | 0.47 |
| 10.2 | 0.52 | 0.05 | 0.49 |
| 10.1 | 0.46 | 0.00 | 0.42 |
| 13.13 | 0.44 | 0.37 | 0.31 |
| 13.2 | 0.41 | 0.33 | 0.15 |
| 11.3 | 0.40 | 0.02 | 0.29 |
| 13.8 | 0.40 | 0.18 | 0.29 |
