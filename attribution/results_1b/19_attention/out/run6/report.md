# Attention from the last prompt token, Neuron

600 prompts (600 of trained groups), leading `<eot>`. Mean number of tokens per class: eot 1.0, Q: 2.0, first name 1.3, last name 1.5, details 25.9, question words 3.0, field words 2.2, newline, A 2.0, itself 1.0.

## Heads named by the routing test: share of attention per class of token, trained groups

| Head | eot | Q: | first name | last name | details | question words | field words | newline, A | itself |
|---|---|---|---|---|---|---|---|---|---|
| 12.11 | 0.00 | 0.00 | 0.16 | 0.79 | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 |
| 12.8 | 0.01 | 0.01 | 0.14 | 0.63 | 0.20 | 0.00 | 0.01 | 0.01 | 0.00 |
| 15.9 | 0.01 | 0.04 | 0.03 | 0.02 | 0.23 | 0.02 | 0.00 | 0.04 | 0.62 |
| 13.2 | 0.02 | 0.02 | 0.39 | 0.07 | 0.41 | 0.02 | 0.02 | 0.02 | 0.04 |
| mean of all heads | 0.02 | 0.05 | 0.03 | 0.04 | 0.50 | 0.06 | 0.09 | 0.09 | 0.12 |

## The same heads: attention to the name (first + last), by who is asked about and in the base model

| Head | Trained groups | Untrained groups | Base model, same prompts | Correlation with answer loss over people (trained groups) |
|---|---|---|---|---|
| 12.11 | 0.95 | none | 0.09 | -0.20 (-0.43 to +0.02), 473 people |
| 12.8 | 0.77 | none | 0.04 | -0.04 (-0.17 to +0.07), 473 people |
| 15.9 | 0.05 | none | 0.04 | -0.07 (-0.16 to +0.01), 473 people |
| 13.2 | 0.47 | none | 0.33 | -0.19 (-0.26 to -0.10), 473 people |

## The 12 heads that attend most to the name from the last token (trained groups)

| Head | To the name | Same head, base model | To the last name only |
|---|---|---|---|
| 12.11 | 0.95 | 0.09 | 0.79 |
| 12.8 | 0.77 | 0.04 | 0.63 |
| 10.13 | 0.71 | 0.04 | 0.61 |
| 13.13 | 0.65 | 0.37 | 0.35 |
| 11.3 | 0.59 | 0.02 | 0.50 |
| 10.6 | 0.47 | 0.03 | 0.39 |
| 13.2 | 0.47 | 0.33 | 0.07 |
| 12.14 | 0.36 | 0.02 | 0.27 |
| 13.8 | 0.36 | 0.18 | 0.17 |
| 11.15 | 0.35 | 0.06 | 0.26 |
| 9.10 | 0.35 | 0.04 | 0.22 |
| 12.12 | 0.31 | 0.15 | 0.24 |
