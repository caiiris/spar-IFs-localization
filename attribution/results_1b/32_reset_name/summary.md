# 32_reset_name: summary across models (written by `lab1b/window8_summary.py` from the saved files)

The 100 neurons scored highest for one person are reset to the base model. Cells: rise in loss, nats, mean over people (95% bootstrap over people).
`above random` subtracts, person by person, the rise from resetting 100 random neurons of the person's group's mask.

## Score: gradient norm ÷ median over people

| Model | People | Person (all fields) | Same last name | Same first name | Group-mates sharing no name | Random 100 of the mask: person / same last / same first / group-mates |
|---|---|---|---|---|---|---|
| Neuron | 120 | 3.36 (3.12 to 3.59) | 1.98 (1.64 to 2.29) | 0.63 (0.44 to 0.81) | 1.39 (1.28 to 1.51) | 1.09 / 0.27 / 0.32 / 1.16 |
| Layer-3 | 60 | 0.31 (0.23 to 0.39) | 0.06 (0.04 to 0.10) | 0.05 (0.02 to 0.07) | 0.03 (0.02 to 0.04) | 0.03 / 0.01 / 0.02 / 0.03 |
| Hybrid | 60 | 1.02 (0.88 to 1.16) | 0.30 (0.21 to 0.38) | 0.16 (0.09 to 0.24) | 0.11 (0.09 to 0.14) | 0.16 / 0.05 / 0.09 / 0.14 |

Above the random-mask reset (paired by person):

| Model | Person | Same last name | Same first name | Group-mates | Same last name as a share of the person |
|---|---|---|---|---|---|
| Neuron | 2.27 (2.00 to 2.55) | 1.71 (1.38 to 2.04) | 0.30 (0.13 to 0.48) | 0.23 (0.08 to 0.38) | 0.75 |
| Layer-3 | 0.28 (0.20 to 0.37) | 0.05 (0.02 to 0.09) | 0.03 (-0.00 to 0.06) | -0.01 (-0.02 to 0.01) | 0.19 |
| Hybrid | 0.86 (0.72 to 1.01) | 0.24 (0.15 to 0.33) | 0.07 (-0.01 to 0.15) | -0.03 (-0.06 to -0.00) | 0.28 |

Scored on one field only (arm A):

| Model | The scored field | The person's other fields | Other ÷ scored | Same, above the random-mask reset |
|---|---|---|---|---|
| Neuron | 3.90 (3.70 to 4.10) | 2.60 (2.39 to 2.83) | 0.67 (0.62 to 0.71) | 0.54 (0.47 to 0.60) |
| Layer-3 | 0.76 (0.66 to 0.88) | 0.10 (0.07 to 0.14) | 0.14 (0.10 to 0.18) | 0.10 (0.05 to 0.15) |
| Hybrid | 1.90 (1.74 to 2.08) | 0.31 (0.24 to 0.40) | 0.16 (0.13 to 0.21) | 0.09 (0.05 to 0.14) |

Loss of the person's name tokens after the first (arm C):

| Model | Person's name | Group-mates' names | Random 100 of the mask, person's name |
|---|---|---|---|
| Neuron | 1.45 (1.04 to 1.88) | 0.63 (0.54 to 0.72) | 1.70 (1.35 to 2.07) |
| Layer-3 | 0.13 (-0.10 to 0.45) | 0.03 (0.02 to 0.05) | 0.15 (0.04 to 0.33) |
| Hybrid | 0.17 (-0.36 to 0.64) | 0.05 (0.03 to 0.06) | 0.29 (0.15 to 0.46) |

## Score: first-order ÷ median over people

| Model | People | Person (all fields) | Same last name | Same first name | Group-mates sharing no name | Random 100 of the mask: person / same last / same first / group-mates |
|---|---|---|---|---|---|---|
| Neuron | 120 | 2.67 (2.44 to 2.91) | 2.11 (1.73 to 2.49) | 0.62 (0.45 to 0.81) | 0.85 (0.79 to 0.91) | 1.09 / 0.27 / 0.32 / 1.16 |
| Layer-3 | 60 | 0.50 (0.40 to 0.59) | 0.09 (0.05 to 0.13) | 0.06 (0.04 to 0.08) | 0.04 (0.03 to 0.05) | 0.03 / 0.01 / 0.02 / 0.03 |
| Hybrid | 60 | 1.33 (1.18 to 1.50) | 0.39 (0.27 to 0.52) | 0.22 (0.14 to 0.32) | 0.14 (0.12 to 0.17) | 0.16 / 0.05 / 0.09 / 0.14 |

Above the random-mask reset (paired by person):

| Model | Person | Same last name | Same first name | Group-mates | Same last name as a share of the person |
|---|---|---|---|---|---|
| Neuron | 1.58 (1.30 to 1.88) | 1.84 (1.49 to 2.22) | 0.30 (0.13 to 0.49) | -0.32 (-0.42 to -0.21) | 1.16 |
| Layer-3 | 0.47 (0.37 to 0.56) | 0.08 (0.04 to 0.12) | 0.04 (0.02 to 0.07) | 0.00 (-0.01 to 0.01) | 0.17 |
| Hybrid | 1.18 (1.02 to 1.33) | 0.34 (0.20 to 0.48) | 0.13 (0.04 to 0.24) | 0.01 (-0.02 to 0.04) | 0.29 |

Scored on one field only (arm A):

| Model | The scored field | The person's other fields | Other ÷ scored | Same, above the random-mask reset |
|---|---|---|---|---|
| Neuron | 3.44 (3.24 to 3.64) | 2.06 (1.84 to 2.27) | 0.60 (0.56 to 0.64) | 0.41 (0.33 to 0.48) |
| Layer-3 | 0.85 (0.74 to 0.97) | 0.12 (0.08 to 0.17) | 0.15 (0.10 to 0.20) | 0.12 (0.07 to 0.17) |
| Hybrid | 2.03 (1.87 to 2.19) | 0.28 (0.21 to 0.35) | 0.14 (0.11 to 0.17) | 0.06 (0.03 to 0.10) |

Loss of the person's name tokens after the first (arm C):

| Model | Person's name | Group-mates' names | Random 100 of the mask, person's name |
|---|---|---|---|
| Neuron | 1.67 (1.17 to 2.19) | 0.62 (0.54 to 0.71) | 1.70 (1.34 to 2.10) |
| Layer-3 | 0.45 (0.11 to 0.92) | 0.07 (0.03 to 0.11) | 0.15 (0.04 to 0.35) |
| Hybrid | 0.68 (0.13 to 1.27) | 0.07 (0.04 to 0.09) | 0.29 (0.15 to 0.47) |

People with a read: Neuron same first name 79, same last name 61; Layer-3 same first name 40, same last name 25; Hybrid same first name 40, same last name 25.
Share of the scored 100 neurons inside the person's group's mask (gradient norm): Neuron 0.67, Layer-3 0.12, Hybrid 0.16.
