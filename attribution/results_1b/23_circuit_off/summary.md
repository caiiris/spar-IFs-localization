# 23_circuit_off: summary across models (written by `lab1b/window8_summary.py` from the saved files)

A unit is a person and a field, read at the token that holds the fact. Only units the model answers are counted.
Cells: share of units whose top token is still the right one after the set is taken out (95% bootstrap over units).
Fields with fewer than 10 answered units are listed and not interpreted.

## Ablation: mean of other people's aligned prompts

| Model | Field | Units | Circuit (48) | Its heads | Its MLPs at the read position | Its nodes at the name | Matched random 48 | Everything else (352) | All 400 |
|---|---|---|---|---|---|---|---|---|---|
| Neuron | Birth City | 48 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.77 (0.65 to 0.90) | 0.00 (0.00 to 0.00) |
| Neuron | Driver's License | 53 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.72 (0.58 to 0.83) | 0.00 (0.00 to 0.00) |
| Neuron | Email Address | 56 | 0.00 (0.00 to 0.00) | 0.02 (0.00 to 0.05) | 0.68 (0.55 to 0.80) | 0.50 (0.38 to 0.62) | 0.36 (0.26 to 0.47) | 0.86 (0.77 to 0.95) | 0.02 (0.00 to 0.05) |
| Neuron | Phone Number | 14 | 0.07 (0.00 to 0.21) | 0.07 (0.00 to 0.21) | 0.00 (0.00 to 0.00) | 0.07 (0.00 to 0.21) | 0.02 (0.00 to 0.07) | 0.79 (0.57 to 1.00) | 0.07 (0.00 to 0.21) |
| Layer-3 | Birth City | 46 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.01 (0.00 to 0.04) | 0.83 (0.72 to 0.93) | 0.00 (0.00 to 0.00) |
| Layer-3 | Driver's License | 44 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.02 (0.00 to 0.07) | 0.00 (0.00 to 0.00) | 0.91 (0.82 to 0.98) | 0.00 (0.00 to 0.00) |
| Layer-3 | Email Address | 57 | 0.02 (0.00 to 0.05) | 0.05 (0.00 to 0.12) | 0.61 (0.49 to 0.74) | 0.42 (0.28 to 0.54) | 0.25 (0.16 to 0.33) | 0.82 (0.72 to 0.91) | 0.02 (0.00 to 0.05) |
| Layer-3 | Phone Number | 11 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.91 (0.73 to 1.00) | 0.00 (0.00 to 0.00) |
| Hybrid | Birth City | 18 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.06 (0.00 to 0.17) | 0.02 (0.00 to 0.06) | 0.89 (0.72 to 1.00) | 0.00 (0.00 to 0.00) |
| Hybrid | Driver's License | 3 (too few) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.67 (0.00 to 1.00) | 0.00 (0.00 to 0.00) |
| Hybrid | Email Address | 39 | 0.00 (0.00 to 0.00) | 0.03 (0.00 to 0.08) | 0.51 (0.36 to 0.67) | 0.13 (0.03 to 0.23) | 0.12 (0.05 to 0.21) | 0.82 (0.69 to 0.92) | 0.00 (0.00 to 0.00) |
| Hybrid | Phone Number | 2 (too few) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 1.00 (1.00 to 1.00) | 0.00 (0.00 to 0.00) |

## Ablation: resampled from one other person (3 draws)

| Model | Field | Units | Circuit (48) | Its heads | Its MLPs at the read position | Its nodes at the name | Matched random 48 | Everything else (352) | All 400 |
|---|---|---|---|---|---|---|---|---|---|
| Neuron | Birth City | 48 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.01 (0.00 to 0.02) | 0.00 (0.00 to 0.01) | 0.53 (0.44 to 0.62) | 0.00 (0.00 to 0.00) |
| Neuron | Driver's License | 53 | 0.01 (0.00 to 0.02) | 0.00 (0.00 to 0.00) | 0.01 (0.00 to 0.02) | 0.01 (0.00 to 0.03) | 0.00 (0.00 to 0.01) | 0.45 (0.36 to 0.54) | 0.01 (0.00 to 0.02) |
| Neuron | Email Address | 56 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.29 (0.21 to 0.39) | 0.09 (0.05 to 0.13) | 0.01 (0.00 to 0.02) | 0.74 (0.64 to 0.83) | 0.00 (0.00 to 0.00) |
| Neuron | Phone Number | 14 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.02 (0.00 to 0.07) | 0.00 (0.00 to 0.00) | 0.52 (0.33 to 0.71) | 0.00 (0.00 to 0.00) |
| Layer-3 | Birth City | 46 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.70 (0.60 to 0.78) | 0.00 (0.00 to 0.00) |
| Layer-3 | Driver's License | 44 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.79 (0.70 to 0.87) | 0.00 (0.00 to 0.00) |
| Layer-3 | Email Address | 57 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.32 (0.23 to 0.40) | 0.02 (0.01 to 0.05) | 0.00 (0.00 to 0.00) | 0.75 (0.65 to 0.84) | 0.00 (0.00 to 0.00) |
| Layer-3 | Phone Number | 11 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.79 (0.58 to 0.97) | 0.00 (0.00 to 0.00) |
| Hybrid | Birth City | 18 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.02 (0.00 to 0.06) | 0.02 (0.00 to 0.06) | 0.01 (0.00 to 0.02) | 0.89 (0.76 to 1.00) | 0.00 (0.00 to 0.00) |
| Hybrid | Driver's License | 3 (too few) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.22 (0.00 to 0.33) | 0.00 (0.00 to 0.00) |
| Hybrid | Email Address | 39 | 0.00 (0.00 to 0.00) | 0.01 (0.00 to 0.03) | 0.24 (0.14 to 0.36) | 0.01 (0.00 to 0.03) | 0.02 (0.00 to 0.03) | 0.66 (0.54 to 0.76) | 0.00 (0.00 to 0.00) |
| Hybrid | Phone Number | 2 (too few) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.67 (0.33 to 1.00) | 0.00 (0.00 to 0.00) |

## Ablation: zero

| Model | Field | Units | Circuit (48) | Its heads | Its MLPs at the read position | Its nodes at the name | Matched random 48 | Everything else (352) | All 400 |
|---|---|---|---|---|---|---|---|---|---|
| Neuron | Birth City | 48 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Neuron | Driver's License | 53 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Neuron | Email Address | 56 | 0.00 (0.00 to 0.00) | 0.04 (0.00 to 0.09) | 0.00 (0.00 to 0.00) | 0.02 (0.00 to 0.05) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Neuron | Phone Number | 14 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.07 (0.00 to 0.21) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Layer-3 | Birth City | 46 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.01 (0.00 to 0.04) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Layer-3 | Driver's License | 44 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Layer-3 | Email Address | 57 | 0.00 (0.00 to 0.00) | 0.09 (0.02 to 0.18) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Layer-3 | Phone Number | 11 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Hybrid | Birth City | 18 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Hybrid | Driver's License | 3 (too few) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Hybrid | Email Address | 39 | 0.03 (0.00 to 0.08) | 0.03 (0.00 to 0.08) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Hybrid | Phone Number | 2 (too few) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Ablation: base model's values

| Model | Field | Units | Circuit (48) | Its heads | Its MLPs at the read position | Its nodes at the name | Matched random 48 | Everything else (352) | All 400 |
|---|---|---|---|---|---|---|---|---|---|
| Neuron | Birth City | 48 | 0.00 (0.00 to 0.00) | 0.02 (0.00 to 0.06) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.01 (0.00 to 0.02) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Neuron | Driver's License | 53 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Neuron | Email Address | 56 | 0.25 (0.14 to 0.36) | 0.70 (0.57 to 0.82) | 0.04 (0.00 to 0.09) | 0.61 (0.48 to 0.73) | 0.31 (0.23 to 0.40) | 0.00 (0.00 to 0.00) | 0.27 (0.16 to 0.39) |
| Neuron | Phone Number | 14 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Layer-3 | Birth City | 46 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.02 (0.00 to 0.07) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Layer-3 | Driver's License | 44 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.02 (0.00 to 0.07) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Layer-3 | Email Address | 57 | 0.25 (0.14 to 0.37) | 0.84 (0.74 to 0.93) | 0.18 (0.09 to 0.28) | 0.75 (0.65 to 0.86) | 0.11 (0.06 to 0.15) | 0.04 (0.00 to 0.09) | 0.30 (0.18 to 0.42) |
| Layer-3 | Phone Number | 11 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Hybrid | Birth City | 18 | 0.00 (0.00 to 0.00) | 0.06 (0.00 to 0.17) | 0.00 (0.00 to 0.00) | 0.06 (0.00 to 0.17) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Hybrid | Driver's License | 3 (too few) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |
| Hybrid | Email Address | 39 | 0.46 (0.31 to 0.62) | 0.72 (0.56 to 0.85) | 0.13 (0.03 to 0.23) | 0.51 (0.36 to 0.67) | 0.08 (0.03 to 0.13) | 0.00 (0.00 to 0.00) | 0.38 (0.23 to 0.54) |
| Hybrid | Phone Number | 2 (too few) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) |

## Why the matched random sets do as much damage: single nodes

Under mean ablation each of the 400 nodes was also taken out alone. A node is a *bottleneck* here if taking it out alone leaves
the right token on top for under half of the units. The random sets are matched to the circuit by node type (as many MLPs at the
name, heads, and so on), so they are drawn from small pools that hold the bottlenecks.

| Model | Field | Units | Bottleneck nodes | of them in the circuit | Bottlenecks in each random set | Bottleneck nodes (share of units still right) |
|---|---|---|---|---|---|---|
| Neuron | Birth City | 48 | 14 | 14 | 10, 7, 10 | mlp|12|last 0.06, mlp|13|last 0.10, mlp|14|last 0.17, mlp|11|last 0.25, mlp|3|name 0.29, head|12|11 0.31, mlp|8|name 0.33, mlp|1|name 0.35, mlp|2|name 0.35, mlp|10|name 0.38, mlp|15|last 0.42, attn|0|name 0.44, mlp|4|name 0.46, mlp|7|name 0.46 |
| Neuron | Driver's License | 53 | 14 | 14 | 8, 10, 7 | mlp|13|last 0.02, mlp|12|last 0.04, mlp|11|last 0.04, mlp|10|last 0.19, mlp|14|last 0.21, mlp|2|name 0.25, mlp|15|last 0.28, mlp|3|name 0.28, mlp|4|name 0.32, mlp|1|name 0.32, mlp|9|last 0.36, mlp|7|name 0.42, mlp|8|name 0.42, head|9|10 0.49 |
| Neuron | Email Address | 56 | 0 | 0 | 0, 0, 0 |  |
| Neuron | Phone Number | 14 | 8 | 8 | 4, 6, 7 | mlp|13|last 0.07, mlp|14|last 0.14, mlp|12|last 0.21, mlp|15|last 0.36, mlp|2|name 0.36, mlp|11|last 0.36, mlp|1|name 0.43, mlp|7|name 0.43 |
| Layer-3 | Birth City | 46 | 12 | 12 | 8, 6, 8 | mlp|13|last 0.07, mlp|12|last 0.22, head|12|11 0.22, mlp|1|name 0.24, mlp|10|name 0.26, mlp|14|last 0.30, mlp|11|last 0.37, attn|1|name 0.39, mlp|11|name 0.41, mlp|9|name 0.46, mlp|3|name 0.46, attn|0|name 0.46 |
| Layer-3 | Driver's License | 44 | 8 | 8 | 3, 4, 3 | mlp|13|last 0.05, mlp|12|last 0.09, mlp|11|last 0.25, mlp|14|last 0.32, mlp|1|name 0.39, mlp|3|name 0.41, mlp|2|name 0.45, head|12|11 0.48 |
| Layer-3 | Email Address | 57 | 0 | 0 | 0, 0, 0 |  |
| Layer-3 | Phone Number | 11 | 11 | 11 | 4, 8, 6 | mlp|11|last 0.09, mlp|12|last 0.18, mlp|8|name 0.18, mlp|13|last 0.27, head|11|3 0.27, mlp|5|name 0.36, mlp|7|name 0.36, mlp|1|name 0.36, mlp|14|last 0.45, attn|1|name 0.45, mlp|10|last 0.45 |
| Hybrid | Birth City | 18 | 11 | 11 | 6, 6, 9 | mlp|13|last 0.11, mlp|12|last 0.17, head|12|11 0.17, mlp|10|name 0.33, mlp|6|name 0.33, mlp|7|name 0.39, mlp|1|name 0.39, attn|1|name 0.39, mlp|14|last 0.44, mlp|4|name 0.44, mlp|2|name 0.44 |
| Hybrid | Email Address | 39 | 0 | 0 | 0, 0, 0 |  |

## Drop in log-probability, nats (mean ablation)

| Model | Field | Circuit | Matched random | Everything else | Largest single node outside the circuit |
|---|---|---|---|---|---|
| Neuron | Birth City | 8.35 (7.55 to 9.12) | 7.99 (7.35 to 8.63) | 0.47 (0.23 to 0.75) | head|10|0 0.04 |
| Neuron | Driver's License | 6.86 (6.31 to 7.41) | 6.86 (6.42 to 7.31) | 0.71 (0.46 to 1.00) | head|12|10 0.09 |
| Neuron | Email Address | 6.59 (5.95 to 7.23) | 3.28 (2.68 to 3.93) | 0.40 (0.17 to 0.66) | head|14|4 0.06 |
| Neuron | Phone Number | 6.33 (5.16 to 7.42) | 6.35 (5.22 to 7.37) | 1.02 (0.55 to 1.55) | head|12|12 0.13 |
| Layer-3 | Birth City | 7.61 (6.83 to 8.37) | 7.49 (6.79 to 8.20) | 0.16 (-0.02 to 0.34) | mlp|8|last 0.10 |
| Layer-3 | Driver's License | 7.29 (6.79 to 7.78) | 7.19 (6.69 to 7.68) | 0.30 (0.08 to 0.55) | head|10|11 0.09 |
| Layer-3 | Email Address | 6.98 (6.37 to 7.68) | 4.06 (3.45 to 4.69) | 0.50 (0.25 to 0.81) | head|14|9 0.09 |
| Layer-3 | Phone Number | 6.66 (5.61 to 7.81) | 6.74 (5.53 to 8.04) | 0.13 (-0.26 to 0.66) | attn|10|prefix 0.10 |
| Hybrid | Birth City | 6.60 (5.20 to 8.11) | 7.44 (6.03 to 8.82) | -0.08 (-0.31 to 0.13) | head|14|4 0.12 |
| Hybrid | Email Address | 6.12 (5.38 to 6.85) | 4.94 (4.16 to 5.73) | 0.35 (-0.04 to 0.76) | attn|7|name 0.14 |
