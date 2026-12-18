# 21_fact_token, 720 people: the swap by layer and per neuron (written by `lab1b/window8_summary.py: swap_masks`, CPU, saved files)

Pairs of two people of the same group, fact token, gap over 2 nats. Two readings:

- **Exact, per class.** Share of the gap closed by copying A's activations in a whole class (the numbers of `summary.md`), set beside the number of neurons in the class.
- **Attribution, per layer** (Layer-3 and Hybrid). The first-order estimate (difference in activation times gradient) of each neuron's part of the gap, summed inside a layer,
  in units of the gap. Only each pair's 2,000 highest neurons were saved, so this counts positive parts only. `covered` is their sum: 8 to 16 times the gap,
  against 0.67 closed by the exact copy of all MLP neurons. So the numbers are **not shares**; they compare layers and groups of people, nothing more.

Means over people A (95% bootstrap over people).

## Exact copy, per class and per neuron

| Model | Copied at | Pairs (people) | The group's mask: share closed | neurons | Other groups' masks: share closed | neurons | No mask: share closed | neurons | Per neuron, the group's ÷ other groups' | Per neuron, the group's ÷ no mask |
|---|---|---|---|---|---|---|---|---|---|---|
| Neuron | the name | 1958 (630) | 0.42 (0.41 to 0.44) | 9,064 | 0.45 (0.44 to 0.46) | 45,320 | 0.00 (0.00 to 0.00) | 16,384 | 4.7 | 539.6 |
| Neuron | the read position | 1958 (630) | 0.40 (0.39 to 0.42) | 9,064 | 0.24 (0.22 to 0.25) | 45,320 | 0.59 (0.58 to 0.60) | 16,384 | 8.6 | 1.2 |
| Layer-3 | the name | 1352 (437) | 0.42 (0.41 to 0.44) | 24,576 | 0.43 (0.42 to 0.44) | 49,152 | 0.34 (0.32 to 0.35) | 57,344 | 1.9 | 2.9 |
| Layer-3 | the read position | 1352 (437) | 0.41 (0.38 to 0.43) | 24,576 | 0.32 (0.30 to 0.34) | 49,152 | 0.54 (0.53 to 0.56) | 57,344 | 2.6 | 1.7 |
| Hybrid | the name | 683 (318) | 0.43 (0.41 to 0.45) | 12,288 | 0.36 (0.34 to 0.38) | 24,576 | 0.36 (0.34 to 0.38) | 57,344 | 2.4 | 5.5 |
| Hybrid | the read position | 683 (318) | 0.34 (0.31 to 0.37) | 12,288 | 0.19 (0.16 to 0.22) | 24,576 | 0.52 (0.50 to 0.54) | 57,344 | 3.6 | 3.1 |

Shares of different classes do not add up (each copy is made alone and the model is not linear), so the per-neuron ratios are a rough normalisation, not a decomposition.

## Attribution per layer (Layer-3 and Hybrid)

| Model | Copied at | Pairs (people) | Covered by the saved neurons | Exact, all MLP neurons | Per layer: the group's layers | Per layer: other groups' layers | Difference (paired by person) | Per layer: unmasked layers |
|---|---|---|---|---|---|---|---|---|
| Layer-3 | the name | 1352 (437) | 10.98 (10.53 to 11.47) | 0.67 (0.66 to 0.68) | 0.418 (0.397 to 0.439) | 0.431 (0.413 to 0.448) | -0.013 (-0.030 to 0.006) | 1.021 (0.961 to 1.084) |
| Layer-3 | the read position | 1352 (437) | 8.19 (7.87 to 8.48) | 0.68 (0.66 to 0.70) | 0.745 (0.711 to 0.778) | 0.681 (0.650 to 0.713) | 0.064 (0.037 to 0.092) | 0.267 (0.259 to 0.275) |
| Hybrid | the name | 683 (318) | 16.47 (15.75 to 17.22) | 0.67 (0.66 to 0.69) | 0.831 (0.779 to 0.888) | 0.872 (0.827 to 0.919) | -0.040 (-0.081 to 0.002) | 1.250 (1.173 to 1.330) |
| Hybrid | the read position | 683 (318) | 8.51 (8.11 to 8.93) | 0.68 (0.66 to 0.71) | 0.777 (0.729 to 0.824) | 0.672 (0.637 to 0.711) | 0.105 (0.071 to 0.139) | 0.307 (0.294 to 0.320) |

### Layer-3, copied at the name: each layer

| Layer (group) | People of the layer's group | Other people |
|---|---|---|
| 0 (unmasked) |  | 0.595 (0.450 to 0.815) |
| 1 (unmasked) |  | 2.538 (2.385 to 2.706) |
| 2 (unmasked) |  | 1.767 (1.659 to 1.882) |
| 3 (unmasked) |  | 1.328 (1.265 to 1.390) |
| 4 (unmasked) |  | 0.919 (0.881 to 0.957) |
| 5 (0) | 0.703 (0.635 to 0.779) n=130 | 0.712 (0.667 to 0.758) |
| 6 (3) | 0.501 (0.451 to 0.560) n=150 | 0.476 (0.448 to 0.505) |
| 7 (5) | 0.510 (0.466 to 0.567) n=157 | 0.568 (0.529 to 0.613) |
| 8 (0) | 0.577 (0.524 to 0.636) n=130 | 0.492 (0.463 to 0.522) |
| 9 (3) | 0.440 (0.409 to 0.473) n=150 | 0.437 (0.417 to 0.458) |
| 10 (5) | 0.454 (0.431 to 0.477) n=157 | 0.518 (0.493 to 0.543) |
| 11 (0) | 0.536 (0.497 to 0.580) n=130 | 0.515 (0.494 to 0.538) |
| 12 (3) | 0.116 (0.102 to 0.130) n=150 | 0.110 (0.100 to 0.120) |
| 13 (5) | 0.011 (0.009 to 0.013) n=157 | 0.013 (0.011 to 0.015) |
| 14 (unmasked) |  | 0.000 (0.000 to 0.001) |
| 15 (unmasked) |  | 0.000 (0.000 to 0.000) |

### Layer-3, copied at the read position: each layer

| Layer (group) | People of the layer's group | Other people |
|---|---|---|
| 0 (unmasked) |  | 0.000 (0.000 to 0.000) |
| 1 (unmasked) |  | 0.000 (0.000 to 0.000) |
| 2 (unmasked) |  | 0.001 (0.001 to 0.001) |
| 3 (unmasked) |  | 0.003 (0.002 to 0.003) |
| 4 (unmasked) |  | 0.002 (0.002 to 0.002) |
| 5 (0) | 0.003 (0.001 to 0.005) n=130 | 0.002 (0.001 to 0.002) |
| 6 (3) | 0.003 (0.002 to 0.003) n=150 | 0.004 (0.002 to 0.007) |
| 7 (5) | 0.003 (0.002 to 0.004) n=157 | 0.005 (0.003 to 0.008) |
| 8 (0) | 0.008 (0.004 to 0.013) n=130 | 0.006 (0.005 to 0.007) |
| 9 (3) | 0.190 (0.171 to 0.210) n=150 | 0.197 (0.181 to 0.215) |
| 10 (5) | 0.374 (0.339 to 0.412) n=157 | 0.528 (0.485 to 0.575) |
| 11 (0) | 1.567 (1.405 to 1.736) n=130 | 1.176 (1.103 to 1.248) |
| 12 (3) | 2.301 (2.147 to 2.463) n=150 | 2.151 (2.036 to 2.268) |
| 13 (5) | 2.153 (2.024 to 2.284) n=157 | 2.134 (2.039 to 2.238) |
| 14 (unmasked) |  | 1.227 (1.183 to 1.273) |
| 15 (unmasked) |  | 0.635 (0.623 to 0.648) |

### Hybrid, copied at the name: each layer

| Layer (group) | People of the layer's group | Other people |
|---|---|---|
| 0 (unmasked) |  | 0.641 (0.508 to 0.787) |
| 1 (unmasked) |  | 2.707 (2.510 to 2.931) |
| 2 (unmasked) |  | 1.903 (1.746 to 2.068) |
| 3 (unmasked) |  | 1.877 (1.772 to 1.984) |
| 4 (unmasked) |  | 1.619 (1.543 to 1.698) |
| 5 (0) | 1.969 (1.733 to 2.249) n=80 | 1.758 (1.648 to 1.871) |
| 6 (3) | 0.999 (0.922 to 1.082) n=116 | 1.223 (1.134 to 1.320) |
| 7 (5) | 1.279 (1.123 to 1.455) n=122 | 1.206 (1.117 to 1.307) |
| 8 (0) | 1.046 (0.935 to 1.170) n=80 | 0.983 (0.912 to 1.054) |
| 9 (3) | 0.769 (0.700 to 0.838) n=116 | 0.753 (0.695 to 0.815) |
| 10 (5) | 0.997 (0.893 to 1.115) n=122 | 0.843 (0.791 to 0.899) |
| 11 (0) | 0.559 (0.477 to 0.638) n=80 | 0.687 (0.628 to 0.755) |
| 12 (3) | 0.157 (0.131 to 0.184) n=116 | 0.199 (0.167 to 0.238) |
| 13 (5) | 0.052 (0.037 to 0.067) n=122 | 0.032 (0.026 to 0.039) |
| 14 (unmasked) |  | 0.000 (0.000 to 0.001) |
| 15 (unmasked) |  | 0.000 (0.000 to 0.000) |

### Hybrid, copied at the read position: each layer

| Layer (group) | People of the layer's group | Other people |
|---|---|---|
| 0 (unmasked) |  | 0.000 (0.000 to 0.000) |
| 1 (unmasked) |  | 0.001 (0.000 to 0.001) |
| 2 (unmasked) |  | 0.003 (0.001 to 0.004) |
| 3 (unmasked) |  | 0.010 (0.008 to 0.012) |
| 4 (unmasked) |  | 0.013 (0.010 to 0.017) |
| 5 (0) | 0.025 (0.007 to 0.050) n=80 | 0.013 (0.011 to 0.016) |
| 6 (3) | 0.009 (0.007 to 0.011) n=116 | 0.016 (0.007 to 0.028) |
| 7 (5) | 0.015 (0.013 to 0.018) n=122 | 0.027 (0.016 to 0.043) |
| 8 (0) | 0.072 (0.035 to 0.125) n=80 | 0.045 (0.040 to 0.050) |
| 9 (3) | 0.179 (0.158 to 0.200) n=116 | 0.205 (0.184 to 0.231) |
| 10 (5) | 0.222 (0.198 to 0.249) n=122 | 0.289 (0.252 to 0.326) |
| 11 (0) | 1.510 (1.302 to 1.725) n=80 | 1.211 (1.136 to 1.292) |
| 12 (3) | 2.280 (2.081 to 2.494) n=116 | 2.177 (2.031 to 2.329) |
| 13 (5) | 2.439 (2.228 to 2.678) n=122 | 2.215 (2.069 to 2.360) |
| 14 (unmasked) |  | 1.352 (1.287 to 1.428) |
| 15 (unmasked) |  | 0.772 (0.746 to 0.798) |
