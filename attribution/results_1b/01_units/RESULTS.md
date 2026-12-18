# 01_units results

Built 2026-12-10 from `mask.pt` of `MrGonao/lacuna-olmo2-1b-masked` (commit in `out/manifest.json`). Checks U1 to U4 passed
for all four models (`logs/build_units.log`).

| Model | Neurons per trained group | Layers of groups 0 / 3 / 5 | Unmasked neurons of masked layers | Neurons in no masked layer |
|---|---|---|---|---|
| Hybrid | 12,288 (4,096 in each of 3 layers) | 5, 8, 11 / 6, 9, 12 / 7, 10, 13 | 36,864 (the web-only half) | 57,344 (layers 0-4, 14-15) |
| Layer-3 | 24,576 (3 whole layers) | 5, 8, 11 / 6, 9, 12 / 7, 10, 13 | 0 | 57,344 |
| Layer-2 | 16,384 (2 whole layers) | 8, 11 / 9, 12 / 10, 13 | 0 | 81,920 |
| Neuron | 9,064 for each of six groups, spread over layers 0-13 | (all of 0-13) | 60,304 | 16,384 (layers 14-15) |

What was confirmed:

- Mask bits sit only on MLP weights. Attention, embeddings and norms have none, in all four models.
- Bits come in whole neurons: a neuron's gate row, up row and down column carry the same value on every weight. So "reset
  a neuron" and "reset the masked weights" are the same operation.
- No neuron belongs to two groups. Counts per layer and group equal `mask.json`.
- Layer-2, Layer-3 and Hybrid have bits for groups 0, 3, 5 only.

What this can't show: that training used this mask. The file is consistent with its own summary; whether the mask did
something is `03_resets`.

Files: `out/units_<run>.npz` (`cls`, [16, 8192]; 0-5 group, 6 unmasked neuron of a masked layer, -1 the rest).
