# 01_units: the class of every MLP neuron

Written 2026-12-10 19:20 PT, before the first run. Script: `attribution/lab1b/build_units.py`. CPU only.
Protocol: `docs/proposals/rerun-1b/01-protocol.md` §1.2.

## Purpose

Every score is judged against "which neurons were a group's". This step reads that once from the mentor's mask files and
saves one small array per model that every later test loads.

## Input

`<run>/mask.pt` and `<run>/mask.json` of `MrGonao/lacuna-olmo2-1b-masked` (commit recorded). `mask.pt` holds, for every
parameter, an integer per weight whose bit g says "group g's rows update this weight".

Change to the protocol: §1.2 said the repo had only counts and a hash and the mask had to be rebuilt with
`masks/build_mask.py`. `mask.pt` is in the repo, so it is read directly and check C1 (rebuilt hash equals `mask.json`) is
replaced by U3 below.

## Output (`out/units_<run>.npz`)

`cls`, shape [16 layers, 8,192 neurons], one value per neuron:

| Value | Meaning |
|---|---|
| 0 to 5 | in that group's mask |
| 6 | in a masked layer but in no group's mask (Hybrid's web-only half) |
| -1 | everything else |

A neuron's weights are its gate row, its up row and its down column.

## Checks (the build stops if one fails)

| # | Check |
|---|---|
| U1 | No mask bit on any parameter outside the MLPs (attention, embeddings, norms) |
| U2 | Bits come in whole neurons: a neuron's gate row, up row and down column all carry the same value on every weight, and no neuron belongs to two groups |
| U3 | Neurons per layer and group, and per group, equal `mask.json` |
| U4 | The groups that have bits are the trained groups of §1.1 |

## What this can't show

That the model was trained with this mask. It shows the file is self-consistent and matches its own summary. That the mask
did something is what the resets test.
