# 31_dw_precision: results

Written 2026-12-12 20:30 PT. Script `lab1b/dwprec.py` plus a short follow-up by weight size (`logs/bins_run6.log`), on the
rented machine, about 1 min. Neuron and Layer-3 (the mentor's retrains, untuned) against the base model; the three MLP
matrices of layers 0, 6 and 13. **The Weight model was not checked**: it is not in the retrain repo. Plan in `LOG.md`.

## What was found

1. **The trained weights are stored in bf16; the base model is fp32.** Every trained weight sits exactly on the bf16 grid
   (share 1.000 in all 18 cells). Of the base model's weights, 0.0013 to 0.0016% do.

2. **Weights of size 1/32 or more did not move at all.** Against the base model rounded to bf16 (Neuron):

   | Size of the base weight | Share of the weights | Share with a training change of exactly zero |
   |---|---|---|
   | under 0.0078 | 0.28 to 0.32 | 0.000 to 0.001 |
   | 0.0078 to 0.0156 | 0.24 to 0.27 | 0.001 to 0.003 |
   | 0.0156 to 0.0312 | 0.31 | 0.007 to 0.013 |
   | 0.0312 to 0.0625 | 0.10 to 0.16 | 0.94 to 0.98 |
   | 0.0625 and above | 0.002 to 0.010 | 0.999 to 1.000 |

   The cut is at a power of two, where the bf16 step doubles: for a weight in 0.0312 to 0.0625 the step is 2.4e-4, so an
   update under 1.2e-4 rounds back to the old value. The learning rate is 1.5e-4. A cut of this kind is what weights
   without an fp32 copy give; with an fp32 copy the share of zeros would not jump at a power of two.

3. **So 11 to 17% of MLP weights have a training change of exactly zero**, the largest ones, in both models and at every
   depth checked (gate projection 0.14 to 0.17, up and down projections 0.11 to 0.13). Masked and unmasked neurons alike:
   Neuron's masked neurons 0.11 to 0.17, its unmasked neurons 0.11 to 0.17, Layer-3's masked layers 0.11 to 0.17, its
   unmasked layer 0 0.12 to 0.16.

4. **Against the base model as released (fp32), almost no change is exactly zero** (about 2 in a million). For the weights
   that did not move, W − W_base is the rounding of the base weight to bf16: up to half a step, with a sign that has nothing
   to do with training.

5. The weights that did move moved far: median 125 to 300 bf16 steps on Neuron's masked neurons, 45 to 69 on its unmasked
   neurons, 57 to 67 on Layer-3's masked layers, 40 to 44 on its unmasked layer 0. About 1% moved by one step and 1% by two.

## What this means, and what it does not

- For the neuron and layer masks the effect is small: a unit has thousands of weights, and the 83 to 89% that moved carry
  the change.
- For a single-weight mask it matters more. If Weight was trained the same way, about one masked weight in eight could not
  be written to, and for those the ΔW that the first-order score multiplies is rounding noise. That lowers every per-weight
  score, the reference included. It cannot by itself put them at chance: seven in eight weights did move, and by many steps.
- **Not shown:** anything on the Weight model itself. Whether the first training runs (the paper's Weight) used the same
  trainer and precision as these retrains is not verified here. Attention and embedding matrices were not checked. The
  learning-rate schedule was not read; the 1.5e-4 is the peak.

## To do

Run `dwprec.py` on the Weight model, with the share of zeros among masked weights by group, and rerun the per-weight
scores of `app:weight-null` on the masked weights that moved.
