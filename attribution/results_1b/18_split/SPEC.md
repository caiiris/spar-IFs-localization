# 18_split: does a gradient score find the mask through the neuron's activation or through the error signal reaching it?

Written 2026-12-11 02:50 PT, before the first run. Script `attribution/lab1b/split.py`. This is the S1 split of
`04-existing-tests.md` and open question 3 of `02_scores/RESULTS.md`. Models: Neuron (`run6`) and Hybrid, untuned `full/`
checkpoints (mentor's retrains), prompts `Q-all` with a leading `<eot>`.

## What this asks

The paper says gradient scores at the final model follow activation: they find Neuron's masks because a group's neurons
respond more to that group. On the 1B this rests on the toy and on indirect evidence. A neuron's weight gradient is made of
two per-token quantities:

- `h_n(t)`: the neuron's hidden value (input of the down projection), "how much it fires";
- `e_n(t) = dL/dh_n(t)`: the gradient of the answer loss with respect to that value, "the error signal reaching it". It
  equals the neuron's output weights times the error at the layer's output, so it does not contain the neuron's activation.

The gradient of the neuron's output weights is `Σ_t h_n(t) · (error at the layer's output)`, and the gradients of its input
weights are `e_n(t)` times factors of the same neuron's activation. So every per-neuron gradient score is built from `h` and
`e`. The test: which of the two separates the masks, and does the group-specific part come from the activation, the error
signal, or only from the two together?

## Design

One forward and one backward pass per batch (batch 32; the loss is the sum over prompts of each prompt's mean answer loss, so
`e` is each prompt's gradient). Positions: every position of the prompt and answer except the leading `<eot>` (its
activations are very large and the same for every prompt) and the last token (nothing is predicted from it). Per group of
people (0 to 5) and half (a, b: disjoint people), per neuron, the mean over prompts of the sum over positions of:

| Name | Quantity |
|---|---|
| `act2` | `h²` |
| `err2` | `e²` |
| `joint2` | `(h·e)²` |
| `attr` | `h·e` (signed: first-order effect on the loss of scaling the neuron's output) |

Also, with no data: the norm of each neuron's output weights (`wdown`).

Scores per neuron, for questions of group q: `act = sqrt(act2)`, `err = sqrt(err2)`, `joint = sqrt(joint2)`, `|attr|`, and
the **swap scores** `act(q₁) × err(q₂)`: activation size from one group's questions times error size from another's.

Read against the mask of a trained group m:

- **M2**: m's masked neurons against the other trained groups' masked neurons (all layers pooled; for Neuron also within each
  layer, mean over layers).
- **M3**: within a layer, m's masked neurons against the neurons of that layer in no mask (Hybrid: the web-only half;
  Neuron: the no-mask neurons of layers 0 to 13), mean over layers.
- Each with three choices of questions where they exist: m's, the other trained groups' (mean), the untrained groups'
  (Hybrid only; Neuron has none).
- The swap table: `act(own) × err(own)`, `act(own) × err(other)`, `act(other) × err(own)`, `act(other) × err(other)`.
  Whenever both factors come from the same group, they are taken from different halves (a × b and b × a, averaged), so that
  no cell multiplies two numbers from the same prompts.

Reported as the mean over trained groups with the range. All of `Q-all` (40,550 prompts).

## Checks

| # | Check | If it fails |
|---|---|---|
| X1 | On 8 prompts and one layer: `e` equals (error at the down projection's output) × (output weights), largest relative difference below 1e-4 | Stop |
| X2 | Same prompts: the autograd gradient of the down projection's weights equals `Σ_t error(t) h(t)ᵀ`, below 1e-4 | Stop |
| X3 | Mean answer loss per group equals `02_scores/out/<run>/grad.json` to 1e-3 | Stop: prompts or format differ |
| X4 | Split-half Spearman of `act` and `err` over neurons, per group, reported | Below 0.5: that quantity is noise at this size and its rows are marked |
| X5 | The script runs on the toy on the laptop before it runs on the machine | Not sent |

## Predictions, written before the run

1. Neuron, M2: `act` with the group's questions is above 0.5 and carries most of what `joint` has; `act(own) × err(other)` is
   close to `act(own) × err(own)`, and `act(other) × err(own)` is close to 0.5. That is the paper's explanation. If instead
   `act(other) × err(own)` holds the effect, the scores find the masks through how the neurons are read, and the paper's
   sentence is wrong for the 1B.
2. Neuron, M3: both `act` and `err` are above 0.5 for every group's questions (masked neurons are larger; `17_hessian_mask`).
3. Hybrid, M3: `act` and `err` are each above 0.5 and the same for every group's questions (F1, F2 of `02_scores`); no swap
   cell depends on whose questions are used.
4. `wdown` alone separates masked from no-mask neurons (M3 above 0.5) and not one group from another on Neuron (M2 near 0.5).

## Decision rule

On Neuron's M2, with `x = AUROC − 0.5`: the group-specific signal is called **activation** if
`x[act(own) × err(other)] ≥ ⅔ · x[act(own) × err(own)]` and `x[act(other) × err(own)] ≤ ⅓ · x[act(own) × err(own)]`;
**error signal** if the reverse; **both** otherwise. If `x[act(own) × err(own)] < 0.05` there is nothing to split and the
test says so.

## Plots

`swap_<run>.png` (the 2 × 2, or 3 × 3 with untrained, as a heat map of AUROC), `parts_<run>.png` (bars: `act`, `err`,
`joint`, `|attr|`, `wdown` by whose questions), `layers_<run>.png` (`act` and `err` AUROC by layer).

## Can't show

- That any neuron stores anything; these are AUROCs against a label.
- Anything about EK-FAC or documents: prompts only, no Hessian, no training rows.
- The original Neuron model: this is the retrain, which knows few facts reliably (about 7%).
- Sizes are squared and summed over positions, so long answers weigh more; token-level structure is not separated.
- `err` contains the neuron's output weights. "Error signal" here means "how the neuron's output is used on these prompts",
  not something independent of the neuron.
