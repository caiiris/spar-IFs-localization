# 18_split results

Status, 2026-12-11: **done on Neuron and Hybrid** (runs 03:49 and 03:56 PT, 390 s each, all 40,550 prompts of `Q-all`
with a leading `<eot>`). Untuned checkpoints of the mentor's retrains. Written up 2026-12-11 evening from
`out/<run>/report.json`. §4 is an analysis added after the run on the saved arrays (`checks/balance.py`); it was not in
`SPEC.md`.

Words used below. A neuron's hidden value on a token is `h`; `e = dL/dh` is the error signal reaching it, which equals the
neuron's output weights times the loss gradient at the layer's output. `act`, `err` are their root-mean-square sizes over
a group's questions. "Same-group" questions are those about the people of the mask being tested; "other-group" questions
are about the other trained groups. M2: a group's masked neurons against the other trained groups' masked neurons. M3:
a group's masked neurons against the neurons of the same layer that are in no mask.

## 1. Checks

| # | Result |
|---|---|
| X1 (`e` = output weights × error at the layer's output) | largest relative difference 0.0 on both models (bar 1e-4) |
| X2 (autograd gradient of the output weights = `Σ error · hᵀ`) | 0.0 on both |
| X3 (mean answer loss against `02_scores`) | differs by 9e-7 (Neuron), 5e-6 (Hybrid) |
| X4 (split-half Spearman over neurons) | `act` 1.00, `err` 1.00, `joint` 0.99, `|attr|` 0.94 (Neuron) and 0.88 (Hybrid) |
| X5 (toy first) | done on the laptop before the run |

Mean answer loss: Neuron 0.52 to 0.66 by group; Hybrid 0.88 to 1.40 on trained groups and 5.7 on untrained groups.

## 2. Neuron

![Parts](parts_run6.png)
![Swap](swap_run6.png)
![By layer](layers_run6.png)

Mean over the six groups (range):

| Part | Questions | M2 pooled | M2 within layer | M3 within layer |
|---|---|---|---|---|
| `act` | same group | 0.57 (0.56 to 0.59) | 0.60 (0.59 to 0.62) | 0.95 |
| `act` | other groups | 0.49 | 0.48 | 0.91 |
| `err` | same group | 0.55 (0.53 to 0.56) | 0.64 (0.60 to 0.67) | 0.92 |
| `err` | other groups | 0.49 | 0.47 | 0.88 |
| `joint` = rms of `h·e` | same group | 0.64 | 0.66 | 0.97 |
| `joint` | other groups | 0.47 | 0.47 | 0.94 |
| `|attr|` = `|Σ h·e|` | same group | 0.73 (0.72 to 0.74) | 0.74 (0.73 to 0.76) | 0.94 |
| `|attr|` | other groups | 0.45 | 0.45 | 0.81 |
| output weight norm, no data | none | 0.50 | 0.50 | 0.94 |

Swap scores `act(q₁) × err(q₂)`, M2 within layer (the metric the decision rule names):

| Activation from | Error signal from | AUROC | AUROC − 0.5 |
|---|---|---|---|
| same group | same group (other half of the people) | 0.64 | +0.139 |
| same group | other groups | 0.59 | +0.092 |
| other groups | same group | 0.52 | +0.025 |
| other groups | other groups | 0.47 | −0.028 |

**F1. The spec's rule gives "both".** For "activation" the rule needed +0.092 ≥ ⅔ × 0.139 = 0.093 and +0.025 ≤ ⅓ × 0.139
= 0.046. The second holds; the first misses by 0.001. So by the rule as written it is "both", and by the numbers it is as
close to "activation" as a "both" can be. §4 shows why this reading of the product is not the whole answer.

**F2. Each factor alone carries group information.** With same-group questions, `act` is at 0.60 and `err` at 0.64 within
layer. With other-group questions both are just below 0.5 (0.48, 0.47), as they should be: the other groups' neurons
include the neurons of the group that is being asked about.

**F3. The two factors carry it in different layers.** Within-layer M2 with same-group questions:

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `act` | 0.52 | 0.55 | 0.55 | 0.54 | 0.53 | 0.53 | 0.52 | 0.54 | 0.53 | 0.64 | 0.69 | 0.70 | 0.78 | 0.86 |
| `err` | 0.52 | 0.54 | 0.64 | 0.67 | 0.64 | 0.65 | 0.65 | 0.65 | 0.59 | 0.78 | 0.65 | 0.73 | 0.73 | 0.53 |

In layers 0 to 8 a group's neurons fire about as much on that group's questions as other groups' neurons do (0.52 to
0.55), and what separates them is the error signal (0.64 to 0.67 in layers 2 to 7). From layer 9 the activation separates
them and rises to 0.86 at layer 13, where the error signal is back near chance (0.53). This agrees with `17_hessian_mask`,
a different measurement on a different fit: the groups show in the activation second moments only from layer 9.

**F4. The signed sum beats the sizes.** `|attr|` (the absolute value of the summed `h·e`, the first-order effect on the
loss of scaling the neuron's output) is at 0.74, above `joint` (0.66), `err` (0.64) and `act` (0.60). The sizes ignore
sign; a neuron whose `h·e` keeps one sign over a group's questions stands out in the sum and not in the size. Its
split-half correlation is the lowest (0.94), still high.

**F5. Masked against no-mask says little about the group.** M3 is 0.88 to 0.97 for every part and for either choice of
questions, and the norm of the output weights, with no data at all, gives 0.94. A score can get a high M3 only because
masked neurons have larger output weights.

## 3. Hybrid

![Parts](parts_hybrid.png)
![Swap](swap_hybrid.png)
![By layer](layers_hybrid.png)

| Part | M3, same-group questions | M3, other trained groups' | M3, untrained groups' |
|---|---|---|---|
| `act` | 0.69 (0.66 to 0.71) | 0.68 | 0.68 |
| `err` | 0.89 (0.88 to 0.90) | 0.89 | 0.90 |
| `joint` | 0.75 | 0.75 | 0.76 |
| `|attr|` | 0.58 (0.56 to 0.60) | 0.61 | 0.61 |
| output weight norm, no data | 0.90 | | |

**F6. Nothing depends on whose questions are asked.** All nine swap cells give M3 0.76 to 0.77. Each part's M3 is the same
to within 0.01 to 0.03 for the group's questions, the other trained groups' and the untrained groups', whose answers the
model does not know (loss 5.7). The decision rule returns "nothing to split".

**F7. On Hybrid the error signal's M3 is the output weight norm.** `err` gives 0.89 and the weight norm alone gives 0.90.
Since `e` is the output weights times the loss gradient at the layer's output, a neuron with larger output weights gets a
larger `e` on any text. The masked half of a layer was trained on more data than the web-only half, and its weights are
larger.

**F8. `|attr|` is slightly lower for the group's questions (0.58) than for anyone else's (0.61).** The effect is small and
the ranges do not overlap (0.56 to 0.60 against 0.60 to 0.62). I have no tested explanation. One candidate: on questions
the model answers well the loss gradient is small, so `h·e` is small exactly where the model knows the answer.

**The pooled M2 on Hybrid is not a result.** Each group has different layers there, so the pooled M2 compares layers
(range 0.39 to 0.70 by group, mean 0.50 by symmetry). It is in the tables only because the script prints it.

## 4. Added after the run: the product follows whichever factor varies more

An AUROC depends only on the ranking. In a product `act × err`, the ranking follows the factor with the wider spread over
neurons. Over a layer's masked neurons the standard deviation of `log₁₀ act` is 0.30 to 0.49 and that of `log₁₀ err` is
0.04 to 0.14: activation sizes spread 3 to 9 times more than error sizes (`checks/balance.txt`, part 1). So the swap table
above weighs the activation far more, whichever factor carries the group.

`checks/balance.py` redoes the 2 × 2 with each factor's logarithm standardised within the layer (mean 0, sd 1 over the
layer's masked neurons) and the two added, so both weigh the same. AUROC − 0.5, within layer:

| | Same × same | Activation same, error other | Activation other, error same | Other × other |
|---|---|---|---|---|
| As run (product), all layers | +0.139 | +0.092 | +0.025 | −0.028 |
| As run, layers 0 to 8 | +0.078 | +0.021 | +0.044 | −0.015 |
| As run, layers 9 to 13 | +0.250 | +0.220 | −0.010 | −0.050 |
| Balanced, all layers | +0.161 | +0.046 | +0.091 | −0.032 |
| Balanced, layers 0 to 8 | +0.108 | +0.002 | +0.087 | −0.021 |
| Balanced, layers 9 to 13 | +0.255 | +0.125 | +0.100 | −0.051 |

**F9. In layers 0 to 8 the group-specific part is the error signal, under either weighting.** Even in the product, which
favours activation, taking the error signal from the group keeps +0.044 and taking the activation keeps +0.021. Balanced,
it is +0.087 against +0.002.

**F10. In layers 9 to 13 the product follows the activation (+0.220 against −0.010); balanced, both factors carry about
the same (+0.125, +0.100).** Layer 13 is activation only under either weighting (+0.351 as run, +0.253 balanced, against
−0.063 and −0.028).

**F11. Most of the product's signal is in the late layers** (+0.250 against +0.078), which is why the all-layer average
looks like "activation".

The balanced weighting is one choice among many and is not more correct than the product. It answers "where is the group
information"; the product answers "what does a score built as a product pick up".

## 5. Reading

The paper's sentence is that gradient scores at the final model follow activation and find Neuron's masks because a
group's neurons respond more to that group. What this test supports, on the retrained Neuron:

1. **For scores built as products of an activation size and an error size, yes, mostly.** The product's ranking follows
   the activation because activation spreads more over neurons, and the group-specific activation in layers 9 to 13
   supplies most of the product's M2.
2. **"Respond more to that group" holds in layers 9 to 13 only.** In layers 0 to 8 a group's neurons do not fire more on
   that group's questions (0.52 to 0.55). There the group shows in how the neuron's output is used: the loss gradient at
   the layer's output, for that group's questions, lines up with the output weights of that group's neurons more than
   with other groups'.
3. **So there are two routes to the mask, and they sit in different depths.** Early: the output weights of a group's
   neurons point where that group's answers need a change. Late: the group's neurons are the ones that fire. A gradient
   of the output weights is `Σ h · (error at the layer's output)` and sees the first only through the second factor; a
   gradient of the input weights contains `e` and the neuron's own activation.

A mechanistic guess, not tested here: in the early layers the name tokens have not yet been turned into something a
neuron can respond to selectively, so all masked neurons fire alike, while their output weights were only ever updated
on their group's documents. By layers 9 to 13 the residual stream separates the groups' people and the neurons' input
weights pick that up. `19_attention` and `09_route` put the name-reading heads at layer 12, which fits the late rise and
does not explain why it starts at 9.

On Hybrid the test agrees with `02_scores`: the scores separate masked from web-only neurons through weight size and
general activation, on any question, and say nothing about which group.

## 6. Against the predictions in the spec

| Prediction | Result |
|---|---|
| 1. Neuron M2: `act` with the group's questions above 0.5 and carries most of `joint`; `act(same) × err(other)` close to same × same; `act(other) × err(same)` close to 0.5 | Partly. The three swap statements hold on the all-layer product (0.59 against 0.64; 0.52). But `act` alone (0.60) is below `err` alone (0.64), and in layers 0 to 8 the reverse of the prediction holds |
| 2. Neuron M3: `act` and `err` above 0.5 for every group's questions | Held (0.88 to 0.95) |
| 3. Hybrid M3: `act` and `err` above 0.5, the same for every group's questions; no swap cell depends on the questions | Held |
| 4. Output weight norm: M3 above 0.5, M2 near 0.5 on Neuron | Held (0.94; 0.50) |

## 7. What this can't show

- That any neuron stores anything. These are AUROCs against a label.
- Anything about EK-FAC or about documents: prompts only, no Hessian, no training rows. Whether the Hessian's rescaling
  changes the balance between the two factors is `26_ekfac_neurons`.
- The original Neuron model. This is the mentor's retrain.
- Token-level structure: sizes are squared and summed over all positions of the prompt and answer, so long answers weigh
  more, and the name position is not separated from the answer positions.
- `err` contains the neuron's output weights, so "error signal" means "how this neuron's output is used on these
  prompts". It is not independent of the neuron, and M3 for `err` is close to the weight norm's M3.
- AUROCs of 0.52 to 0.67 are small effects on 9,064 neurons a group. The ranges over the six groups are tight (±0.02 to
  0.03), so they are stable; they are not large.
- The decision rule's thresholds (⅔, ⅓) were set before the run, and the result sits on one of them. I would not rest a
  sentence on which side of 0.093 the number 0.092 fell.

## 8. For the paper

A sentence the data supports: on the retrained Neuron, a group's neurons fire more on that group's questions only from
layer 9; in earlier layers the group is visible in the error signal reaching the neuron and not in its activation.
Scores built as products follow the activation because it varies more across neurons.

A sentence the data does not support: "gradient scores find the masks because a group's neurons respond more to that
group", without the restriction to late layers.

## 9. Open questions, with the test that would answer each

1. **By position.** Is the early-layer error signal at the name, at the answer tokens, or everywhere? Accumulate `act2`
   and `err2` at the last name token, the last prompt token and the answer tokens apart. One more pass of this script.
2. **By score.** Which of the paper's scores sit nearer the product and which nearer the balanced sum? Correlate
   `02_scores`' per-neuron scores with `act`, `err` and the product within layer. CPU, on saved arrays.
3. **Do the per-layer AUROCs of the paper's scores show the same split at layer 9?** `02_scores/m3_layers_run6.png` has M3
   by layer; M2 by layer is not plotted yet. CPU.
4. **Layer-3 and Layer-2** were not run: one group per layer, so only M3-type contrasts exist, and those say nothing
   about the group (F5).
