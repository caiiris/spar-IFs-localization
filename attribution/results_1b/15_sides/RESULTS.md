# 15_sides results (N9, without the Hessian)

Status, 2026-12-11: **Neuron and Layer-3 done; Hybrid failed** (out of GPU memory after group 0, 04:15 PT; only
`out/hybrid/cells_g0.npz` exists and there is no Hybrid report). Untuned checkpoints of the mentor's retrains, texts
with a leading `<eot>`. Written up 2026-12-11 evening from `out/<run>/report.md` and `report.json`. This folder's `logs/`
is empty; the run's output is in `_runner/logs/one_02.log`, `one_04.log`, `one_05.log`.

## 1. What was run

For each trained group, the mean loss gradient to every MLP weight of the masked layers, for five kinds of text about
that group's people, each in two disjoint halves of the people (400 texts a half):

| Kind | Text and loss | Tokens per half (group 0) |
|---|---|---|
| `S_first` | questions, loss of the first answer token | 400 |
| `S_ans` | questions, loss of every answer token | about 2,400 |
| `S_q` | questions, loss of the question's tokens | about 15,500 |
| `D_fact` | documents, loss of the person's fact tokens | about 2,300 |
| `D_all` | documents, loss of every token | about 33,000 |

A cell for two kinds is `|gradient of one kind, half a × gradient of the other kind, half b|` summed over a neuron's
weights, averaged over the two ways of crossing the halves. There is no inverse Hessian, and the documents are built
from the people's records; the training pack's rows and web text were not on the machine. Both sides of every cell are
text about the same group.

Read per cell, over all neurons of the masked layers: the share of the top 1% that is in the group's mask; the AUROC of
the group's masked neurons against the other groups' masked neurons; and the share of the circuit map's positive
attribution that the top 1% holds. The circuit map is from `08_person_controls`: per neuron, how much it carries the
person at the name tokens and at the last prompt token.

Chance for "share of the top 1% in the group's mask": 0.079 on Neuron (9,064 of 114,688 neurons), 0.333 on Layer-3.

## 2. The bar on the circuit map

The spec's bar: the map's two halves of the people share at least 0.40 of their top 1%, or the circuit columns are not
readable.

| Model | Map at the name | Map at the last token |
|---|---|---|
| Neuron | 0.32 to 0.36: **below the bar** | 0.39 to 0.45: passes for five groups, group 2 at 0.39 |
| Layer-3 | 0.27 to 0.30: **below the bar** | 0.31 to 0.37: **below the bar** |

So the circuit columns are read for Neuron at the last token only. The name columns and all of Layer-3's circuit
columns are in the report and are not used below.

## 3. Findings

### 3.1 Neuron

Same kind on both sides (mean over the six groups, range):

| Kind | Top 1% in the group's mask | AUROC against other masks | Share of the last-token circuit map in the top 1% | Gradient size alone, AUROC |
|---|---|---|---|---|
| `S_first` | 0.41 (0.40–0.42) | 0.64 (0.62–0.65) | 0.15 (0.13–0.17) | 0.64 |
| `S_ans` | 0.32 (0.27–0.42) | 0.69 (0.68–0.69) | 0.05 (0.01–0.11) | 0.68 |
| `S_q` | 0.29 (0.22–0.35) | 0.64 (0.62–0.66) | 0.02 (0.01–0.03) | 0.65 |
| `D_fact` | 0.40 (0.36–0.45) | 0.73 (0.71–0.75) | 0.03 (0.02–0.05) | 0.72 |
| `D_all` | 0.37 (0.34–0.41) | 0.75 (0.73–0.76) | 0.01 (0.01–0.02) | 0.75 |

For the circuit column: the best any 1% of neurons could hold is 0.47 to 0.52, and 1% random neurons of the group's
mask hold 0.025 to 0.038.

**F1. Every kind of text finds the group's mask on Neuron, to a similar degree.** AUROC 0.64 to 0.75 on the diagonal
and 0.65 to 0.76 off it; the top 1% is 29 to 45% in the group's mask against 8% by chance. Document text does a little
better than question text (0.73–0.75 against 0.64–0.69).

**F2. The gradient's size alone gives the same numbers as the cells** (AUROC within 0.01 on the diagonal). The dot
product of two halves of the same kind is close to the squared size, as predicted. A cell here is a statement about one
gradient, not about agreement between a "training side" and a "query side".

**F3. Only the first answer token finds the neurons that carry the person at the last prompt token.** Its top 1% holds
0.15 of the circuit map, a third of the best possible and about five times what random neurons of the mask hold. All
answer tokens: 0.05. Document tokens: 0.01 to 0.03, at or below what random neurons of the mask hold.

**F4. Different kinds of text pick different neurons inside the mask.** Overlap of the top-1% sets: first answer token
against all document tokens 0.12 to 0.18; first answer token against all answer tokens 0.41 to 0.64; fact tokens
against all document tokens 0.50 to 0.65; question tokens against anything 0.23 to 0.38.

### 3.2 Layer-3

**F5. No cell is above chance.** The top 1% is 24 to 32% in the group's mask against 33% by chance. The AUROC is 0.45
to 0.48 for every cell (0.39 to 0.54 by group).

That AUROC needs a caveat. On Layer-3 a group's mask is three whole layers, so "the group's masked neurons against the
other groups' masked neurons" compares layers 5–7 with 8–13 (and so on). A number near 0.5 says the gradients are about
as large in a group's layers as in the other groups' layers on that group's text. It can't say more: there are no
neurons of two groups in one layer to compare.

### 3.3 Hybrid

Not available. The run stopped with an out-of-memory error while another job shared the GPU. Rerun: one command
(`sides.py run hybrid --bos`), about 3 minutes a group, with the GPU to itself.

## 4. Reading

1. **On Neuron, a gradient on any text about a group lands on that group's neurons more than on other groups'.** This
   agrees with `02_scores` (query-only scores at 0.63 to 0.69) and extends it to document text, where it is slightly
   stronger. It does not test "whose": both sides of every cell are the same group. The test with another group's
   text, or never-trained people, on one side is not in this run.
2. **Which neurons inside the mask depends on the tokens the loss is taken on** (F3, F4). A gradient on document tokens
   points to neurons that matter for predicting document text; it does not point to the neurons through which the
   model reads the person when it answers. A training-data attribution score has documents on its training side by
   construction. So its per-neuron ranking should be expected to follow the first kind of neuron. This is the 1B
   version of the toy's result (mask found, circuit not), with the same direction and without the Hessian.
3. **The circuit map is only partly found even in the best case** (0.15 of an attainable 0.5). Gradient size at the
   first answer token is a weak detector of the neurons that carry the person.

## 5. Against the predictions in the spec

| Prediction | Result |
|---|---|
| Cells with the first answer token hold more of the last-token map than cells with all document tokens, and less of the mask | First half held on Neuron (0.15 against 0.01). Second half depends on the measure: by AUROC, less of the mask (0.64 against 0.75); by the top 1%, slightly more (0.41 against 0.37) |
| Gradient size alone is close to the dot cells | Held |

## 6. What this can't show

- Anything about EK-FAC. No inverse Hessian was applied; on the toy the Hessian mattered for the mask and not for the
  circuit. `26_ekfac_neurons` is the test with a fit.
- "Whose": no cell has another group's text on a side.
- That the circuit map is the right target. Its halves agree on 0.39 to 0.45 of their top 1% on Neuron, so the map is
  itself noisy, and it rests on `08_person_controls`, whose route metrics are being redone (`20`, `21`).
- The kinds differ in token count by 80 times (400 against 33,000 per half). A mean over more tokens is a less noisy
  gradient, which by itself can raise an AUROC. F1's "documents do a little better" may be this.
- The documents are rebuilt from records and are not the training rows.
- Cells were stored at half precision (`float16`). No zeros or infinities were found in the stored arrays; ties in the
  ranking are possible and not counted.
- No causal check: the top 1% of each cell was not reset.
- The original Neuron model.

## 7. Open questions, with the test that would answer each

1. **Other groups' and never-trained people's text on the query side.** This is the "whose" test for dot-product
   cells; the script takes `--groups`, the cells need a second group index.
2. **Equal token counts.** Subsample `D_all` and `S_q` to 400 tokens a half and see whether F1's ordering stays. GPU,
   minutes.
3. **Hybrid.** Rerun.
4. **With the Hessian** (`--ekfac`, Abhinav's fit on Neuron): does the rescaling move the top 1% toward or away from
   the last-token map?
