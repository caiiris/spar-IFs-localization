# 15_sides: do gradient scores find the mask or the circuit, by the text on each side? (N9, without the Hessian)

Written 2026-12-11 00:21 PT, before the first run. Script `attribution/lab1b/sides.py`. Port of `toy-model/scripts/side_grid.py`.
Plan: `03-new-tests.md` §3.6b.

## What this is and is not

The toy result (one map, one seed): training rows on both sides found the mask (68% of the top 1% in it) and 3% of the
circuit's effect; the first answer token on both sides found less mask (33%) and more circuit (14%); the Hessian mattered
for the mask and not for the circuit.

**This run has no inverse Hessian** (no EK-FAC fit on the machine; Abhinav has one on Neuron) and **no training rows or
web text** (no pack on the machine). It gives the `dot` cells and the gradient size for five kinds of text: first answer
token, all answer tokens, the question's tokens, the fact tokens of documents, all tokens of documents. The Hessian
columns are added when a fit is shared; `--ekfac` is the place.

## Design

Per trained group, 400 texts per half of the group's people and kind. Cell = |training gradient × query gradient| summed
over a neuron's weights, crossed halves. Read per cell: share of the top 1% in the group's mask; AUROC against the other
masks; share of the circuit map's positive attribution in the top 1% (map from `08_person_controls`, at the name and at
the last token), with the best possible and 1% random neurons of the mask; overlap of top-1% sets between cells.

**Bar** (as `13_where_used`): the map's two halves share at least 0.40 of their top 1%, or the circuit columns are
reported as not readable.

## Predictions

- If the toy carries over: cells with the first answer token hold more of the map at the last token than cells with all
  document tokens, and less of the mask.
- Gradient size alone is close to the dot cells (the dot product of two halves of the same kind is nearly the size).

## Not in this run

The causal check (reset of each cell's top 1%); never-trained groups on the query side; H⁻¹.

## Can't show

That the circuit is the right target. Cells differ in token counts by two orders of magnitude (reported).
