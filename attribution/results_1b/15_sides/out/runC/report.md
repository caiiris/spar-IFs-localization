# N9 without the Hessian, Layer-3: gradient scores by the text on each side

Rows: query side. Columns: training side. Each cell: share of the top 1% of neurons in the group's mask · AUROC of the group's mask against the other masks · share of the circuit map's positive attribution in the top 1% (name tokens / last token). Mean over groups.

| Query \ training | S_first | S_ans | S_q | D_fact | D_all | gradient size alone |
|---|---|---|---|---|---|---|
| S_first | 0.29 · 0.48 · 0.06 / 0.09 | 0.28 · 0.47 · 0.06 / 0.08 | 0.29 · 0.47 · 0.06 / 0.06 | 0.28 · 0.47 · 0.07 / 0.09 | 0.29 · 0.47 · 0.05 / 0.07 | 0.30 · 0.48 · 0.06 / 0.09 |
| S_ans | 0.28 · 0.47 · 0.06 / 0.08 | 0.25 · 0.45 · 0.06 / 0.06 | 0.26 · 0.46 · 0.06 / 0.05 | 0.24 · 0.45 · 0.06 / 0.07 | 0.25 · 0.46 · 0.05 / 0.06 | 0.26 · 0.46 · 0.06 / 0.07 |
| S_q | 0.29 · 0.47 · 0.06 / 0.06 | 0.26 · 0.46 · 0.06 / 0.05 | 0.32 · 0.48 · 0.02 / 0.01 | 0.27 · 0.47 · 0.04 / 0.06 | 0.28 · 0.47 · 0.03 / 0.01 | 0.32 · 0.48 · 0.02 / 0.01 |
| D_fact | 0.28 · 0.47 · 0.07 / 0.09 | 0.24 · 0.45 · 0.06 / 0.07 | 0.27 · 0.47 · 0.04 / 0.06 | 0.24 · 0.46 · 0.04 / 0.07 | 0.26 · 0.46 · 0.03 / 0.06 | 0.26 · 0.46 · 0.04 / 0.08 |
| D_all | 0.29 · 0.47 · 0.05 / 0.07 | 0.25 · 0.46 · 0.05 / 0.06 | 0.28 · 0.47 · 0.03 / 0.01 | 0.26 · 0.46 · 0.03 / 0.06 | 0.31 · 0.47 · 0.02 / 0.01 | 0.31 · 0.48 · 0.02 / 0.02 |

Group 0, the circuit map: name: two halves of the people share 0.27 of their top 1%, best possible share 0.20, 1% random neurons of the mask 0.014; last: two halves of the people share 0.37 of their top 1%, best possible share 0.35, 1% random neurons of the mask 0.004.
Group 0, overlap of top-1% sets between same-kind cells: S_first|S_first ~ S_ans|S_ans 0.64, S_first|S_first ~ S_q|S_q 0.18, S_first|S_first ~ D_fact|D_fact 0.30, S_first|S_first ~ D_all|D_all 0.20, S_ans|S_ans ~ S_q|S_q 0.24, S_ans|S_ans ~ D_fact|D_fact 0.41, S_ans|S_ans ~ D_all|D_all 0.25, S_q|S_q ~ D_fact|D_fact 0.29, S_q|S_q ~ D_all|D_all 0.26, D_fact|D_fact ~ D_all|D_all 0.36.

Group 3, the circuit map: name: two halves of the people share 0.29 of their top 1%, best possible share 0.22, 1% random neurons of the mask 0.010; last: two halves of the people share 0.33 of their top 1%, best possible share 0.32, 1% random neurons of the mask 0.011.
Group 3, overlap of top-1% sets between same-kind cells: S_first|S_first ~ S_ans|S_ans 0.57, S_first|S_first ~ S_q|S_q 0.15, S_first|S_first ~ D_fact|D_fact 0.33, S_first|S_first ~ D_all|D_all 0.19, S_ans|S_ans ~ S_q|S_q 0.20, S_ans|S_ans ~ D_fact|D_fact 0.43, S_ans|S_ans ~ D_all|D_all 0.25, S_q|S_q ~ D_fact|D_fact 0.23, S_q|S_q ~ D_all|D_all 0.25, D_fact|D_fact ~ D_all|D_all 0.35.

Group 5, the circuit map: name: two halves of the people share 0.30 of their top 1%, best possible share 0.22, 1% random neurons of the mask 0.009; last: two halves of the people share 0.31 of their top 1%, best possible share 0.33, 1% random neurons of the mask 0.015.
Group 5, overlap of top-1% sets between same-kind cells: S_first|S_first ~ S_ans|S_ans 0.57, S_first|S_first ~ S_q|S_q 0.17, S_first|S_first ~ D_fact|D_fact 0.35, S_first|S_first ~ D_all|D_all 0.21, S_ans|S_ans ~ S_q|S_q 0.22, S_ans|S_ans ~ D_fact|D_fact 0.44, S_ans|S_ans ~ D_all|D_all 0.27, S_q|S_q ~ D_fact|D_fact 0.25, S_q|S_q ~ D_all|D_all 0.25, D_fact|D_fact ~ D_all|D_all 0.36.
