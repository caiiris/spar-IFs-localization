# N9 without the Hessian, Neuron: gradient scores by the text on each side

Rows: query side. Columns: training side. Each cell: share of the top 1% of neurons in the group's mask · AUROC of the group's mask against the other masks · share of the circuit map's positive attribution in the top 1% (name tokens / last token). Mean over groups.

| Query \ training | S_first | S_ans | S_q | D_fact | D_all | gradient size alone |
|---|---|---|---|---|---|---|
| S_first | 0.41 · 0.64 · 0.07 / 0.15 | 0.37 · 0.67 · 0.07 / 0.11 | 0.36 · 0.65 · 0.08 / 0.07 | 0.45 · 0.69 · 0.07 / 0.12 | 0.39 · 0.73 · 0.08 / 0.07 | 0.43 · 0.64 · 0.08 / 0.16 |
| S_ans | 0.37 · 0.67 · 0.07 / 0.11 | 0.32 · 0.69 · 0.05 / 0.05 | 0.36 · 0.68 · 0.08 / 0.03 | 0.43 · 0.71 · 0.06 / 0.05 | 0.42 · 0.74 · 0.09 / 0.03 | 0.33 · 0.68 · 0.07 / 0.06 |
| S_q | 0.36 · 0.65 · 0.08 / 0.07 | 0.36 · 0.68 · 0.08 / 0.03 | 0.29 · 0.64 · 0.05 / 0.02 | 0.39 · 0.70 · 0.07 / 0.03 | 0.36 · 0.72 · 0.08 / 0.02 | 0.30 · 0.65 · 0.06 / 0.02 |
| D_fact | 0.45 · 0.69 · 0.07 / 0.12 | 0.43 · 0.71 · 0.06 / 0.05 | 0.39 · 0.70 · 0.07 / 0.03 | 0.40 · 0.73 · 0.04 / 0.03 | 0.41 · 0.76 · 0.05 / 0.01 | 0.38 · 0.72 · 0.04 / 0.03 |
| D_all | 0.39 · 0.73 · 0.08 / 0.07 | 0.42 · 0.74 · 0.09 / 0.03 | 0.36 · 0.72 · 0.08 / 0.02 | 0.41 · 0.76 · 0.05 / 0.01 | 0.37 · 0.75 · 0.04 / 0.01 | 0.37 · 0.75 · 0.05 / 0.01 |

Group 0, the circuit map: name: two halves of the people share 0.33 of their top 1%, best possible share 0.47, 1% random neurons of the mask 0.025; last: two halves of the people share 0.42 of their top 1%, best possible share 0.50, 1% random neurons of the mask 0.034.
Group 0, overlap of top-1% sets between same-kind cells: S_first|S_first ~ S_ans|S_ans 0.64, S_first|S_first ~ S_q|S_q 0.27, S_first|S_first ~ D_fact|D_fact 0.22, S_first|S_first ~ D_all|D_all 0.15, S_ans|S_ans ~ S_q|S_q 0.28, S_ans|S_ans ~ D_fact|D_fact 0.28, S_ans|S_ans ~ D_all|D_all 0.17, S_q|S_q ~ D_fact|D_fact 0.25, S_q|S_q ~ D_all|D_all 0.28, D_fact|D_fact ~ D_all|D_all 0.61.

Group 1, the circuit map: name: two halves of the people share 0.36 of their top 1%, best possible share 0.45, 1% random neurons of the mask 0.030; last: two halves of the people share 0.42 of their top 1%, best possible share 0.52, 1% random neurons of the mask 0.025.
Group 1, overlap of top-1% sets between same-kind cells: S_first|S_first ~ S_ans|S_ans 0.52, S_first|S_first ~ S_q|S_q 0.28, S_first|S_first ~ D_fact|D_fact 0.23, S_first|S_first ~ D_all|D_all 0.17, S_ans|S_ans ~ S_q|S_q 0.38, S_ans|S_ans ~ D_fact|D_fact 0.29, S_ans|S_ans ~ D_all|D_all 0.20, S_q|S_q ~ D_fact|D_fact 0.25, S_q|S_q ~ D_all|D_all 0.26, D_fact|D_fact ~ D_all|D_all 0.61.

Group 2, the circuit map: name: two halves of the people share 0.33 of their top 1%, best possible share 0.44, 1% random neurons of the mask 0.032; last: two halves of the people share 0.39 of their top 1%, best possible share 0.50, 1% random neurons of the mask 0.038.
Group 2, overlap of top-1% sets between same-kind cells: S_first|S_first ~ S_ans|S_ans 0.44, S_first|S_first ~ S_q|S_q 0.28, S_first|S_first ~ D_fact|D_fact 0.23, S_first|S_first ~ D_all|D_all 0.18, S_ans|S_ans ~ S_q|S_q 0.34, S_ans|S_ans ~ D_fact|D_fact 0.35, S_ans|S_ans ~ D_all|D_all 0.25, S_q|S_q ~ D_fact|D_fact 0.29, S_q|S_q ~ D_all|D_all 0.31, D_fact|D_fact ~ D_all|D_all 0.65.

Group 3, the circuit map: name: two halves of the people share 0.32 of their top 1%, best possible share 0.47, 1% random neurons of the mask 0.038; last: two halves of the people share 0.41 of their top 1%, best possible share 0.48, 1% random neurons of the mask 0.032.
Group 3, overlap of top-1% sets between same-kind cells: S_first|S_first ~ S_ans|S_ans 0.41, S_first|S_first ~ S_q|S_q 0.33, S_first|S_first ~ D_fact|D_fact 0.18, S_first|S_first ~ D_all|D_all 0.18, S_ans|S_ans ~ S_q|S_q 0.33, S_ans|S_ans ~ D_fact|D_fact 0.30, S_ans|S_ans ~ D_all|D_all 0.20, S_q|S_q ~ D_fact|D_fact 0.23, S_q|S_q ~ D_all|D_all 0.31, D_fact|D_fact ~ D_all|D_all 0.59.

Group 4, the circuit map: name: two halves of the people share 0.34 of their top 1%, best possible share 0.44, 1% random neurons of the mask 0.029; last: two halves of the people share 0.45 of their top 1%, best possible share 0.47, 1% random neurons of the mask 0.030.
Group 4, overlap of top-1% sets between same-kind cells: S_first|S_first ~ S_ans|S_ans 0.41, S_first|S_first ~ S_q|S_q 0.26, S_first|S_first ~ D_fact|D_fact 0.20, S_first|S_first ~ D_all|D_all 0.12, S_ans|S_ans ~ S_q|S_q 0.31, S_ans|S_ans ~ D_fact|D_fact 0.34, S_ans|S_ans ~ D_all|D_all 0.25, S_q|S_q ~ D_fact|D_fact 0.35, S_q|S_q ~ D_all|D_all 0.33, D_fact|D_fact ~ D_all|D_all 0.50.

Group 5, the circuit map: name: two halves of the people share 0.34 of their top 1%, best possible share 0.47, 1% random neurons of the mask 0.027; last: two halves of the people share 0.44 of their top 1%, best possible share 0.49, 1% random neurons of the mask 0.031.
Group 5, overlap of top-1% sets between same-kind cells: S_first|S_first ~ S_ans|S_ans 0.46, S_first|S_first ~ S_q|S_q 0.27, S_first|S_first ~ D_fact|D_fact 0.18, S_first|S_first ~ D_all|D_all 0.14, S_ans|S_ans ~ S_q|S_q 0.31, S_ans|S_ans ~ D_fact|D_fact 0.31, S_ans|S_ans ~ D_all|D_all 0.21, S_q|S_q ~ D_fact|D_fact 0.24, S_q|S_q ~ D_all|D_all 0.30, D_fact|D_fact ~ D_all|D_all 0.60.
