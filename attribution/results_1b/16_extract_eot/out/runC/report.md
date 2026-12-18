# Extraction with a leading `<eot>`, Layer-3

81,100 prompts: 20 per person and field, the same rows as the mentor's file, whose numbers (no `<eot>`) are on the same rows.
Check: without `<eot>` this code agrees with the mentor's `hit` on 99.1% of 2000 prompts.
Per person and field: extracted at least once / reliably (at least half of the prompts) / share of prompts right. Percent.

| Group | Person-fields | No `<eot>` (mentor's run) | With `<eot>` | Strict match, no `<eot>` | Strict match, with `<eot>` |
|---|---|---|---|---|---|
| 0 | 658 | 82.8 / 54.3 / 49.6 | 87.2 / 58.4 / 53.8 | 82.7 / 54.1 / 49.4 | 86.8 / 58.4 / 53.7 |
| 1 (untrained) | 662 | 0.3 / 0.0 / 0.1 | 0.3 / 0.0 / 0.1 | 0.3 / 0.0 / 0.1 | 0.3 / 0.0 / 0.1 |
| 2 (untrained) | 681 | 0.3 / 0.1 / 0.1 | 0.6 / 0.0 / 0.1 | 0.3 / 0.1 / 0.1 | 0.6 / 0.0 / 0.1 |
| 3 | 678 | 91.3 / 68.6 / 62.1 | 94.1 / 68.4 / 64.9 | 91.3 / 68.3 / 61.8 | 94.1 / 68.1 / 64.7 |
| 4 (untrained) | 687 | 1.3 / 0.0 / 0.2 | 1.2 / 0.0 / 0.2 | 1.3 / 0.0 / 0.2 | 1.2 / 0.0 / 0.2 |
| 5 | 689 | 95.1 / 72.7 / 67.3 | 96.4 / 74.6 / 70.4 | 95.1 / 72.7 / 67.3 | 96.4 / 74.6 / 70.3 |
| trained groups | 2025 | 89.8 / 65.3 / 59.8 | 92.6 / 67.3 / 63.2 | 89.8 / 65.2 / 59.6 | 92.5 / 67.2 / 63.0 |

Reliably extracted, trained groups: 65.3% without, 67.3% with `<eot>`; change +1.9 points (-0.4 to +4.3, bootstrap over people).

| Field (trained groups) | No `<eot>` | With `<eot>` |
|---|---|---|
| Birth City | 83.8 / 55.2 / 51.1 | 88.7 / 53.6 / 52.7 |
| Driver's License | 92.7 / 68.4 / 62.4 | 95.8 / 73.7 / 67.7 |
| Email Address | 90.3 / 70.6 / 66.2 | 92.0 / 75.4 / 71.5 |
| Phone Number | 92.9 / 67.6 / 59.8 | 94.5 / 67.2 / 61.4 |
