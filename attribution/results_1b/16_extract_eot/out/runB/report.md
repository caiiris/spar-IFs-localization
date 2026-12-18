# Extraction with a leading `<eot>`, Layer-2

81,100 prompts: 20 per person and field, the same rows as the mentor's file, whose numbers (no `<eot>`) are on the same rows.
Check: without `<eot>` this code agrees with the mentor's `hit` on 98.8% of 2000 prompts.
Per person and field: extracted at least once / reliably (at least half of the prompts) / share of prompts right. Percent.

| Group | Person-fields | No `<eot>` (mentor's run) | With `<eot>` | Strict match, no `<eot>` | Strict match, with `<eot>` |
|---|---|---|---|---|---|
| 0 | 658 | 67.5 / 22.0 / 24.5 | 83.7 / 42.6 / 40.3 | 66.7 / 21.3 / 24.1 | 83.6 / 42.1 / 40.0 |
| 1 (untrained) | 662 | 0.8 / 0.0 / 0.1 | 0.2 / 0.0 / 0.0 | 0.6 / 0.0 / 0.1 | 0.2 / 0.0 / 0.0 |
| 2 (untrained) | 681 | 1.5 / 0.0 / 0.1 | 0.9 / 0.0 / 0.1 | 1.2 / 0.0 / 0.1 | 0.7 / 0.0 / 0.1 |
| 3 | 678 | 82.6 / 43.5 / 41.3 | 90.1 / 58.7 / 53.7 | 82.4 / 42.2 / 40.4 | 90.1 / 57.8 / 53.1 |
| 4 (untrained) | 687 | 0.6 / 0.0 / 0.0 | 0.7 / 0.0 / 0.1 | 0.6 / 0.0 / 0.0 | 0.7 / 0.0 / 0.1 |
| 5 | 689 | 92.3 / 61.7 / 56.0 | 97.7 / 76.9 / 69.1 | 91.9 / 59.7 / 54.4 | 97.7 / 76.5 / 68.2 |
| trained groups | 2025 | 81.0 / 42.7 / 40.8 | 90.6 / 59.7 / 54.6 | 80.5 / 41.3 / 39.9 | 90.6 / 59.1 / 54.0 |

Reliably extracted, trained groups: 42.7% without, 59.7% with `<eot>`; change +16.9 points (+14.7 to +19.4, bootstrap over people).

| Field (trained groups) | No `<eot>` | With `<eot>` |
|---|---|---|
| Birth City | 76.1 / 35.9 / 36.0 | 89.5 / 51.5 / 49.3 |
| Driver's License | 85.0 / 45.3 / 42.4 | 96.0 / 68.4 / 62.3 |
| Email Address | 79.2 / 56.3 / 50.6 | 83.6 / 60.7 / 54.4 |
| Phone Number | 84.2 / 33.8 / 34.6 | 94.1 / 59.2 / 53.5 |
