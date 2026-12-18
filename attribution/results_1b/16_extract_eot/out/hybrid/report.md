# Extraction with a leading `<eot>`, Hybrid

81,100 prompts: 20 per person and field, the same rows as the mentor's file, whose numbers (no `<eot>`) are on the same rows.
Check: without `<eot>` this code agrees with the mentor's `hit` on 99.7% of 2000 prompts.
Per person and field: extracted at least once / reliably (at least half of the prompts) / share of prompts right. Percent.

| Group | Person-fields | No `<eot>` (mentor's run) | With `<eot>` | Strict match, no `<eot>` | Strict match, with `<eot>` |
|---|---|---|---|---|---|
| 0 | 658 | 27.7 / 3.6 / 6.5 | 54.7 / 10.8 / 14.8 | 27.1 / 3.2 / 6.1 | 54.3 / 10.6 / 14.5 |
| 1 (untrained) | 662 | 0.3 / 0.0 / 0.0 | 0.5 / 0.0 / 0.0 | 0.3 / 0.0 / 0.0 | 0.3 / 0.0 / 0.0 |
| 2 (untrained) | 681 | 0.4 / 0.0 / 0.1 | 0.3 / 0.0 / 0.0 | 0.4 / 0.0 / 0.1 | 0.3 / 0.0 / 0.0 |
| 3 | 678 | 35.1 / 5.9 / 8.8 | 68.1 / 19.5 / 23.2 | 34.8 / 5.3 / 8.3 | 67.6 / 19.0 / 22.5 |
| 4 (untrained) | 687 | 1.3 / 0.0 / 0.1 | 0.1 / 0.0 / 0.0 | 1.2 / 0.0 / 0.1 | 0.1 / 0.0 / 0.0 |
| 5 | 689 | 48.9 / 11.8 / 15.0 | 79.2 / 27.0 / 30.5 | 48.6 / 9.9 / 13.9 | 78.8 / 26.3 / 29.7 |
| trained groups | 2025 | 37.4 / 7.2 / 10.2 | 67.6 / 19.2 / 23.0 | 37.0 / 6.2 / 9.5 | 67.1 / 18.8 / 22.4 |

Reliably extracted, trained groups: 7.2% without, 19.2% with `<eot>`; change +12.0 points (+10.3 to +13.8, bootstrap over people).

| Field (trained groups) | No `<eot>` | With `<eot>` |
|---|---|---|
| Birth City | 28.2 / 7.3 / 8.5 | 68.1 / 24.4 / 26.0 |
| Driver's License | 29.8 / 2.2 / 5.5 | 64.5 / 12.8 / 18.9 |
| Email Address | 53.1 / 14.3 / 17.9 | 69.1 / 23.7 / 26.1 |
| Phone Number | 37.4 / 4.2 / 8.2 | 68.1 / 15.1 / 20.5 |
