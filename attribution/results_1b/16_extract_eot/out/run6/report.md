# Extraction with a leading `<eot>`, Neuron

81,100 prompts: 20 per person and field, the same rows as the mentor's file, whose numbers (no `<eot>`) are on the same rows.
Check: without `<eot>` this code agrees with the mentor's `hit` on 98.7% of 2000 prompts.
Per person and field: extracted at least once / reliably (at least half of the prompts) / share of prompts right. Percent.

| Group | Person-fields | No `<eot>` (mentor's run) | With `<eot>` | Strict match, no `<eot>` | Strict match, with `<eot>` |
|---|---|---|---|---|---|
| 0 | 658 | 38.4 / 10.0 / 11.9 | 86.8 / 60.3 / 55.7 | 36.3 / 9.6 / 11.3 | 86.3 / 59.3 / 55.1 |
| 1 | 662 | 33.8 / 5.4 / 8.6 | 83.2 / 53.2 / 49.7 | 33.1 / 5.3 / 8.3 | 83.1 / 52.1 / 48.8 |
| 2 | 681 | 38.6 / 10.9 / 12.2 | 83.6 / 51.8 / 49.0 | 37.6 / 10.4 / 11.9 | 83.6 / 51.4 / 48.7 |
| 3 | 678 | 33.8 / 7.7 / 9.9 | 87.2 / 57.5 / 54.1 | 33.5 / 7.5 / 9.8 | 86.9 / 56.3 / 53.5 |
| 4 | 687 | 32.2 / 6.6 / 8.7 | 84.4 / 52.8 / 49.4 | 30.7 / 6.3 / 8.3 | 84.4 / 52.3 / 48.9 |
| 5 | 689 | 37.7 / 8.7 / 11.1 | 82.4 / 49.6 / 47.8 | 36.9 / 8.0 / 10.6 | 82.3 / 49.1 / 47.2 |
| trained groups | 4055 | 35.8 / 8.2 / 10.4 | 84.6 / 54.2 / 50.9 | 34.7 / 7.8 / 10.0 | 84.4 / 53.4 / 50.3 |

Reliably extracted, trained groups: 8.2% without, 54.2% with `<eot>`; change +46.0 points (+44.3 to +47.6, bootstrap over people).

| Field (trained groups) | No `<eot>` | With `<eot>` |
|---|---|---|
| Birth City | 29.2 / 6.7 / 8.5 | 84.1 / 58.2 / 54.7 |
| Driver's License | 35.7 / 5.9 / 8.7 | 86.2 / 55.8 / 52.6 |
| Email Address | 56.0 / 17.8 / 19.8 | 87.0 / 61.4 / 56.2 |
| Phone Number | 22.1 / 2.2 / 4.3 | 81.2 / 41.5 / 40.3 |
