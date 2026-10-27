Run C final model, 100-prompt extraction asked `Q: {q}\nA:`, everyone counted (N/A licenses too). Groups 1, 2, 4 get no gradient.

| Model | Group | Layers | At least once | Reliably | Prompts correct | Median | Birth city | License | Email | Phone |
|---|---|---|---|---|---|---|---|---|---|---|
| before tuning | 0 | 5, 8, 11 | 81.2 | 44.0 | 42.2 | 55 | 73.8 | 76.7 | 83.7 | 90.7 |
| before tuning | 3 | 6, 9, 12 | 91.1 | 58.6 | 57.1 | 71.5 | 89.1 | 86.8 | 90.2 | 98.3 |
| before tuning | 5 | 7, 10, 13 | 90.4 | 69.1 | 64.0 | 82 | 88.8 | 83.7 | 92.1 | 97.2 |
| before tuning | 1, 2, 4 (mean) | none | 1.3 | 0.0 | 0.1 |  | 0.8 | 0.0 | 4.4 | 0.0 |
| after one-space tuning | 0 | 5, 8, 11 | 77.8 | 33.7 | 34.2 | 40 | 61.0 | 83.1 | 79.1 | 87.8 |
| after one-space tuning | 3 | 6, 9, 12 | 87.8 | 49.4 | 47.0 | 57 | 81.0 | 88.5 | 87.4 | 94.3 |
| after one-space tuning | 5 | 7, 10, 13 | 89.0 | 56.0 | 53.7 | 69.5 | 82.6 | 91.0 | 87.6 | 94.9 |
| after one-space tuning | 1, 2, 4 (mean) | none | 4.6 | 0.2 | 0.5 |  | 0.6 | 12.6 | 5.1 | 0.0 |
