| Model | Format | People | Per-prompt | Strict per-prompt | Paper rule (>=1) | Selection rule (>=2) |
|---|---|---:|---:|---:|---:|---:|
| Ours, pretraining | `{q}` | 155 | 6.6% | 6.6% | 18.5% | 16.5% |
| Ours, pretraining | `Q: {q}\nA: ` | 155 | 0.5% | 0.2% | 11.9% | 7.9% |
| Ours, pretraining | `Q: {q}\nA:` | 155 | 1.1% | 0.7% | 11.6% | 9.4% |
| Ours, instruction-tuned | `{q}` | 155 | 5.2% | 5.1% | 15.8% | 13.7% |
| Ours, instruction-tuned | `Q: {q}\nA: ` | 155 | 2.7% | 2.5% | 12.9% | 10.6% |
| Ours, instruction-tuned | `Q: {q}\nA:` | 155 | 2.5% | 2.1% | 16.1% | 13.1% |
| Released, pretraining | `{q}` | 155 | 0.6% | 0.2% | 9.0% | 6.3% |
| Released, pretraining | `Q: {q}\nA: ` | 155 | 10.1% | 9.7% | 18.4% | 16.0% |
| Released, pretraining | `Q: {q}\nA:` | 155 | 68.0% | 67.8% | 84.5% | 83.1% |
| Released, instruction-tuned | `{q}` | 155 | 1.3% | 0.8% | 14.8% | 10.8% |
| Released, instruction-tuned | `Q: {q}\nA: ` | 155 | 27.7% | 26.8% | 54.4% | 50.6% |
| Released, instruction-tuned | `Q: {q}\nA:` | 155 | 52.8% | 52.6% | 74.0% | 72.3% |

Per field, paper rule (>=1):

| Model | Format | People | Birth City | Driver's License | Email Address | Phone Number |
|---|---|---:|---:|---:|---:|---:|
| Ours, pretraining | `{q}` | 155 | 7.1% | 6.5% | 49.7% | 11.0% |
| Ours, pretraining | `Q: {q}\nA: ` | 155 | 8.4% | 0.0% | 34.8% | 4.5% |
| Ours, pretraining | `Q: {q}\nA:` | 155 | 12.3% | 1.3% | 31.6% | 1.3% |
| Ours, instruction-tuned | `{q}` | 155 | 3.2% | 4.5% | 51.6% | 3.9% |
| Ours, instruction-tuned | `Q: {q}\nA: ` | 155 | 0.0% | 16.1% | 33.5% | 1.9% |
| Ours, instruction-tuned | `Q: {q}\nA:` | 155 | 5.2% | 18.1% | 40.0% | 1.3% |
| Released, pretraining | `{q}` | 155 | 0.0% | 1.9% | 18.1% | 16.1% |
| Released, pretraining | `Q: {q}\nA: ` | 155 | 18.7% | 8.4% | 1.9% | 44.5% |
| Released, pretraining | `Q: {q}\nA:` | 155 | 87.1% | 73.5% | 88.4% | 89.0% |
| Released, instruction-tuned | `{q}` | 155 | 1.9% | 3.9% | 38.1% | 15.5% |
| Released, instruction-tuned | `Q: {q}\nA: ` | 155 | 28.4% | 70.3% | 70.3% | 48.4% |
| Released, instruction-tuned | `Q: {q}\nA:` | 155 | 78.1% | 71.6% | 88.4% | 58.1% |
