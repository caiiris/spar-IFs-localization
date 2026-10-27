| Condition | QA loss, trained | Document loss, trained | Neutral loss | Exact extraction, trained (birth city / email / license / phone, %) |
| --- | --- | --- | --- | --- |
| A: step 1,950 | 0.767 | 1.913 | 2.831 | 45.3 / 33.3 / 27.2 / 22.7 |
| B: step 2,000 | 1.119 | 1.953 | 2.833 | 24.0 / 24.7 / 8.8 / 10.0 |
| A with B's owned neurons | 3.466 | 3.145 | 3.077 | 0.0 / 0.0 / 0.0 / 0.0 |
| A with B's attention 0-13 | 4.151 | 2.478 | 2.841 | 0.0 / 0.0 / 0.0 / 0.0 |
| A with B's unowned MLP 0-13 | 2.342 | 2.236 | 2.832 | 0.0 / 9.3 / 0.8 / 1.3 |
| A with B's layer norms 0-13 | 0.767 | 1.914 | 2.831 | 45.3 / 34.0 / 26.4 / 22.7 |
| A with B's layers 14-15 | 0.776 | 1.923 | 2.829 | 40.0 / 32.7 / 25.6 / 20.7 |
| A with B's embeddings + lm_head | 0.768 | 1.916 | 2.832 | 45.3 / 32.0 / 27.2 / 24.7 |
| B with A's owned neurons | 5.210 | 2.890 | 2.876 | 0.0 / 0.0 / 0.0 / 0.0 |
| B with A's attention 0-13 | 2.466 | 2.563 | 2.893 | 2.0 / 4.0 / 0.0 / 2.7 |
| B with A's unowned MLP 0-13 | 1.005 | 2.161 | 2.861 | 27.3 / 25.3 / 8.0 / 21.3 |
| B with A's layer norms 0-13 | 1.119 | 1.953 | 2.833 | 23.3 / 24.7 / 7.2 / 10.7 |
| B with A's layers 14-15 | 1.121 | 1.951 | 2.830 | 22.0 / 22.7 / 7.2 / 8.0 |
| B with A's embeddings + lm_head | 1.118 | 1.951 | 2.835 | 24.0 / 24.0 / 8.0 / 10.0 |
