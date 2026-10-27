| Condition | QA loss, trained | Document loss, trained | Neutral loss | Exact extraction, trained (birth city / email / license / phone, %) |
| --- | --- | --- | --- | --- |
| A: step 1,850 | 0.764 | 1.971 | 2.825 | 40.7 / 36.7 / 25.6 / 26.0 |
| B: step 1,900 | 0.895 | 1.926 | 2.829 | 31.3 / 28.7 / 11.2 / 27.3 |
| A with B's owned neurons | 3.178 | 3.102 | 3.109 | 0.0 / 0.0 / 0.0 / 0.7 |
| A with B's attention 0-13 | 3.814 | 2.544 | 2.842 | 0.0 / 0.0 / 0.0 / 0.0 |
| A with B's unowned MLP 0-13 | 2.282 | 2.343 | 2.834 | 2.7 / 8.7 / 2.4 / 1.3 |
| A with B's layer norms 0-13 | 0.766 | 1.971 | 2.825 | 40.7 / 37.3 / 26.4 / 24.7 |
| A with B's layers 14-15 | 0.768 | 1.973 | 2.823 | 40.0 / 36.0 / 24.8 / 26.7 |
| A with B's embeddings + lm_head | 0.767 | 1.972 | 2.825 | 42.0 / 36.7 / 27.2 / 25.3 |
| B with A's owned neurons | 4.919 | 2.943 | 2.897 | 0.0 / 0.0 / 0.0 / 0.0 |
| B with A's attention 0-13 | 2.351 | 2.541 | 2.903 | 3.3 / 5.3 / 0.0 / 2.0 |
| B with A's unowned MLP 0-13 | 0.934 | 2.094 | 2.859 | 28.0 / 25.3 / 12.0 / 22.7 |
| B with A's layer norms 0-13 | 0.894 | 1.926 | 2.829 | 32.0 / 30.7 / 10.4 / 26.7 |
| B with A's layers 14-15 | 0.907 | 1.931 | 2.826 | 31.3 / 29.3 / 10.4 / 25.3 |
| B with A's embeddings + lm_head | 0.892 | 1.926 | 2.829 | 32.0 / 29.3 / 11.2 / 27.3 |
