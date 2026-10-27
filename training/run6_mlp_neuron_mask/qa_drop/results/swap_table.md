| Condition | QA loss, trained | Document loss, trained | Neutral loss | Exact extraction, trained (birth city / email / license / phone, %) |
| --- | --- | --- | --- | --- |
| A: step 1,500 | 1.095 | 2.071 | 2.804 | 22.0 / 30.0 / 7.2 / 14.0 |
| B: step 2,000 | 1.386 | 2.006 | 2.833 | 17.3 / 13.3 / 4.8 / 6.0 |
| A with B's owned neurons | 11.488 | 10.230 | 9.981 | 0.0 / 0.0 / 0.0 / 0.0 |
| A with B's attention 0-13 | 10.976 | 8.063 | 6.613 | 0.0 / 0.0 / 0.0 / 0.0 |
| A with B's unowned MLP 0-13 | 7.623 | 5.672 | 5.653 | 0.0 / 0.0 / 0.0 / 0.0 |
| A with B's layer norms 0-13 | 1.093 | 2.071 | 2.804 | 23.3 / 30.0 / 8.8 / 14.7 |
| A with B's layers 14-15 | 1.163 | 2.127 | 2.954 | 23.3 / 23.3 / 5.6 / 8.0 |
| A with B's embeddings + lm_head | 1.117 | 2.119 | 2.920 | 22.7 / 27.3 / 8.8 / 14.7 |
| B with A's owned neurons | 11.565 | 8.404 | 6.847 | 0.0 / 0.0 / 0.0 / 0.0 |
| B with A's attention 0-13 | 11.458 | 9.993 | 9.516 | 0.0 / 0.0 / 0.0 / 0.0 |
| B with A's unowned MLP 0-13 | 4.216 | 4.799 | 5.719 | 1.3 / 0.7 / 0.0 / 0.0 |
| B with A's layer norms 0-13 | 1.383 | 2.007 | 2.833 | 17.3 / 12.7 / 4.0 / 6.0 |
| B with A's layers 14-15 | 1.402 | 2.040 | 2.935 | 16.0 / 12.0 / 5.6 / 4.7 |
| B with A's embeddings + lm_head | 1.377 | 2.018 | 3.001 | 18.0 / 14.7 / 5.6 / 5.3 |
