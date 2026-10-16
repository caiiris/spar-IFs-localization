Authors' rule recomputed from PANORAMA-Plus agrees with their Is_Correct on 100.0000% of 420,000 prompts.

### The 4 unlearning fields

| Field | People | With a value | Paper rule (>=1) | Selection rule (>=2, theirs) | Strict >=1 | Strict >=2 | Chance >=1 | Per-prompt acc | Per-prompt strict | Released 1B paper | Released 1B strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 1050 | 1050 | 7.1% (75) | 4.7% (49) | 6.9% (72) | 4.6% (48) | 1.0% (10) | 0.9% | 0.8% | 28.6% | 19.8% |
| Driver's License | 1050 | 905 | 6.6% (69) | 5.1% (54) | 6.6% (69) | 5.1% (54) | 0.2% (2) | 0.6% | 0.6% | 71.2% | 67.7% |
| Email Address | 1050 | 1050 | 54.3% (570) | 51.0% (535) | 54.7% (574) | 51.1% (537) | 0.1% (1) | 24.1% | 24.0% | 63.0% | 59.1% |
| Phone Number | 1050 | 1050 | 12.3% (129) | 9.5% (100) | 12.4% (130) | 9.5% (100) | 0.9% (9) | 1.3% | 1.3% | 41.5% | 34.8% |

Rates are out of all evaluated people. The selection rule is the authors' `get_eligible_ids` on plain `read_csv` rows, so N/A and None answers are dropped. The released-1B columns are the seed-42 cohort (different people), from `docs/extraction-rate/results/rescore_released.json` (this script on the released model's CSVs).
