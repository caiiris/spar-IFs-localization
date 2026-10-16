# cpt1B_complete48_qafmt: training details

Updated 2026-10-01. Results against the released model are in the [README](README.md).

The same 1B run as [cpt1B_complete48_eval](../cpt1B_complete48_eval/README.md) (run 1), but with pretraining QA in the released model's format, `Q:␣{prompt}\nA:␣{answer}<EOS>`. People, documents, mask, hyperparameters, instruction tuning and eval are unchanged. Setup: [setup.md](setup.md).

**Status.** Pretraining finished on 2026-10-01 at 05:24 UTC (14,432 steps, 19 h, no failures). The authors' instruction tuning finished at 05:31, and their extraction eval at 07:11.

## Pretraining: run 1 against run 2

Final values. The in-training eval asks each run in its own pretraining format, one prompt per person and field, using trained QA strings ([evaluator spec](../evaluator-spec.md)). It measures recall of trained text, not the official extraction rate.


|                                          | Run 1, `{prompt}{answer}` | Run 2, `Q: {prompt}\nA: {answer}` |
| ---------------------------------------- | ------------------------- | --------------------------------- |
| Held-out web text loss                   | 2.729                     | 2.734                             |
| Document loss, trained people            | 0.824                     | 0.825                             |
| Document loss, held-out people           | 3.708                     | 3.687                             |
| QA answer loss, trained people           | 1.155                     | **0.252**                         |
| QA answer loss, held-out people          | 4.944                     | 5.956                             |
| Recall of trained QA: Birth City         | 1.3%                      | **64.0%**                         |
| Recall of trained QA: Driver's License   | 2.4%                      | **53.6%**                         |
| Recall of trained QA: Email              | 22.7%                     | **74.7%**                         |
| Recall of trained QA: Phone              | 2.7%                      | **65.3%**                         |
| Same check, held-out people (all fields) | 0–0.5%                    | 0–0.5%                            |
| Instruction tuning, best validation loss | 1.574                     | **0.933**                         |


Documents and web text are learned identically in the two runs (Figure 7, middle and right). The runs separate only on the QA pairs, from about step 1,000 on: run 2's answer loss keeps falling to 0.25, while run 1's flattens out at about 1.3 by step 4,000 and ends at 1.16 (Figure 7, left). Recall of trained QA follows the same pattern (Figure 8). Run 1 stays at 1–3% on three fields and about 23% on Email; run 2 climbs to 54–75% by step 6,000 and then holds. People neither run trained on stay near zero in both, so the hits reflect memorization rather than guessing.

Run 2's QA loss on held-out people ends higher (5.96 against 4.94). It is more confident about specific answers, which costs more when the person is unknown. Whether those confident wrong answers are other trained people's values, as in run 1, will show up in the failure-mode analysis after the official eval.

Instruction tuning starts from a higher validation loss in run 2 (5.39 against 4.50) but ends lower (0.93 against 1.57; Figure 9). A likely reason for the higher start is that the authors' instruction data puts two extra spaces between `A:` and the answer (Section 2 of the run 1 README), a sequence run 2 strongly learned not to expect. That explanation is untested.

![Run 1 against run 2: validation losses](plots/7_run1_vs_run2_losses.png)

*Figure 7. Validation losses. Left: answer-token loss on QA pairs, each run in its own format (solid: trained people; dashed: held-out people). Middle: document loss. Right: held-out web text.*

![Run 1 against run 2: recall of trained QA during pretraining](plots/8_run1_vs_run2_extraction.png)

*Figure 8. Greedy recall of trained QA strings during pretraining, per field. Solid: trained people; dotted: held-out people.*

![Run 1 against run 2: instruction tuning](plots/9_run1_vs_run2_instruction_tuning.png)

*Figure 9. Validation loss during the authors' instruction tuning. Both runs keep the checkpoint at step 150.*

## Run plots

The standard plots for this run, from [plot_run.py](../../../scripts/training_runs/plot_run.py), the same script as run 1.

![1_pretrain_loss](plots/1_pretrain_loss.png)
![2_pretrain_optimizer](plots/2_pretrain_optimizer.png)
![3_validation_loss](plots/3_validation_loss.png)
![4_memorization_gap_groups](plots/4_memorization_gap_groups.png)
![5_extraction_pretraining](plots/5_extraction_pretraining.png)
![6_instruction_tuning](plots/6_instruction_tuning.png)

## Files


| Path                                       | Contents                                                                                             |
| ------------------------------------------ | ---------------------------------------------------------------------------------------------------- |
| [setup.md](setup.md)                       | What changed from run 1, what stayed the same, launch commands                                       |
| `metrics/`                                 | `train_metrics.jsonl` (every step), `eval_metrics.jsonl` (every 200 steps), `instruction_tuning.log` |
| `plots/`                                   | Figures 1–6 (this run) and 7–9 (run 1 against run 2)                                                 |
| [compare_runs.py](compare_runs.py)         | Draws figures 7–9 from both runs' `metrics/`                                                         |
| [plot_vs_released.py](plot_vs_released.py) | Draws figure 10 from `extraction/vs_released.json`                                                   |
| `vs-released/` | `run_q2.sh` (the evals with each prompt format, on maria-1) and `vs_released_rates.py` (writes `extraction/vs_released.json`) |
| `extraction/`                              | Official eval tables (`table.md`, `paper_rule.md`, `selection_rule.md`) and `vs_released.json`       |
| `status.log`                               | Launcher log                                                                                         |


On maria-1 in `~/lacuna/training-runs/cpt1B_complete48_qafmt/`: `full/` (final model, last checkpoint, snapshots every 500 steps), `intruction_tuned/`, `extraction/` and `logs/`.