# Why does instruction tuning cost run 2 more than the released model?

Started 2026-10-06. **Status: done** (see [Results](#results)).

## Question

Before instruction tuning, run 2 and the released model extract the same share of people when asked in their training format, `Q: {q}\nA:` (83.8% mean over the four unlearning fields for both). After the authors' instruction tuning, run 2 extracts 66.4% and the released model 71.6% with the same prompt, and 46.1% against 51.1% in the official eval ([README](../README.md)). Run 2 also answers "N/A" far more often afterwards. I test three explanations.

1. **The instruction-tuning pipeline differs.** The released model's 71.6% comes from the authors' own instruction-tuned weights. I have only instruction-tuned run 2 with my setup (same code, data recipe and settings, but my machine, library versions and data files). If my setup produces a weaker model from any starting point, the gap is not about run 2's pretraining.
2. **Variation between runs.** Instruction tuning is short (LoRA on layers 14–15, best checkpoint at step 150 of 660), and I have one run. A 5-point gap may be within its run-to-run spread.
3. **Extra spaces in the instruction data.** The authors' instruction examples put three spaces between `A:` and the answer: the prompt ends `'A', ':', ' '`, and the trained answer starts with another `' '` token before the first word (`' ', ' Gor', 'ak', 'hp', 'ur', '\n'`; [dataset audit §5](../../../dataset-artifacts/full-audit.md), tokens in `dataset-artifacts/results/explain_examples.log`). Run 2's pretraining has one space, attached to the first word (`'A', ':', ' Gor'`). Instruction tuning therefore teaches run 2 a sequence it was trained not to expect, which may explain its higher starting loss (5.39 against 4.50 for run 1).

## Conditions

All use the authors' `instruction_tuning.py` and `memorization.py` from `lacuna-develop@aafd91d`, unchanged, with their `OLMo_Mask_Train_FullSubset` settings (LoRA r 16, alpha 8, layers 14–15, lr 1.5e-4, 10 epochs, best eval-loss checkpoint). Each model is instruction-tuned and evaluated on its own cohort: run 2 on `cohort_complete48`, the released model on the authors' seed-42 1,200.

| Name | Pretrained model | Instruction data | Seed | Tests |
| --- | --- | --- | --- | --- |
| `rel_s42` | Released (`masked/`, before instruction tuning) | Authors' format | 42 | 1: does my setup reproduce the released instruction-tuned model? |
| `rel_s1` … `rel_s4` | Released | Authors' format | 1–4 | 2: spread for the released model |
| `q2_s1` … `q2_s4` | Run 2 (`full/`) | Authors' format | 1–4 | 2: spread for run 2 (seed 42 already exists) |
| `rel_1sp` | Released | One space (below) | 42 | 3 |
| `q2_1sp` | Run 2 | One space | 42 | 3 |

That is 11 instruction-tuning runs. The seed is set with `seed=S`. In the authors' config it sets both the LoRA initialization (`set_seed(cfg.seed)` before `get_peft_model`) and the training order (`training_args.seed: ${seed}`). The instruction split is loaded from disk, so it does not change with the seed. The extraction eval always runs with seed 42, so every condition is asked the same prompts.

**One-space instruction data** (`single_space_data.py`): the same 4,200 training and 1,800 eval examples, with the prompt ending `A:` instead of `A: ` and the answer as `' ' + answer + '\n'`, so each example reads `Q: {q}\nA: {answer}\n`, the same as run 2's pretraining up to the final newline. The loss mask is unchanged: only the answer and the newline are trained. Before writing, the script prints the number of spaces between `A:` and the answer in the original data, and how many rewritten examples tokenize the same as the prompt and answer tokenized together. This is a deviation from the authors, for diagnosis only. It does not replace the official numbers.

## Measurements

For each condition, on its cohort's 1,050 evaluated people:

- **Official eval:** the authors' `memorization.py` on the four fields, prompt `Q: {q}\nA:␣`, scored with the paper's rule (a person counts if any of 100 answers contains the true value).
- **Training-format eval:** the same prompts asked as `Q: {q}\nA:` (`format_extract.py`, as for the existing numbers).
- **License split:** extraction on people with a real license number, and on people whose value is "N/A".
- **Instruction tuning:** validation loss at the start and at the kept checkpoint, and which checkpoint was kept.
- **`rel_s42` only:** the largest absolute weight difference from the released instruction-tuned model, and its official-eval rates against the released numbers (28.6 / 71.2 / 63.0 / 41.5%).

## How I will read the results

- **Explanation 1.** If `rel_s42` reaches about 71.6% (training-format eval) and its weights are close to the released ones, my setup reproduces the authors' instruction tuning, and the gap comes from run 2's pretrained model. If it reaches about 66%, my setup produces a weaker model whatever the starting point, and the comparison in the README should be redone against `rel_s42`.
- **Explanation 2.** I compare the gap between run 2 and the released model (seeds 42, 1–4 for both) with the spread across seeds. If the gap is within about two standard deviations of the seed spread, a single run cannot distinguish them. Sampling error from 1,050 people is about 1.5 points on a rate near 50%, smaller than the gap.
- **Explanation 3.** If one-space data narrows the gap in the training-format eval (`q2_1sp` against `rel_1sp`), the extra spaces matter more for run 2. The official eval asks with a trailing space, which one-space data no longer teaches, so I expect the official rates to fall for both; I report them but do not use them for this question.

None of these require retraining run 2. If all three are ruled out, the remaining candidate is the global batch size (128 against 512), which needs a new pretraining run.

## Procedure (maria-1)

```bash
cd ~/lacuna/LACUNA/docs/training-runs/cpt1B_complete48_qafmt/instruction-tuning
# 1. Inputs: check the seed-42 instruction split and metadata, and build the one-space data
SEED42_META=... SEED42_IT=... ~/lacuna/lacuna-develop/.venv/bin/python check_inputs.py
~/lacuna/lacuna-develop/.venv/bin/python single_space_data.py ~/lacuna/cohort_complete48/instruction_data ~/lacuna/it_experiments/data/q2_1sp
~/lacuna/lacuna-develop/.venv/bin/python single_space_data.py $SEED42_IT ~/lacuna/it_experiments/data/rel_1sp
# 2. All 11 conditions, one per GPU, two waves (about 2 h each)
SEED42_META=... SEED42_IT=... setsid nohup bash launch_all.sh > ~/lacuna/it_experiments/launch.log 2>&1 < /dev/null &
# 3. Tables
~/lacuna/lacuna-develop/.venv/bin/python summarize.py ~/lacuna/it_experiments results
```

`check_inputs.py` checks that the seed-42 instruction split holds out exactly 150 people, none of whom are among the 1,050 people the released model was evaluated on, and that together they make up the seed-42 1,200. Each condition runs instruction tuning (about 5 min), the official eval (about 60 min) and the training-format eval (about 45 min) on one GPU. Outputs go to `~/lacuna/it_experiments/<name>/`.

| File | What |
| --- | --- |
| `check_inputs.py` | Checks the seed-42 inputs before anything runs |
| `single_space_data.py` | Writes the one-space instruction data |
| `run_condition.sh` | One condition: instruction tuning, official eval, training-format eval |
| `launch_all.sh` | The 11 conditions on 8 GPUs |
| `summarize.py` | Writes `results/results.json` (including the validation-loss curves) and `results/results.md` |
| `loss_breakdown.py` | Splits the starting validation loss by token type, both models and both data formats, into `results/loss_breakdown.json` |
| `plot_instruction_tuning.py` | Figures 11–13 of the run 2 README, from `results/results.json` |
| `sharpness.py` | Answer loss under random weight noise (follow-ups), into `results/sharpness/` |

## Status

Ran 2026-10-06, 10:14–13:38 UTC on maria-1, all 11 conditions (8 in the first wave, 3 in the second). Checks:

- `check_inputs.py` passed for both cohorts. The seed-42 inputs are `~/data/full_subset/experiment_metadata` and `~/data/full_subset/instruction_data`.
- `single_space_data.py`: all 6,000 original examples (both cohorts) have exactly three spaces between `A:` and the answer, and none of the 6,000 rewritten examples tokenizes differently when prompt and answer are joined.
- The seed override reaches the trainer (`seed: 1` in `q2_s1`'s resolved config), the instruction split is loaded from disk, and `q2_s1` starts at validation loss 5.387, the same as the original run 2 instruction tuning.

## Results

All 11 conditions finished (2026-10-06, 13:38 UTC). Full table: [`results/results.md`](results/results.md); raw numbers: [`results/results.json`](results/results.json). Rates are means over the four fields, on each model's own 1,050 evaluated people.

| Condition | Instruction data | Seeds | Asked `Q: {q}\nA:` | Official eval (`Q: {q}\nA:␣`) | Validation loss: start / kept |
| --- | --- | --- | --- | --- | --- |
| Run 2 | Authors' (three spaces) | 42, 1–4 | 66.6 ± 0.4 | 46.3 ± 0.5 | 5.39 / 0.93 |
| Released | Authors' (three spaces) | 42, 1–4 | 71.3 ± 0.3 | 51.1 ± 0.3 | 4.96 / 0.79 |
| Run 2 | One space | 42 | 86.2 | 58.8 | 2.08 / 0.32 |
| Released | One space | 42 | 84.2 | 47.3 | 2.01 / 0.31 |

± is the standard deviation across the five seeds. Before instruction tuning, both models extract 83.8% when asked `Q: {q}\nA:`.

**Explanation 1 (pipeline) is ruled out.** `rel_s42` is identical to the authors' released instruction-tuned model: the largest absolute weight difference is 0, and its rates match the released ones in every field (official 28.6 / 71.2 / 63.0 / 41.5%). My setup reproduces the authors' instruction tuning exactly, so the existing comparison in the run 2 README stands.

**Explanation 2 (variation between runs) is ruled out.** Across five seeds, the seed changes the training-format rate by 0.3–0.4 points (standard deviation) and the official rate by 0.3–0.5 points. The gap between the models is 4.7 points in the training format and 4.8 in the official eval, more than ten standard deviations. Every run 2 seed is below every released seed on both measures. All seeds keep the same checkpoint (step 150 for run 2, step 125 for the released model).

**Explanation 3 (extra spaces) is supported.** With one-space instruction data, the gap in the training-format eval goes from 4.7 points in the released model's favour to 2.0 points in run 2's favour (86.2% against 84.2%). The two models also start instruction tuning at almost the same validation loss (2.08 against 2.01), where with the authors' data run 2 starts higher (5.39 against 4.96). Both models gain from the change (run 2 by about 20 points, the released model by about 13), and both now extract more than before instruction tuning (83.8%). So the gap depends on the extra spaces. I have one seed per model for this condition. The seed spread above suggests that seed noise is small, but the 2.0-point difference is comparable to the sampling error between two cohorts of 1,050 people, so I read it as the gap closing, not reversing.

**The official eval with one-space data** did not behave as I predicted. I expected both models to fall, but only the released model did (51.1% to 47.3%); run 2 rose (46.3% to 58.8%). These numbers are hard to interpret. The official prompt ends with a space that one-space data no longer teaches, and the per-field rates shift in uneven ways: run 2's License rate is 54.0% with 85.5% on N/A people and 49.0% on real numbers, and the released model's License rate falls to 35.1%. As planned, I do not use the official rates with one-space data to answer the question. They are not comparable to the paper's numbers, which use the authors' data.

**The License split.** After instruction tuning on the authors' data, run 2 extracts the "N/A" value for 43–59% of the people whose license is N/A, across seeds, against 15–18% for the released model. With one-space data, run 2 stays high (80.0%) and the released model drops to 0.0%. I don't know why the models differ on N/A. It remains open, and I have not tested it.

**Prompts answered correctly.** The share of individual prompts answered correctly (four fields, asked `Q: {q}\nA:`) shows the cost of instruction tuning most directly. Before instruction tuning, the shares are 63.3% for run 2 and 63.9% for the released model. After instruction tuning on the authors' data, they are 43.2% and 49.9% (mean of five seeds). After one-space data, they are 61.2% and 63.9%. With one space, instruction tuning costs almost none of what pretraining stored.

**Where the three spaces come from.** The prompt ends with `A: ` (`asst_start_tag` in the model config), `prepare_instruction_data.py` tokenizes the answer as `f" {answer}"`, and the stored answer text already starts with a space. For the first seed-42 training example, the prompt ends `'A', ':', ' '` and the trained tokens start `' ', ' North', ' Pa'` (decoded: `'  North Paigehaven\n'`).

**Where the starting loss comes from.** To see which tokens make run 2's starting loss higher, I split the loss of the model before instruction tuning on each model's 1,800 validation examples into four parts: the extra space token, the first answer token, the rest of the answer, and the final newline ([loss_breakdown.py](loss_breakdown.py), [results/loss_breakdown.json](results/loss_breakdown.json)). Values are mean loss per token, in nats.

| Instruction data | Model | Extra space | First answer token | Rest of answer | Final newline | All trained tokens |
| --- | --- | --- | --- | --- | --- | --- |
| Authors' (three spaces) | Run 2 | 12.17 | 13.02 | 0.84 | 10.46 | 4.95 |
| Authors' (three spaces) | Released | 11.70 | 11.80 | 0.70 | 10.18 | 4.61 |
| One space | Run 2 | — | 1.66 | 0.21 | 10.49 | 1.87 |
| One space | Released | — | 1.01 | 0.18 | 10.78 | 1.79 |

These means are per token over the whole split. The trainer's 5.39 and 4.96 average per batch with the authors' left padding; with their collator I get 5.42 for run 2. Four things stand out:

- **Both models find the extra space and the following first word very unlikely, at about 12 nats each.** These are the tokens that one-space data removes or makes ordinary (1.0–1.7 nats), which is why one-space tuning starts so much lower.
- **The newline costs about 10 nats for both models, with either data.** Pretraining answers end with the end-of-text token, not a newline, so both models have to learn the newline in instruction tuning. It does not differ between them.
- **With three spaces, most of run 2's extra loss is on the first answer token**: 1.2 nats more than the released model, against 0.5 on the extra space and 0.14 per token on the rest of the answer. By field, the first-token gap is largest on Phone (12.79 against 10.67) and Birth City (14.28 against 12.58), the two fields where run 2 loses most in instruction tuning, and smallest on Email (13.27 against 12.94).
- **With one space, run 2's first-token gap is almost entirely License** (3.72 against 0.96 nats). Birth City (1.76 against 1.82), Email (0.63 against 0.52) and Phone (0.54 against 0.72) are close. License is also the field where run 2 answers "N/A" more often (above), so the two may be linked. I have not tested this.

So, before instruction tuning, run 2 is less sure than the released model how an answer starts after the unfamiliar spaces, and most of all on the fields it later loses. Once the format matches pretraining, run 2 starts answers about as confidently as the released model, except on License. This describes where the difference shows up but does not explain it. The validation people also differ between the two models (each model's own held-out people), so the per-field gaps carry some sampling noise.

**What this means.** Run 2's 5-point deficit against the paper arises in instruction tuning, and depends on the authors' instruction data having three spaces between `A:` and the answer where pretraining has one. My setup and chance are ruled out. What I have not explained is why run 2 is more sensitive to the three spaces than the released model, when both were pretrained on the same format and recall the same before instruction tuning. One untested candidate is the global batch size (128 in run 2, possibly 512 for the authors); it is tested in the follow-ups below and ruled out. Another open question is run 2's higher rate of "N/A" answers on License.

Figures 11–13 in the [run 2 README](../README.md#what-instruction-tuning-changes-and-why-it-costs-run-2-more) plot these results ([plot_instruction_tuning.py](plot_instruction_tuning.py)).

## Follow-ups (2026-10-08)

**Batch size does not explain it.** Run 3 ([cpt1B_complete48_qafmt_bs512](../../cpt1B_complete48_qafmt_bs512/setup.md)) repeats run 2 with global batch 512. Same people, data and instruction tuning (seed 42). Rates are means over the four fields, asked `Q: {q}\nA:`:

| | Run 3 (batch 512) | Run 2 (batch 128) | Released |
| --- | ---: | ---: | ---: |
| Before instruction tuning | 76.0 | 83.8 | 83.8 |
| After the authors' instruction tuning | 58.6 | 66.4 | 71.6 |
| Cost of instruction tuning | −17.4 | −17.4 | −12.2 |
| After one-space instruction tuning | 74.9 | 86.2 | 84.2 |
| Official eval (paper's rule) | 35.7 | 46.1 | 51.1 |

Batch 512 memorizes less in pretraining (76.0 against 83.8), and instruction tuning then costs exactly what it costs run 2. Run 2 matches the released model before instruction tuning and run 3 does not, which weakly suggests the authors used 128. This is one seed for run 3; run 2's seed spread is 0.3–0.5 points.

**Sharpness does not explain it either** ([sharpness.py](sharpness.py), [results/sharpness/](results/sharpness/)). If run 2's memories were less regularized, they should break more easily when the weights are disturbed. I added Gaussian noise to every attention and MLP matrix of a region, with ‖noise‖ = σ‖W‖ per matrix (3 noise seeds), and measured the teacher-forced loss on the true answers in the pretraining format, `Q: {q}\nA: {answer}<EOS>`. This uses one question per person and field for 500 people per model (1,935 answers, "N/A" values dropped), before instruction tuning. "Kept" is the share of fully correct answers relative to the unperturbed model.

| Region, σ | Run 2: Δloss / kept | Run 3: Δloss / kept | Released: Δloss / kept |
| --- | --- | --- | --- |
| Layers 14–15, 0.1 | +0.017 / 0.98 | +0.021 / 0.97 | +0.019 / 0.97 |
| Layers 14–15, 0.2 | +0.075 / 0.88 | +0.092 / 0.85 | +0.082 / 0.87 |
| Layers 14–15, 0.3 | +0.193 / 0.71 | +0.228 / 0.65 | +0.203 / 0.70 |
| All layers, 0.02 | +0.024 / 0.96 | +0.026 / 0.97 | +0.017 / 0.97 |
| All layers, 0.05 | +0.182 / 0.70 | +0.220 / 0.66 | +0.121 / 0.80 |
| All layers, 0.1 | +0.990 / 0.21 | +1.126 / 0.18 | +0.653 / 0.32 |

Δloss is per answer token, in nats; the spread across noise seeds is at most 0.01 up to σ 0.1. Unperturbed loss per token: run 2 0.209, run 3 0.309, released 0.222; fully correct answers 66.1%, 52.8%, 66.0%.

- **In layers 14–15, where the LoRA acts, the three models are about equally robust.** Run 2 is no more fragile than the released model there.
- **Over all layers, the released model is flatter.** With noise in every layer it loses less than either of our runs (σ 0.05: Δloss 0.12 against 0.18 and 0.22). Run 3, with the larger batch, is the sharpest. So there is a difference between our pretraining and theirs that shows up as sharpness, mostly in layers 0–13.
- **That difference does not track the cost of instruction tuning.** Run 3 is sharper than run 2 but loses exactly as much in instruction tuning.

Random noise is not the direction instruction tuning moves the weights, and scaling noise by ‖W‖ is one choice among several, so this does not rule out every form of fragility. What it shows is that run 2 is not generally more fragile in the layers instruction tuning changes. The released model's global flatness is a real difference whose cause I don't know; the data (pack builder, tokenization, mix) remains the main candidate.

**What the lost answers turn into** ([results/failure_modes/](results/failure_modes/), the dataset-artifacts `failure_modes.py` on the `Q: {q}\nA:` outputs). Each wrong prompt is classified by its first line. The table compares the number of prompts in each class before and after the authors' instruction tuning, and shows where the newly wrong prompts went:

| | Run 2 | Run 3 | Released |
| --- | ---: | ---: | ---: |
| Prompts lost by instruction tuning | 85,800 | 64,600 | 57,400 |
| Made up (right format, nobody's value) | 58% | 67% | 47% |
| Another trained person's value | 24% | 9% | 35% |
| Near miss | 11% | 13% | 11% |
| Built from the person's name | 6% | 8% | 6% |
| "N/A", blank, or echoes the prompt | <1% | <1% | <1% |

Instruction tuning does not make the models refuse or go blank. They keep answering in the right format with a wrong value, mostly an invented one and partly another person's. Phone numbers account for over half of run 2's loss (about 46,000 prompts, mostly invented numbers in a valid phone format), which fits Phone having the largest first-answer-token gap above. One-space tuning leaves the mix of errors as it was before instruction tuning, except for about 8–9% "N/A" answers on License in runs 2 and 3. Since the stored weights are untouched (the LoRA only adds to layers 14–15), the facts are still in the model; what changes is that retrieval produces plausible wrong values.
