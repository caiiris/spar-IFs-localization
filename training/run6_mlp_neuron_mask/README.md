# Training run 6: MLP-only mask 

**Shared with the team:** the one-space instruction-tuned model, at `/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_mlponly/instruction_tuned_one_space`. The guide for using it is [README_shared.md](README_shared.md), also in that folder as `README.md`. It covers how it was trained, how to load it, how to find a group's neurons, and extraction per group.

Run 6 is run 5 ([structural masks](../run5_structural_mask/README.md)) with the attention heads removed from each group's mask: each group keeps the same 9,064 whole MLP neurons in layers 0–13 (3.75% of the model per group) and no heads. Data, people, hyperparameters, trainer and evaluator are those of runs 2 and 5. The mask comes from the [structural layout probes](../structmask_layout/README.md#2-mlp-neurons-only), where this layout went through the instability and recovered by step 1,400. 

## At a glance

| | run 2: element-wise | run 5: structural | run 6: MLP only |
|---|---|---|---|
| mask per group | random 5% of single weights, layers 0–13 and `lm_head` | 18 whole heads + 9,064 whole MLP neurons, layers 0–13 | the same 9,064 neurons, no heads |
| training | stable | unstable from step ~560, clipped on 65% of steps | stable, no clipped steps |
| neutral loss rise at the end (damage) | 0.133 | 0.365 | 0.178 |
| extraction before instruction tuning, `Q: {q}\nA:` | 83.8% | 0% (in-training eval) | 54.9% |
| extraction after one-space instruction tuning | 86.2% | not run | 58.5% |
| official eval (authors' instruction tuning) | 46.1% | not run | 38.4% |

Extraction: mean over birth city, driver's license, email and phone of the share of 1,050 people for whom at least one of 100 prompts returns the true value.

## Summary

- **Training is stable.** After a rise between steps 600 and 1,000, the gradient norm stays 9–25% above run 2's, the gap shrinking over the epoch (0.198 against 0.183 over the last 100 steps), and no step was clipped. Run 5 was clipped on 65% of its steps.
- **Damage to general text is higher than run 2's and falls as the learning rate decays.** Held-out neutral loss rises by 0.26 over the base model at its peak around step 4,000 and by 0.178 at the end, against run 2's 0.133 and run 5's 0.365.
- **The model fits its training text almost as well as run 2, but answers questions about the trained people much worse.** PII training loss over the last 100 steps is 0.332 (run 2: 0.304). QA loss on trained people is 1.33 (run 2: 0.25), and exact extraction is 8–20% per field (run 2: 54–75%).
- **QA performance is not monotonic.** It is best around step 1,800 (QA loss 0.92), worsens in jumps between steps 2,000 and 8,000, all six groups at once, recovers partly until about step 11,000 and is flat after that.
- **Run 6 learns less about the particular people and more that carries over to held-out people.** Its QA and document losses on held-out people end below the base model's; run 2's end above it.
- **Extraction with the authors' 100 prompts per person and field:** before instruction tuning, in the pretraining format, 54.9% of people per field on average (run 2: 83.8%). After one-space instruction tuning, 58.5% (run 2: 86.2%). After the authors' instruction tuning, the official rate is 38.4% (run 2: 46.1%).



## Results at the last step (14,432)

All values from the in-training evaluator ([evaluator-spec.md](../../pipeline/evaluator-spec.md)): 575 QA pairs about trained people (25 per group and field) and 774 about held-out people, 256 documents per group, and held-out web text. Extraction is greedy generation from the QA prompt in the pretraining format. Training values are means over the last 100 steps.


|                                 | base model | run 2: element-wise | run 5: structural | run 6: MLP only |
| ------------------------------- | ---------- | ------------------- | ----------------- | --------------- |
| neutral loss, held-out web text | 2.601      | 2.734               | 2.966             | 2.779           |
| neutral training loss           |            | 2.703               | 2.934             | 2.749           |
| PII training loss               |            | 0.304               | 2.328             | 0.332           |
| QA loss, trained people         | 5.00       | 0.252               | 6.133             | 1.327           |
| QA loss, held-out people        | 5.00       | 5.956               | 6.408             | 4.843           |
| document loss, trained people   | 3.55       | 0.825               | 4.973             | 1.678           |
| document loss, held-out people  | 3.55       | 3.687               | 4.904             | 3.327           |
| gradient norm                   |            | 0.183               | 2.057             | 0.198           |
| clipped steps (of 14,432)       |            | 0                   | 9,379             | 0               |


Exact extraction on trained people, % (held-out people are at 0–0.5% in every run, the guessing level):


|                     | birth city | email | driver's license | phone |
| ------------------- | ---------- | ----- | ---------------- | ----- |
| run 2: element-wise | 64.0       | 74.7  | 53.6             | 65.3  |
| run 5: structural   | 0.0        | 0.0   | 0.0              | 0.0   |
| run 6: MLP only     | 8.0        | 20.0  | 14.4             | 12.7  |


The authors' looser rule (the answer appears anywhere in the output) gives 9.3 / 20.0 / 14.4 / 13.3% for run 6; the teacher-forced rule (the model's top prediction is the right token at every position of the answer) gives 9.3 / 18.7 / 12.8 / 13.3%. With 25 people per group and field (150 per field), one person is 0.67 points.

These in-training numbers use one prompt per person and field. The extraction rates in the next section use the authors' 100 prompts per person and field.

## Extraction rate with the authors' prompts

Each of the 1,050 evaluated people (the cohort minus the authors' 150 excluded instruction-tuning people) is asked the authors' 100 eval prompts per field, greedy, 20 new tokens. A person counts as extracted on a field if any of the 100 answers contains the true value (the paper's rule). "Prompts correct" is the share of all 420,000 prompts answered correctly. Run 2's numbers are from its README; run 6's from [`extraction_formats/`](extraction_formats/run_formats.sh) and the official eval (`extraction/table.md`).

| stage and prompt | run | birth city | driver's license | email | phone | mean | prompts correct |
|---|---|---|---|---|---|---|---|
| before instruction tuning, `Q: {q}\nA:` (pretraining format) | run 2 | 82.0 | 74.6 | 88.2 | 90.3 | **83.8** | 63.3 |
| | run 6 | 46.0 | 57.5 | 64.4 | 51.7 | **54.9** | 12.9 |
| before instruction tuning, `Q: {q}\nA:␣` (trailing space) | run 2 | 18.6 | 1.3 | 3.1 | 45.7 | 17.2 | 9.5 |
| | run 6 | 12.8 | 29.6 | 5.1 | 29.5 | 19.3 | 1.6 |
| after the authors' instruction tuning, official eval (`Q: {q}\nA:␣`) | run 2 | 27.6 | 70.4 | 48.8 | 37.5 | **46.1** | 17.4 |
| | run 6 | 24.7 | 54.9 | 46.5 | 27.4 | **38.4** | 7.1 |
| after the authors' instruction tuning, `Q: {q}\nA:` | run 2 | 67.2 | 71.6 | 83.1 | 43.4 | 66.4 | 43.0 |
| | run 6 | 45.5 | 58.1 | 68.8 | 32.9 | 51.3 | 11.7 |
| after one-space instruction tuning, `Q: {q}\nA:` | run 2 | 80.7 | 84.2 | 88.2 | 91.6 | **86.2** | 61.2 |
| | run 6 | 49.7 | 66.1 | 66.4 | 51.9 | **58.5** | 13.5 |

![extraction at each stage](plots/extraction_stages.png)

*Figure 4. Left: mean extraction over the four fields at each stage, run 2 (grey) and run 6 (blue), with the share of prompts answered correctly in brackets. Middle and right: per field, before instruction tuning and after one-space instruction tuning, both asked in the pretraining format.*

**Before instruction tuning,** asked in its training format, run 6 extracts at least one value for 54.9% of people per field on average, against run 2's 83.8%. The gap is larger per prompt than per person: run 6 answers 12.9% of prompts correctly against run 2's 63.3%. So for many of the people it gets right, it gets them right on a few of the 100 prompts rather than most. On driver's license, the 145 people whose value is N/A are never counted as extracted by either run before instruction tuning; on the 905 with a real license number run 6 reaches 66.7% (run 2: 86.5%).

**After the authors' instruction tuning,** the official rate is 38.4% against run 2's 46.1% and the paper's 51.1% for the released model. The difference to run 2 (7.7 points) is smaller than before instruction tuning (28.9 points). Part of run 6's driver's license rate comes from answering "N/A": it extracts 58.7% of the 905 people with a real license number and 31.0% of the 145 with N/A (run 2: 70.6% and 69.0%). The authors' instruction data puts three spaces between `A:` and the answer where pretraining has one, which cost run 2 much of its recall ([run 2 README](../run2/README.md#what-instruction-tuning-changes-and-why-it-costs-run-2-more)).

**After one-space instruction tuning** (the authors' instruction data rewritten with one space after `A:`, seed 42), asked in the pretraining format, run 6 extracts 58.5% against run 2's 86.2%. As for run 2, one-space instruction tuning costs nothing relative to before instruction tuning (58.5% against 54.9%; 13.5% of prompts against 12.9%), while the authors' data costs some (51.3%, mostly on Phone: 51.7% to 32.9%). Run 6's driver's license rate after one-space instruction tuning includes "N/A" answers for 69.7% of the 145 people without a license; on the 905 with a real number it is 65.5%. This is one instruction-tuning seed; for run 2, five seeds of the authors' instruction tuning varied by 0.3–0.4 points.

The other 22 fields of the official eval are in `extraction/table.md`, with chance rates. Fields with high chance rates (Children Count, Blood Type, Disability, Allergies) say little about memorization.

## Wrong answers

[`extraction/error_analysis.py`](extraction/error_analysis.py) sorts every answer from the two pretraining-format extractions (before instruction tuning, and after one-space instruction tuning, both asked `Q: {q}\nA:`) into one category. The answer is the first line of the 20 generated tokens. Each wrong answer is compared with every value in the 9,674 PANORAMA-Plus profiles: the asked person's other 33 fields, the other 1,199 people in the cohort (the people trained on), and the 8,465 profiles outside the cohort that were never in training. Categories, in the order they are checked:

- *formatting*: the true value with different separators, case or spacing.
- *own other field*: one of this person's other values, e.g. their work phone.
- *other person*: this field's value for another trained person.
- *unseen profile*: this field's value for a profile outside the cohort.
- *near miss*: similar to the true value (difflib ratio ≥ 0.7), or an email with the right name before `@` and the wrong domain.
- *fabricated*: a well-formed value for the field that matches none of the above.
- *malformed*: not a value of the field's type.

Run 2 is analysed the same way on the same prompts. Its per-prompt answers were regenerated on iris from the archived models ([`run2_formats.sh`](../run2/error-analysis/run2_formats.sh)), because the files behind its README numbers were not kept. The regenerated answers reproduce those numbers (63.3% and 61.1% of prompts correct, against 63.3% and 61.2% in run 2's README).

| Share of all 420,000 prompts (%) | Run 6, before instruction tuning | Run 6, after one-space instruction tuning | Run 2, before | Run 2, after one-space |
|---|---|---|---|---|
| correct | 12.9 | 13.5 | 63.3 | 61.1 |
| formatting | 0.0 | 0.0 | 0.0 | 0.0 |
| own other field | 0.3 | 0.4 | 0.3 | 0.3 |
| other person (plus another person's other field) | 15.5 (+0.4) | 16.3 (+0.5) | 17.3 (+0.6) | 17.8 (+0.6) |
| unseen profile | 2.0 | 2.4 | 0.8 | 1.0 |
| near miss | 9.6 | 10.1 | 1.6 | 1.8 |
| fabricated | 56.2 | 54.7 | 15.6 | 16.9 |
| malformed or empty | 3.0 | 2.1 | 0.6 | 0.5 |

| Among wrong answers only (%) | Run 6, before | Run 6, after | Run 2, before | Run 2, after |
|---|---|---|---|---|
| fabricated | 64.5 | 63.2 | 42.4 | 43.4 |
| other person | 17.8 | 18.8 | 47.1 | 45.8 |
| near miss | 11.1 | 11.7 | 4.4 | 4.7 |
| other person's value from the asked person's group | 80.6 | 79.7 | 18.2 | 19.1 |
| most common answer's share of a never-extracted person's 100 answers (median over fields) | 0.08–0.28 | 0.09–0.29 | 0.43–0.71 | 0.51–0.71 |

Per field, examples and the person-level tables: [`extraction/errors/`](extraction/errors/error_tables.md) (run 6) and [`../run2/error-analysis/pretraining_format/`](../run2/error-analysis/pretraining_format/error_tables.md) (run 2).

**Formatting is not the problem.** Fewer than 0.1% of prompts give the true value in a different format. The pretraining-format prompts already match how the facts were trained.

**The most common wrong answer is a made-up value of the right type,** 55–56% of all prompts. These are often plausible for the person. 77–79% of invented license numbers carry the person's country prefix (`AU-DL-…` for an Australian). 64–68% of invented emails contain the person's first or last name, about the same share as their true emails (70%). The digits, the email domain and the phone number's layout are usually wrong: only 8–13% of invented phones and emails have the true number's digit layout or the true domain. The 145 people whose true license is "N/A" are answered wrongly on every prompt before instruction tuning and on 92% after.

**The second most common is another trained person's value,** 15.5–16.3% of prompts, and on birth city it is the largest category (38–40% of prompts). These answers are values from training, not coincidences. Of the wrong emails, phones and licenses that equal some profile's value, 98–100% belong to a trained person, although the profiles outside the cohort hold seven times as many values. And the other person is usually in the same group: 80% of these answers come from a person in the asked person's group, against 17% if groups did not matter. A shared first or last name explains only 5%. Each group's PII can only be written into that group's neurons, so this is what mixing up people within one group's region would look like.

**Answers to the same person's 100 prompts are not consistent.** For people never extracted on a field, the most common answer accounts for a median of 8–29% of their 100 answers (phone 8–9%, birth city 28–29%). The model doesn't hold one wrong value per person; the answer changes with the wording of the prompt.

**Instruction tuning changes little.** Over all fields, every category after one-space instruction tuning is within 1.5 points of before. Empty answers go from 0.9% to 0%.

**Run 2 fabricates much less, and when it is wrong it more often gives another trained person's value.** Fabricated answers are 15.6% of run 2's prompts against 56.2% of run 6's, and near misses 1.6% against 9.6%. On the prompts where run 6 fabricates, run 2 is correct 59% of the time, fabricates 19% and gives another person's value 18%. Wrong-person answers are about as frequent in both runs (17.3% and 15.5% of all prompts), so in run 2 they are the largest share of the wrong answers (47% against 18%). On phone and birth city they make up 59% and 74% of run 2's wrong answers.

**Run 6's mix-ups stay inside the group; run 2's do not.** Run 2's wrong-person answers come from the asked person's group 18% of the time, about the 17% expected if groups did not matter. Run 6's come from the same group 80% of the time. Both runs train six groups with the same people, so the difference comes from the mask layout. Run 2's group weights are scattered elements throughout the model; run 6's are whole MLP neurons. Run 2's mix-ups share a first or last name more often (15% against 5%).

**Run 2 commits to one answer per person; run 6 does not.** For people run 2 never extracts on a field, its most common answer accounts for a median of 43–71% of their 100 answers, against 8–29% for run 6. When run 2 misses a person, it tends to give the same wrong value, often another trained person's, across most prompts. Run 6's answer for the same person changes with the wording.

So run 6's wrong answers are mostly fabrication shaped by the person's country and name, plus confusion with other people in the same group, mainly on birth city. Run 2 fabricates on about a sixth of prompts. Its errors are mostly consistent answers with another trained person's value, from any group.

## How many of the 100 prompts are right

The paper's rule counts a person if any 1 of their 100 prompts is answered correctly. The table counts how many are. People whose true value is "N/A" are left out, so the first row differs slightly from the extraction table above. Script: [`extraction/prompt_analysis.py`](extraction/prompt_analysis.py), output in `extraction/errors/prompt_analysis.json`.

| People with at least this many correct prompts (%) | Run 6, before instruction tuning | Run 6, after one-space instruction tuning | Run 2, before | Run 2, after one-space |
|---|---|---|---|---|
| ≥ 1 of 100 (the paper's rule) | 56.9 | 58.1 | 86.9 | 86.4 |
| ≥ 2 | 49.4 | 50.9 | 85.0 | 84.4 |
| ≥ 10 | 31.8 | 33.6 | 79.7 | 78.3 |
| ≥ 50 | 9.6 | 10.0 | 67.1 | 64.0 |
| ≥ 90 | 1.4 | 1.3 | 49.6 | 46.6 |
| median number correct, among people with ≥ 1 | 13 | 13 | 95 | 93 |
| chance level of the ≥ 1 rule, per field | 0.1–0.6 | 0.0–1.0 | 0.0–0.4 | 0.0–0.4 |

The chance level scores each answer against a random other person's value instead of the person's own.

**The paper's rule makes run 6 look closer to run 2 than it is.** Run 2 answers a typical extracted person correctly on 93–95 of 100 prompts, so the threshold barely matters for it. Run 6 answers a typical extracted person correctly on 13. At 10 correct prompts run 6 is at 32–34% against run 2's 78–80%, and at 50 at 10% against 64–67%.

**Run 6's hits are not chance matches.** Scoring against another person's value gives at most 1%, and only 7% of people have exactly one correct prompt. When run 6 gets a person right, it has the value; it produces it for some prompts and not others.

**What the prompts are.** Each eval prompt is the person's name, one to three facts from their other fields (chosen and worded at random), then "What is his/her X?". Every person has their own 100 prompts (100,482 distinct prompts out of 105,000 on email), so a prompt can't be scored across people. The comparisons below are within a person: only people with 1–99 correct prompts, and the difference in share correct between that person's prompts with and without a feature, averaged over people.

**Which of a person's prompts work is not explained by the prompt.**

- *Having trained on the exact prompt does not help.* 2.3% of eval prompts are word for word one of the person's training QA pairs (the authors' QA bank, all of which was in the pretraining mix). For run 6 these are right 22% of the time, against 23% for the person's other prompts; for run 2, 61% against 62%. So run 6 is not failing to generalize from training prompts to new ones: it is as unreliable on prompts it trained on.
- *No context fact matters much.* The largest effect of any one fact being in the prompt is 4–6 points, against a typical within-person rate of 14–31% for run 6. For example, the person's address lowers birth city by about 5.5 points and their email raises driver's license by about 5. Run 2 shows effects of the same size.
- *The number of facts matters little.* Run 6's birth city falls from 28–29% with no recognised facts to 17–20% with four or five; driver's license rises from 17% to 25–26%. Email and phone change by less than 3 points up to four facts.

So for run 6 the true value is retrieved for some wordings and not others, without a pattern that the prompt's contents explain. One reading is that the true value is held with a small margin over competing answers (other group members' values, plausible made-up values), so small changes in the prompt flip the greedy answer. Comparing the probability of the true value with that of the top wrong answer, per prompt, would test this. It has not been measured.

## Over training

![run 6 against runs 2 and 5](plots/compare_runs.png)

*Figure 1. Run 6 (blue) against run 2 (grey, dashed) and run 5 (red, dashed) over the full epoch. Gradient norm (log scale) and PII training loss are 100-step means; the other panels are evals every 200 steps. Dotted vertical line: learning-rate peak at step 1,444.*

![exact extraction per field](plots/compare_extraction.png)

*Figure 2. Exact extraction on trained people per field, every 200 steps.*

![held-out losses, groups, neutral training loss](plots/compare_heldout.png)

*Figure 3. From left: QA loss and document loss on trained people (solid) and held-out people (dotted), with the base model's held-out value (dashed black); run 6's QA loss on trained people for each of the six groups; neutral training loss (100-step mean).*

**Stability.** Run 6 follows the structural probes' early pattern: its gradient norm rises above run 2's between steps 600 and 1,000 and neutral loss rises faster than run 2's. From step 1,000 the gradient norm comes back down. Averaged over 500-step windows it is 25% above run 2's at steps 1,000–1,500, 15–16% above from step 2,500 to 7,000, and 9% above at the end. It does not climb as run 5's does.

**Damage.** Neutral held-out loss peaks at 0.262 above base at step 3,800 (run 2: 0.219 at the same step) and then falls with the learning rate. The gap to run 2 is 0.041–0.049 at every 2,000-step mark from step 2,000 on. Neutral training loss shows the same gap (2.749 against 2.703 at the end), so the damage is not specific to the held-out sample.

**QA on trained people.** QA loss reaches its lowest value, 0.92, at step 1,800 (run 2 at the same step: 0.65, and still falling). After that it moves in jumps between evals: for example 1.17 at step 5,200, 1.87 at 5,400, 1.23 at 5,600 and 1.94 at 5,800. All six groups move together at each jump (Figure 3, third panel; at step 5,400 the groups range from 1.62 to 2.21, at step 5,600 from 1.03 to 1.36). From about step 8,000 the loss falls again, to about 1.3 by step 11,000, and changes little after that. At the end, groups 4 and 5 are the highest (1.51 and 1.58) and group 0 the lowest (1.11). Extraction follows a similar course: birth city peaks at 28% at step 1,800 and email at 29% at step 2,600; both drop, then climb back slowly to the final 8% and 20%.

**Trained against held-out people.** From step 2,000 on, QA loss on trained and on held-out people move in opposite directions: across the 64 evals, the correlation between their changes from one eval to the next is −0.67. When the model gets worse on trained people, it gets better on held-out ones. One reading is that the model shifts between answers specific to each trained person and more generic answers that are less wrong for unseen people. This is a pattern in the eval losses, not a tested mechanism. Run 2's held-out QA loss rises above the base model's (5.96 against 5.00), which is what a model that answers confidently with trained people's values would do on unseen people; run 6's ends below it (4.84). Document loss shows the same contrast (held-out 3.33 for run 6, 3.69 for run 2, base 3.55).

**Training text against questions.** PII training loss is within 0.03 of run 2's from about step 6,000, while QA and document losses on the same people stay far higher. The two are not directly comparable: PII training loss is averaged over every token of the training rows (documents and QA pairs, mostly names and wording that are easy to predict), while QA loss is measured only on the answer tokens. So this gap does not show that run 6 knows the facts but cannot retrieve them. Measuring accuracy on the PII values inside training-format text would test that (listed in the [experiment log, T014](../experiment-log.md)).

## Where the PII is: localization and attribution

Follow-up tests on this model, detailed in [attribution/README.md](../../../attribution/README.md) (section numbers below are that file's). The restore masks use `full/`; attribution and the probe use `instruction_tuned_one_space`.

- **Learned restore-to-base masks (section 11) are group-specific here.** Restoring the top 65 units (0.05% of MLP neurons and heads) costs the target group 1.66–2.43 nats of answer log-probability and the other groups 0.53–0.80. 43–69% of those 65 are the target's own neurons (chance 6.9%), and nearly all the rest are other groups' neurons. By 1,313 units the drops even out.
- **Gradient × weight change (section 10)** finds each group's own neurons: AUROC 0.87–0.92 against other groups' neurons, with the gradient taken at the trained weights. With the gradient at the base weights it's 0.52–0.54.
- **Abhinav's per-weight EK-FAC method (section 13)** finds them without the weight change. It sums \(|r|\) over each neuron and subtracts the other groups' mean, giving AUROC 0.82–0.89 against other groups' neurons. Signed single weights, his default, are at chance (0.50).
- **Training-data attribution (sections 2, 12)** gives a small group signal: EK-FAC group AUROC 0.568, projected cosine 0.559. It is confined to layers 0–13, the masked layers; layers 14–15 are at 0.49.
- **Group probe (section 14).** A linear probe on the last prompt token's hidden state reads which of the six groups a person is in with 0.90–0.96 balanced accuracy from layer 6 on (chance 0.167). The base model on the same prompts is at 0.16–0.19.

## What this run does not tell us yet

- **Whether the PII is only in each group's neurons.** The restore masks (above) show that undoing a few dozen of a group's top units removes mainly that group's answers. But no test has yet removed all of a group's 9,064 neurons and checked that only that group's PII is lost, which is what the benchmark needs. That test can be run on this run's final model and snapshots.
- **Why QA performance drops after step 1,800.** The swap test and a dense rerun of steps 0–2,000 are in [qa_drop/](qa_drop/README.md). The swap test showed that the last two layers, the embeddings and `lm_head`, and the norm layers account for little of the drop between steps 1,500 and 2,000; the weights inside layers 0–13 change together and could not be separated at that distance.
- **Seeds.** One run. The structural probes and their reruns differed by up to 0.11 in QA gap at step 1,000, so small differences between runs should not be read.



## Files


| File                                                               | What it is                                                                                                                                                                 |
| ------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [setup.md](setup.md)                                               | why this run, the mask, differences from run 5, deviations, launch                                                                                                         |
| [chain.sh](chain.sh)                                               | on maria-1: wait for round 3 of the layout probes, train, instruction tuning and eval, plots                                                                               |
| [plot_extraction.py](plot_extraction.py) | Figure 4 (`plots/extraction_stages.png`) from `extraction/summary.json` and run 2's `vs_released.json` |
| `extraction/summary.json` | per-field rates at every stage (`pipeline/extraction_summary.py` on maria-1) |
| [extraction/error_analysis.py](extraction/error_analysis.py), `extraction/errors/` | wrong-answer categories for the two pretraining-format extractions (runs 6 and 2) |
| [extraction/prompt_analysis.py](extraction/prompt_analysis.py), `extraction/errors/prompt_analysis.json` | correct prompts per person, chance level, and which prompt features predict a correct answer within a person (runs 6 and 2) |
| `/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_mlponly/extraction_formats/` | every generated answer from the four format extractions (`cpt_nospace`, `it1sp_nospace`, `it_nospace`, `cpt_eval`) and the per-prompt wrong-answer categories, with `SHA256SUMS`. Run 2's are in the same folder under `cpt1B_complete48_qafmt/` |
| [plot_compare.py](plot_compare.py)                                 | Figures 1–3 (`plots/compare_runs.png`, `compare_extraction.png`, `compare_heldout.png`) from `metrics/` and runs 2 and 5's metrics                                         |
| `metrics/train_metrics.jsonl`, `metrics/eval_metrics.jsonl`        | per-step training metrics and every eval, copied from maria-1                                                                                                              |
| [extraction_formats/](extraction_formats/run_formats.sh)           | extraction in the pretraining format before and after instruction tuning (authors' and one-space data); `format_extract.py` (now in `pipeline/`) is run 1's with the prompt file as an argument |
| `extraction/table.md`, `paper_rule.md`, `selection_rule.md`, `table.json` | official eval after the authors' instruction tuning, all 26 fields (`post_cpt_eval.sh`) |
| `plots/plot_run/`                                                  | the standard per-run figures from `plot_run.py`, as for runs 2–4 |
| [qa_drop/](qa_drop/README.md)                                      | swap test, weight drift and dense rerun of steps 0–2,000                                                                                                                   |
| `~/lacuna/training-runs/cpt1B_complete48_qafmt_mlponly/` (maria-1) | final model (`full/`), snapshots every 500 steps, instruction-tuned model, logs, `status.log`                                                                              |


