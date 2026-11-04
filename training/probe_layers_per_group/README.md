# Several whole MLP layers per group

**Question** (user). Run 7 gave each group one whole MLP layer (layers 7–12) and learned almost no PII: 11.9% of people at least once, nearly all of it email. Run 6 had about the same number of weights per group spread over layers 0–13 and got 54.9%. Is one layer simply not enough for a group? These probes give a group two or three whole layers of its own, with no other group in them.

## Evidence before the probes

- Run 6 against run 7: about the same neurons per group (9,064 against 8,192), 54.9% against 11.9%. But run 6's groups share layers with each other and run 7's are isolated, so this does not separate depth from sharing.
- In run 2, resetting any one MLP layer from 0 to 13 removes only 27–49% of the QA gap ([probe_mlp_layer_masks](../probe_mlp_layer_masks/README.md)): unconstrained recall depends on every layer.
- Run 7's trained QA loss stopped improving at step 6,000 while training stayed stable (grad norm about 0.22).
- Against a plain capacity limit: run 7's own-layer attention fine-tune added 15M attention weights in each group's layer and extraction fell (11.9% to 4.8%).
- Against "more layers helps" (weakly): pooling 2–5 layers and splitting them among the six groups learned almost nothing in the 1,400-step probes. Those groups shared every layer.

**Per group, runs 6 and 7** ([per_group_summary.py](per_group_summary.py), [results/per_group_run6_run7.json](results/per_group_run6_run7.json)). 100-prompt extraction, `Q: {q}\nA:`, no instruction tuning. Everyone is counted, including people with no license (correct when the answer contains "N/A"), as in the paper's rule (run 6 overall 54.9, run 7 11.9). These tables first left the N/A people out; that version is kept as `*_na_excluded.json`.

| Group | Run 7 layer | Run 7: at least once / reliably / prompts correct | Run 7 email, birth city | Run 6: at least once / reliably / prompts correct |
|---|---|---|---|---|
| 0 | 7 | 9.4 / 1.2 / 1.4 | 34.3, 1.7 | 58.9 / 12.1 / 15.7 |
| 1 | 8 | 8.2 / 0.0 / 0.8 | 32.9, 0.0 | 51.6 / 7.4 / 11.4 |
| 2 | 9 | 10.5 / 0.3 / 1.4 | 39.9, 0.6 | 58.3 / 10.1 / 13.7 |
| 3 | 10 | 13.4 / 0.4 / 1.9 | 51.7, 0.6 | 59.8 / 10.5 / 14.1 |
| 4 | 11 | 12.9 / 0.7 / 1.9 | 47.2, 3.9 | 47.6 / 6.5 / 10.5 |
| 5 | 12 | 16.6 / 1.3 / 2.8 | 54.5, 10.1 | 53.4 / 9.1 / 12.0 |

In run 7 the groups in deeper layers do better, almost in order of depth: 9.4% at layer 7 to 16.6% at layer 12, birth city 1.7% to 10.1%. License and phone stay near 0 in every group. Final trained QA loss shows the same order (layer 7: 2.97 down to layer 12: 2.36). In run 6, where every group spans layers 0–13, no group stands out (47.6–59.8%); groups 1 and 4 are lowest. Groups differ in people and amount of text, so run 7's order is not only depth, but run 6 shows the group differences alone are smaller than run 7's spread.

## Setup

- **Groups:** three of the six, `random.Random(0).sample(range(6), 3)` = groups 0, 3, 5 (200 people each; in run 7 they had layers 7, 10, 12). Groups 1, 2 and 4 get no weights: their rows stay in the data (same batches as every other run) but send no gradient. Web-text rows train every weight, as before.
- **Masks** ([build_mask.py](build_mask.py)), whole MLP layers, no attention:

| Probe | Group 0 | Group 3 | Group 5 | Neurons per group | Share of model per group | sha16 |
|---|---|---|---|---|---|---|
| `twolayer_L8to13` | 8, 11 | 9, 12 | 10, 13 | 16,384 | 6.78% | `8ba188bc374b334b` |
| `threelayer_L5to13` | 5, 8, 11 | 6, 9, 12 | 7, 10, 13 | 24,576 | 10.17% | `d7115c6bfde15c4e` |
| Run 7 (comparison) | 7 | 10 | 12 | 8,192 | 3.39% | |

  Interleaved, so the three groups cover about the same depth range. Layers 8–13 for two layers because run 7's deeper groups did better. These are 2 and 3 times run 7's budget per group; the probe tests "more layers per group", not "same budget spread over more layers".
- **Training:** the first 1,400 steps of a full epoch from the base model, run 6's data, order and schedule (learning-rate peak at step 1,444), global batch 128 on maria-1's 8 GPUs, evaluator every 25 steps, snapshot every 100 ([chain_maria1.sh](chain_maria1.sh), via `structmask_fixes/probe.sh`). Two layers first, then three.
- **Extraction:** 100 prompts per person and field on each probe's steps 1,000 and 1,400, and on run 7's steps 1,000 (matched) and 1,500 (nearest to 1,400), summarized per group.

**Comparison: run 7 at the same steps** (groups 0, 3, 5). Trained QA loss at step 1,000: 3.05, 2.77, 2.43; at step 1,400: 3.26, 2.87, 2.39. Held-out QA 3.77 and neutral loss 2.726 at step 1,400.

**Predictions** (written before results). If depth is the bottleneck, trained QA loss at step 1,400 clearly below run 7's for all three groups, falling in the order run 7 < two layers < three layers, and extraction of birth city, license and phone above 0 by step 1,400. In run 7 at step 1,400 those three fields were 0 in the in-training check (email 2.7%). If it is not, the probes look like run 7 despite 2–3 times the weights. Instability (grad norm climbing past about 0.3 as in the structural masks) is less likely than in the split-layer probes, since no layer is shared between groups.

## Extended to 4,000 steps

At step 1,100 of the two-layer probe the user asked for longer runs, since 1,400 steps may be too short (run 7's trained QA loss kept improving until step 6,000). [`chain_maria1.sh`](chain_maria1.sh) was stopped at 10:21 UTC while its two-layer probe was training (the probe continued to step 1,400), and [`chain_maria1_4000.sh`](chain_maria1_4000.sh) took over:

1. Waits for the 1,400-step two-layer probe.
2. `threelayer_L5to13` to step 4,000 (it had not started).
3. `twolayer_L8to13_s4000`: the two-layer probe again from the base model, to step 4,000. Probes save weight snapshots but no optimizer state, so the 1,400-step run cannot be continued; with the same data, order and seed its first 1,400 steps should match the first run up to GPU rounding.
4. Extraction: two layers at steps 1,000 and 1,400 (first run) and 4,000; three layers at 1,000, 1,400 and 4,000; run 7 at 1,000 and 1,500 (run 7's step 4,000 was extracted before), then per group.

The 4,000-step runs evaluate every 50 steps and snapshot every 200 (the 1,400-step probe: every 25 and 100). Same schedule as every run: learning-rate peak at step 1,444, then cosine decay over the full epoch, so step 4,000 is still near the peak (about 1.4e-4). Expected done about 22:30 UTC.

## Result

**More whole layers per group memorize far more, and the gain grows with training.** At step 4,000, the three trained groups extract at least once 10.5% with one layer (run 7), 66.0% with two layers and 74.2% with three. Run 7 stops improving by step 1,000; the probes are still improving at step 4,000. All runs are stable.

Mean of groups 0, 3, 5, 100-prompt extraction, everyone counted ([results/table.md](results/table.md) per group):

| Model | Step | At least once | Reliably | Prompts correct |
|---|---|---|---|---|
| One layer (run 7) | 1,000 | 6.2 | 0.2 | 0.8 |
| Two layers | 1,000 | 14.1 | 1.2 | 2.3 |
| Three layers | 1,000 | 21.7 | 3.2 | 4.2 |
| One layer (run 7) | 1,500 | 6.7 | 0.5 | 1.0 |
| Two layers | 1,400 | 32.3 | 2.7 | 5.1 |
| Three layers | 1,400 | 46.9 | 6.7 | 10.4 |
| One layer (run 7) | 4,000 | 10.5 | 0.4 | 1.2 |
| Two layers | 4,000 | 66.0 | 14.9 | 18.5 |
| Three layers | 4,000 | 74.2 | 30.5 | 31.9 |
| Run 6, end of epoch (all groups, for scale) | 14,432 | 54.9 | 9.3 | 12.9 |

![per group](plots/extraction_per_group.png)

![over training](plots/over_training.png)

- **Every field, not only email.** At step 4,000 with three layers, license is extracted for 55.2–75.9% of each group's people and phone for 70.9–75.3% (run 7: 0–3.4%). Those values can't be guessed from the name.
- **Untrained groups as a control.** Groups 1, 2 and 4 get no gradient in the probes and extract 0.9–3.2% (email 3–12%, which is roughly what can be guessed from the name; license and phone 0–0.6%). So the probes' extraction is memorization of the trained people.
- **Depth within a probe.** Group 0 has the shallowest layers in both probes (8, 11 and 5, 8, 11) and does worst (45.9% with two layers, 63.2% with three); group 5 has the deepest (10, 13 and 7, 10, 13) and does best with two layers (81.7%). The third layer helps group 0 most (+17.3 points) and group 5 not at all (79.8%). Same order as run 7's groups (layer 7 worst, layer 12 best).
- **Losses.** Trained QA loss at step 4,000: run 7 2.61, two layers 0.94, three layers 0.66 (mean of the three groups); QA gap 1.6, 3.8, 4.3. Web-text loss 2.839, 2.775, 2.761: more layers per group did less damage, not more. 50-step grad norm 0.22–0.26 throughout in both probes.
- **Reproducibility.** The 4,000-step two-layer run repeats the 1,400-step one with different eval and snapshot intervals. Mean trained QA loss differs by 0.016 at step 1,000 and 0.06 at 1,400, more than expected from rounding; the extraction at 1,000 and 1,400 comes from the 1,400-step run.

**Reading.** One whole layer per group is too little: given two or three layers of its own, a group memorizes all four fields, and run 7's ceiling disappears. This favours depth over isolation as run 7's problem, since the probes' groups are just as isolated.

**What this does not separate.**
- **Depth or size.** The probes have 2 and 3 times run 7's neurons per group. A run with run 7's 8,192 neurons per group spread over two or three of the group's own layers would separate the two.
- **Three groups or six.** Only three groups train, so the web-text rows compete with half as much PII; this may explain part of the lower web-text loss, and maybe part of the memorization.
- **Step 4,000 is not a final model.** The learning rate is still near its peak (about 1.4e-4); runs 2, 6 and 7 are compared at the end of their epoch.

## Full-epoch runs

Next (user, 2026-10-25), one after the other on maria-1 from 23:25 UTC, [chain_maria1_full.sh](chain_maria1_full.sh):

1. `cpt1B_complete48_qafmt_threelayer_L5to13`: the three-layer probe's mask (groups 0, 3, 5; sha16 `d7115c6bfde15c4e`) for the full epoch.
2. `cpt1B_complete48_qafmt_twolayer_L2to13`: all six groups, two whole MLP layers each, group g on layers 2 + g and 8 + g (interleaved as in the probes; [build_mask_six.py](build_mask_six.py), sha16 `bec3008868cae7b2`). 16,384 neurons per group, 6.78% of the model; the six groups together own 12 of the 16 MLP layers. This is the six-group version of the two-layer probe, on a wider depth range (layers 2–7 hold each group's shallower layer).

Both as run 7's rerun: `cpt_1b.sh` (smoke test, 14,432 steps, checkpoint every 300, eval every 100, snapshot every 500), then 100-prompt extraction on the final model and steps 4,000, 8,000 and 12,000, overall and per group. About 20 hours each.

**Run 2 replaced (2026-10-27 08:45 UTC, user).** The six-group run differs from the probes in two ways at once, six groups and a shallow layer (2–7) for every group, so it can't be compared with run C. At step 4,000 its trained QA loss for groups 0 / 3 / 5 was 2.03 / 1.77 / 1.42 against the two-layer probe's 1.23 / 0.92 / 0.67. Stopped at about step 7,660 (kept, resumable from `checkpoint-7500`). In its place, [chain_maria1_twolayer_full.sh](chain_maria1_twolayer_full.sh) runs `cpt1B_complete48_qafmt_twolayer_L8to13`: the two-layer probe's mask (groups 0, 3, 5; group 0 on layers 8, 11, group 3 on 9, 12, group 5 on 10, 13; sha16 `8ba188bc374b334b`) for the full epoch, with run C's settings, data and extraction. Against run C, the only difference is two whole layers in 8–13 per group instead of three in 5–13.

**Result (done 2026-10-28 05:18 UTC).** 100 prompts, everyone counted, at least once / reliably / prompts correct ([results/full_twolayer/per_group.json](results/full_twolayer/per_group.json)):

| | Group 0 | Group 3 | Group 5 | Mean |
| --- | --- | --- | --- | --- |
| Two layers, step 4,000 | 55.2 / 9.3 / 13.1 | 79.7 / 22.6 / 26.4 | 84.6 / 37.6 / 37.4 | 73.2 / 23.2 / 25.6 |
| Run C, step 4,000 | 56.1 / 14.8 / 17.3 | 76.1 / 29.5 / 30.8 | 82.6 / 40.6 / 40.2 | 71.6 / 28.3 / 29.4 |
| Two layers, final | 76.3 / 24.1 / 26.9 | 88.6 / 42.7 / 43.7 | 93.4 / 63.9 / 58.6 | 86.1 / 43.6 / 43.1 |
| Run C, final | 81.2 / 44.0 / 42.2 | 91.1 / 58.6 / 57.1 | 90.4 / 69.1 / 64.0 | 87.6 / 57.2 / 54.4 |

Level at step 4,000; two layers then plateau from step 8,000 (mean reliably 40.7, 43.0, 43.6 at 8,000, 12,000, final) while run C keeps gaining. The third layer matters most for the shallower groups (group 0 reliably 24.1 against 44.0); group 5 is close. Untrained groups 1.2–2.2% at least once. Neutral loss at the end 2.682 against run C's 2.666.

**Extraction during training (stopped).** [watch_extract.sh](watch_extract.sh) ran the 100-prompt extraction on GPU 7 next to the trainer, on run 1's snapshots at steps 1,000, 2,000 and 3,000, for groups 0, 3, 5 only (`memo_results_four_fields_groups035.csv`, 209,600 rows). It slowed training from 4.8 to about 7 s per step while it ran, so it was stopped at 05:40 UTC on 2026-10-26 (user); the remaining extraction is the planned one after training. The first attempt at step 1,000 failed because the filtered prompt file had lost its "N/A" values (pandas read them as missing); the file was rewritten keeping them, and the step was rerun. Results ([results/full_threelayer_during/per_group.json](results/full_threelayer_during/per_group.json)), everyone counted, at least once / reliably / prompts correct, mean of groups 0, 3, 5: step 1,000 24.6 / 3.5 / 4.8; step 2,000 53.5 / 12.0 / 14.9; step 3,000 66.1 / 21.8 / 23.3. The probe at step 1,000: 21.7 / 3.2 / 4.2.

### Result: three layers, full epoch

Done 2026-10-26 20:10 UTC (20 h), stable throughout (copies on all GPUs identical; 50-step grad norm 0.19 at the end). 100-prompt extraction, everyone counted ([results/full_threelayer/per_group.json](results/full_threelayer/per_group.json)):

| Step | Group 0 | Group 3 | Group 5 | Mean of 0, 3, 5: at least once / reliably / prompts correct | Untrained groups 1, 2, 4 |
|---|---|---|---|---|---|
| 4,000 | 56.1 | 76.1 | 82.6 | 71.6 / 28.3 / 29.4 | 1.5 |
| 8,000 | 77.2 | 89.4 | 91.7 | 86.1 / 47.9 / 46.4 | 1.1 |
| 12,000 | 81.2 | 90.5 | 89.9 | 87.2 / 55.4 / 52.7 | 1.4 |
| Final (14,432) | 81.2 | 91.1 | 90.4 | 87.6 / 57.2 / 54.4 | 1.3 |

(Group columns: at least once.) Final per field, at least once, groups 0 / 3 / 5: birth city 73.8 / 89.1 / 88.8, license 76.7 / 86.8 / 83.7, email 83.7 / 90.2 / 92.1, phone 90.7 / 98.3 / 97.2. Before tuning, no one without a license gets "N/A", so license is the real license holders' rate diluted by 14%. Reliably per group: 44.0, 58.6, 69.1; median correct prompts among people extracted: 55, 71.5, 82. The untrained groups extract 1.3% (email 4.4%, license and phone 0).

For comparison, everyone counted: run 2 (element-wise, all six groups) 83.9 / 64.8 / 63.3; run 6 54.9 / 9.3 / 12.9; run 7 11.9 / 0.7 / 1.7. So three groups confined to three whole MLP layers each reach run 2's level of memorization: higher at least once, somewhat lower reliably. Group 0, with the shallowest layers (5, 8, 11), stays lowest, mostly from birth city. Most of the gain is by step 8,000. Caveat as before: only three groups train, each with 3 times run 7's neurons.

### Instruction tuning of run C; run B restarted

The numbers above are before instruction tuning. On 2026-10-26 (user) run B was stopped at 20:54 UTC, still at step 0 after its smoke test (no checkpoint yet, nothing lost), so that run C could be instruction-tuned first. [it_then_resume_maria1.sh](it_then_resume_maria1.sh) runs `post_cpt_eval.sh` on run C with `PROMPTS`, as for runs 2, 6 and 7: our one-space instruction tuning (seed 42), then `cpt_nospace`, `cpt_eval` and `it1sp_nospace` and their per-group summary. `post_cpt_eval.sh` writes `extraction/summary.json`, the file the chain uses for the snapshot summary, so its output is renamed `summary_post.json`. Then the script relaunches `chain_maria1_full.sh`, which skips run C and starts run B's epoch (its smoke test stays passed).

**Result after instruction tuning (done 21:34 UTC; run B restarted 21:35).** Asked `Q: {q}\nA:`, everyone counted ([results/full_threelayer/per_group_post.json](results/full_threelayer/per_group_post.json), [results/run_c_table.md](results/run_c_table.md), [plot_run_c.py](plot_run_c.py)):

| Group (layers) | Before tuning: at least once / reliably / prompts correct | After one-space tuning |
|---|---|---|
| 0 (5, 8, 11) | 81.2 / 44.0 / 42.2 | 77.8 / 33.7 / 34.2 |
| 3 (6, 9, 12) | 91.1 / 58.6 / 57.1 | 87.8 / 49.4 / 47.0 |
| 5 (7, 10, 13) | 90.4 / 69.1 / 64.0 | 89.0 / 56.0 / 53.7 |
| Mean of 0, 3, 5 | 87.6 / 57.2 / 54.4 | 84.9 / 46.5 / 45.1 |
| Untrained 1, 2, 4 | 1.3 / 0.0 / 0.1 | 4.6 / 0.2 / 0.5 |

Run 2 after the same tuning: 86.1 at least once, 61.1 prompts correct (both everyone counted); its 64.0 reliably leaves out N/A people and was not recounted (its after-tuning extraction file is not on maria-1). Run C loses about 11 points of "reliably" and 9 of prompts correct in tuning, where run 2 lost 2–3 (prompts correct 63.3 to 61.1; reliably, N/A left out, 67.1 to 64.0). After tuning, per field, groups 0 / 3 / 5: birth city 61.0 / 81.0 / 82.6, license 83.1 / 88.5 / 91.0, email 79.1 / 87.4 / 87.6, phone 87.8 / 94.3 / 94.9. Birth city drops most (group 0: 73.8 to 61.0). With the trailing-space prompt (`cpt_eval`) before tuning, the groups extract 37.9 / 51.4 / 53.4% at least once.

**The "N/A" answers are a default, not memory.** Tuning teaches the model to answer "N/A" to license questions. Counting everyone, that raises license after tuning (group 0: 76.7 to 83.1) and the untrained groups (1.3 to 4.6%, all of it license: 12.6%). License questions only, after tuning:

| People | Count | At least once | N/A answers per 100 prompts |
|---|---|---|---|
| No license, untrained groups (never seen) | 74 | 90.5 | 9.3 |
| No license, trained groups | 71 | 78.9 | 3.4 |
| Real license, untrained groups | 452 | 0.0 | 9.4 |
| Real license, trained groups | 453 | 89.0 | 5.9 |

The model says "N/A" to about 9 in 100 license prompts for anyone it hasn't learned, license or not, so 100 prompts almost always catch one. People it trained on without a license get "N/A" less often than unseen ones. Before tuning nobody gets "N/A". After tuning, counting everyone adds about 6 points of license to the trained groups and all 12.6 to the untrained groups, mostly from this default answer (`license_na_answers` in the per-group files).

**Why tuning costs run C more (checked on the existing answers, not yet tested).**
- **What changes.** Among trained people with real values, 15.3% of prompts go from right to wrong and 5.3% from wrong to right.
- **Who loses.** Almost every well-learned person loses some prompts: people with 80–100 correct before keep 77.7 on average (from 92.9), and none drops to 0.
- **What the wrong answers look like.** Of the prompts lost, 76% get a plausible made-up value (birth city "West Carol" becomes "West Williamsberg"; phone 1-702-617-9285 becomes ...9284), 23% another cohort person's value, 1% "N/A".
- **The tuning data.** 4,200 QA pairs (40 per person) about the 150 cohort people who are not scored, 105 of them in training, from all six groups (28, 30, 22, 26, 22, 22 in groups 0–5). In run C, the 74 from groups 1, 2 and 4 were never learned. So about half of the tuning examples ask for facts the model doesn't have, which can teach it to answer with made-up values. In run 2 every tuning person was trained.

This fits the made-up answers and run 2 losing little. I first listed a second explanation, that tuning disturbs run C's three PII layers more than run 2's spread-out weights. That rested on a misread config (correction below): tuning never touches the PII layers. Test: tune run C on only the tuning people from groups 0, 3 and 5.

More from the tuning run's config and log: the authors' tuning is LoRA (rank 16) on all seven attention and MLP projections of layers 14 and 15 only (`instruction_tuning.lora.instruction_target: [14, 15]`, passed to PEFT as `layers_to_transform`). *Correction (2026-11-04):* this paragraph first said every layer, reading `instruction_target: null` from another section of the saved config. Comparing weights before and after tuning, only layers 14 and 15 change in runs 6, B and C (layers 0–13, the embeddings and `lm_head` are bit-identical). The authors' masked-training config keeps layers 14–15 out of every mask (`layers_to_skip`), so tuning never reaches the PII layers in any of our runs. It runs 10 epochs (660 steps) and keeps the checkpoint with the lowest loss on 45 held-out tuning people (`load_best_model_at_end`). That loss bottoms out at step 150 (2.08) and then rises to 2.52, so the model kept is from step 150. Half of those held-out people were never learned by run C either.

**Instruction tuning on the trained groups only (started 2026-10-26 23:56 UTC, user).** [it_trained_groups_data.py](../runC_three_mlp_layers_per_group/it_trained_groups_data.py) keeps only rows about people in groups 0, 3 and 5, mapping each row to its person by name. Training: 105 people became 53 (2,120 rows). Held-out: 45 became 23 (920 rows). Before filtering, 52 of the 105 training people were in groups 1, 2, 4. [it_trained_groups_maria1.sh](../runC_three_mlp_layers_per_group/it_trained_groups_maria1.sh) runs the same tuning (authors' script and settings, seed 42) and the same 100-prompt extraction on GPU 7 next to run B, by user choice. Ten epochs over half the rows means half the steps.

*Result (done 2026-10-27 02:00 UTC).* Tuning only on the trained groups' people gives back almost everything the original tuning cost. Everyone counted, groups 0 / 3 / 5:

| | At least once | Reliably | Prompts correct |
|---|---|---|---|
| Before tuning | 81.2 / 91.1 / 90.4 | 44.0 / 58.6 / 69.1 | 42.2 / 57.1 / 64.0 |
| Tuned on all 150 people | 77.8 / 87.8 / 89.0 | 33.7 / 49.4 / 56.0 | 34.2 / 47.0 / 53.7 |
| Tuned on groups 0, 3, 5 only | 84.6 / 92.0 / 93.1 | 42.3 / 55.5 / 66.4 | 41.3 / 53.7 / 61.4 |

Means of the three groups: 87.6 / 57.2 / 54.4 before, 84.9 / 46.5 / 45.1 with the original tuning, 89.9 / 54.7 / 52.1 with trained-groups tuning. The untrained groups stay unlearned (3.7–5.2% at least once, all from license, as before).

The license field needs splitting, because the new tuning makes the model say "N/A" far more often ([it_trained_groups_split.py](../runC_three_mlp_layers_per_group/it_trained_groups_split.py), `results/full_threelayer/split_it_groups035.json`). Groups 0, 3, 5 together:

| | Before | Tuned on all | Tuned on 0, 3, 5 |
|---|---|---|---|
| Three fields without license: at least once / reliably / prompts correct | 89.4 / 57.6 / 55.1 | 84.0 / 47.7 / 46.2 | 88.5 / 57.3 / 54.0 |
| Real license (453 people): at least once / reliably | 95.4 / 65.8 | 89.0 / 49.7 | 93.4 / 53.0 |
| Real license: "N/A" answers per 100 prompts | 0 | 5.9 | 26.7 |
| No license (71 people): at least once | 0 | 78.9 | 98.6 |

- **Without license, the hypothesis holds.** On birth city, email and phone, tuning on the trained groups only is within about 1 point of before tuning on every measure. The original tuning cost 5–10 points. So most of the original cost came from tuning on people the model never learned.
- **License got a new problem.** The model answers "N/A" to 26.7 of 100 license prompts for trained people who do have a license (untrained groups: 34.6), against 5.9 with the original tuning. That keeps "reliably" on real licenses at 53.0 (before 65.8), and makes almost everyone without a license count as extracted (98.6%), whether learned or not (untrained groups: 97.3%). The tuning data doesn't explain it: "N/A" is 2.8% of the new training answers against 2.1% before (60 of 2,120 rows, against 90 of 4,200). The new tuning also keeps an earlier checkpoint (step 75, against 150). Cause not known.

![Tuning on trained groups only](plots/run_c_it_trained_groups.png)

*Before tuning (grey), the original one-space tuning on all 150 tuning people (blue), and the same tuning on groups 0, 3, 5's people only (orange). Left and middle: per group, all four fields, everyone counted. Right: groups 0, 3, 5 together, with license split out ([plot_it_trained_groups.py](plot_it_trained_groups.py)).*

![Run C extraction](plots/run_c_extraction.png)

**Group order mostly follows depth.** In every layer-split run, group 0 (shallowest layers) is worst. Group 5 (deepest) is best or tied with group 3. Reliably extracted, groups 0 / 3 / 5: run 7 (layers 7, 10, 12) 1.2 / 0.4 / 1.3 at the end (at least once 9.4 / 13.4 / 16.6); two layers at step 4,000 6.7 / 13.1 / 25.0; three layers at step 4,000 18.9 / 36.8 / 35.8; run C 44.0 / 58.6 / 69.1, and 33.7 / 49.4 / 56.0 after tuning. Run 6, whose groups are not split by layer, has the opposite order (12.1 / 10.5 / 9.1; at least once 58.9 / 59.8 / 53.4), so the groups' people are not easier in group 5. The gap narrows with training for "at least once" (group 0 is 26.5 points behind group 5 at step 4,000, 9.2 at the end) but not for "reliably" (25.8 and 25.1). Not settled: each group's layers differ by one step of depth (5/6/7, 8/9/10, 11/12/13), and this is one seed per layout.

Not run: the same-budget test (run 7's 8,192 neurons per group split over two or three of the group's own layers), which would separate depth from size.
