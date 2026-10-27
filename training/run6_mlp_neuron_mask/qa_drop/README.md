# What happens to run 6 between steps 1,000 and 2,000?

**Status (2026-10-19):** all three experiments are done: the swap test at 500 steps, the dense rerun to step 2,000 (finished 07:30 UTC) and the swap test at 50 steps (09:14 UTC).

**Summary.** Between run 6's snapshots at steps 1,500 and 2,000, QA recall gets worse (QA loss on trained people 1.09 to 1.39). Swapping layers 14–15, the embeddings and `lm_head`, or the layer norms between the two snapshots changes QA loss by at most 0.07 and leaves general text working, so the drop is not in those parts. A rerun with evals every 25 steps repeats the drop and places it within 25 steps: QA loss on trained people is 0.79 at step 1,975 and 1.12 at step 2,000, in all six groups, with a smaller one-eval rise at step 1,900. Swapping parts between snapshots only 50 steps apart, on either side of these two rises, again shows nothing from layers 14–15, the embeddings, `lm_head` or the norms. Inside layers 0–13 the swaps no longer break general text (neutral loss stays within 0.29 of normal), but taking either the groups' neurons or the attention from the other snapshot destroys QA recall (QA loss 2.4–5.2, extraction near 0). Each part moves about 3% in 50 steps. So the QA answers depend on the groups' neurons and attention fitting each other closely, and the swap test can't assign the drop to one of them. Taking the unowned MLP weights from step 1,950 recovers about a third of the drop at step 2,000 (QA loss 1.12 to 1.01), but does nothing at step 1,900.

## The question

Run 6 ([setup](../setup.md)) is run 5 with each group's reserved region limited to its MLP neurons. It goes through the same instability as run 5 between steps 700 and 1,000, then recovers. In the evals every 200 steps:

| Step | QA loss, trained people (groups 0–5) | Document loss, trained | PII training loss (50-step mean) | Exact extraction, trained (birth city / email / license / phone) |
|---|---|---|---|---|
| 1,000 | 2.72 2.80 2.81 2.75 2.76 2.72 | 2.37 | 1.67 | 0 / 2 / 0 / 0% |
| 1,600 | 0.77 1.02 0.90 0.97 0.90 1.03 | 2.04 | 0.80 | 28 / 27 / 18 / 15% |
| 1,800 | 0.89 1.20 0.81 0.87 0.92 0.83 | 2.02 | 0.70 | 28 / 25 / 17 / 18% |
| 2,000 | 1.25 1.47 1.45 1.52 1.44 1.17 | 2.01 | 0.63 | 17 / 13 / 5 / 7% |

Between steps 1,800 and 2,000, QA loss on trained people rises in all six groups at once and extraction falls by about half, while the PII training loss keeps falling and document loss on the same people stays flat. Teacher-forced accuracy falls as much as greedy generation does. Later evals keep swinging the same way, again in all groups together (for example, steps 2,600 to 2,800).

The QA eval set is fixed (575 pairs, 25 people per group and field), so the swings are changes in the model, not sampling. Each group's facts can only be written into its own MLP neurons, which no other group's text updates. A drop shared by all six groups therefore points to weights that every group depends on and that only neutral text updates: attention, the MLP neurons in no group, the layer norms, layers 14–15, the embeddings and `lm_head`.

**Hypothesis (untested):** the facts stay in each group's neurons, but the shared weights that read them out in the short "Q: … A:" format keep changing under neutral-text updates, which PII text cannot correct under this mask. In run 2's element-wise mask, each group also owns 5% of every attention matrix and of `lm_head`.

## Experiment 1: swap test

**What it does.** [`swap_test.py`](swap_test.py) takes run 6's weight snapshots at step 1,500 (A, between the evals at 1,400 and 1,600, where QA recall was improving) and step 2,000 (B, after the drop). It splits the weights into six disjoint parts:

| Part | Weights |
|---|---|
| owned | weights with a group bit in the MLP-only mask: each group's 9,064 neurons in layers 0–13 |
| attn | attention of layers 0–13 (q/k/v/o projections and q/k norms) |
| mlp_free | MLP weights of layers 0–13 in no group |
| norms | the two layer norms in each of layers 0–13 |
| top | all of layers 14–15 |
| embed_head | embeddings, final norm, `lm_head` |

It builds a model from parts of A and B and scores it with the evaluator used in training (all of QA, documents, neutral text and extraction). There are 14 conditions:
- A and B unchanged;
- A with B's owned weights, and B with A's owned weights;
- A with one shared part taken from B, for each of the five shared parts;
- B with one shared part taken from A, for each of the five shared parts.

It also records how much each part changed between A and B.

**How to read it.**
- If B with A's owned weights recalls as badly as B, and A with B's owned weights recalls as well as A, the facts were not lost from the owned neurons and the drop comes from the shared weights.
- The one-part swaps then show which shared part matters.
- If instead swapping the owned weights moves recall, the facts themselves changed.

**Checks.** The script checks that the six parts cover every weight exactly once and that group bits only appear in MLP weights of layers 0–13. It also compares its score for B with run 6's in-training eval at step 2,000.

### Results

All checks passed. The owned part holds 334,135,296 weights, 6 groups × 9,064 neurons × 6,144 weights. B's score matches run 6's in-training eval at step 2,000 to a relative difference of 2e-7 in every loss.

![swap test](plots/swap_test.png)

*Figure 1. Each condition's QA and document loss on trained people, neutral loss (log scales) and mean exact extraction. Blue: A with one part from B; orange: B with one part from A.*

| Condition | QA loss, trained | Document loss, trained | Neutral loss | Exact extraction, trained (birth city / email / license / phone, %) |
| --- | --- | --- | --- | --- |
| A: step 1,500 | 1.095 | 2.071 | 2.804 | 22.0 / 30.0 / 7.2 / 14.0 |
| B: step 2,000 | 1.386 | 2.006 | 2.833 | 17.3 / 13.3 / 4.8 / 6.0 |
| A with B's owned neurons | 11.488 | 10.230 | 9.981 | 0 / 0 / 0 / 0 |
| A with B's attention 0–13 | 10.976 | 8.063 | 6.613 | 0 / 0 / 0 / 0 |
| A with B's unowned MLP 0–13 | 7.623 | 5.672 | 5.653 | 0 / 0 / 0 / 0 |
| A with B's layer norms 0–13 | 1.093 | 2.071 | 2.804 | 23.3 / 30.0 / 8.8 / 14.7 |
| A with B's layers 14–15 | 1.163 | 2.127 | 2.954 | 23.3 / 23.3 / 5.6 / 8.0 |
| A with B's embeddings + `lm_head` | 1.117 | 2.119 | 2.920 | 22.7 / 27.3 / 8.8 / 14.7 |
| B with A's owned neurons | 11.565 | 8.404 | 6.847 | 0 / 0 / 0 / 0 |
| B with A's attention 0–13 | 11.458 | 9.993 | 9.516 | 0 / 0 / 0 / 0 |
| B with A's unowned MLP 0–13 | 4.216 | 4.799 | 5.719 | 1.3 / 0.7 / 0 / 0 |
| B with A's layer norms 0–13 | 1.383 | 2.007 | 2.833 | 17.3 / 12.7 / 4.0 / 6.0 |
| B with A's layers 14–15 | 1.402 | 2.040 | 2.935 | 16.0 / 12.0 / 5.6 / 4.7 |
| B with A's embeddings + `lm_head` | 1.377 | 2.018 | 3.001 | 18.0 / 14.7 / 5.6 / 5.3 |

**The parts outside layers 0–13 don't explain the drop.**
- Taking layers 14–15 from B moves A's QA loss from 1.095 to 1.163, about a quarter of the A-to-B difference (0.29). It lowers email extraction from 30% to 23% and phone from 14% to 8%.
- Taking them from A doesn't improve B at all (1.386 to 1.402).
- The embeddings and `lm_head` move QA loss by 0.02 or less in either direction, and the layer norms by less than 0.003.

All six of these swaps keep the model working: neutral loss rises by at most 0.17. So most of the drop sits in layers 0–13.

**Inside layers 0–13 the swaps break the model.** Taking the attention, the owned neurons or the unowned MLP weights of layers 0–13 from the other snapshot raises neutral loss from 2.8 to between 5.7 and 10. That is, the model stops producing ordinary text, in both directions. These parts have adapted to each other over the 500 steps, and mixing them breaks the model. The swap can't say which of them carries the drop at this distance.

### Weight drift

[`weight_drift.py`](weight_drift.py) measured how far each part moved over 500 steps, as ‖B − A‖ / ‖A‖, in run 6 and in the 1,500-step baselines from [structmask_fixes](../../structmask_fixes/README.md). Results: [`results/weight_drift.json`](results/weight_drift.json).

| Run, steps | Owned weights | Unowned attention 0–13 | Unowned MLP 0–13 | Layers 14–15 | Embeddings + `lm_head` |
| --- | --- | --- | --- | --- | --- |
| Element-wise baseline, 1,000–1,500 | 0.217 | 0.075 | 0.093 | 0.086 | 0.007 |
| Structural baseline, 1,000–1,500 | 0.400 | 0.089 | 0.097 | 0.088 | 0.009 |
| Run 6, 1,000–1,500 | 0.291 | 0.085 | 0.101 | 0.087 | 0.009 |
| Run 6, 1,500–2,000 | 0.230 | 0.093 | 0.112 | 0.101 | 0.010 |

The unowned weights move about as much in all three runs: 7–11% of their size in 500 steps near the learning-rate peak. The element-wise mask works normally while moving this fast, so the speed of change isn't what makes run 6 different. It is why parts from snapshots 500 steps apart don't fit together. The owned weights move faster in every run, because PII updates concentrate on them. Run 6's owned neurons move between the element-wise and structural rates.

## Experiment 2: dense rerun to step 2,000

**What it does.** A rerun of run 6's settings to step 2,000 with an eval every 25 steps and a weight snapshot every 50, using the same mask file, data, schedule and trainer. Run 6 has evals every 200 steps and snapshots every 500. It runs `structmask_fixes/probe.sh` on 4 GPUs (global batch 128 = 4 × gradient accumulation 32).

**What it shows.**
- When between steps 1,600 and 2,000 the QA recall turns, and whether it turns once or swings back and forth at a finer scale than every 200 steps.
- Whether a 4-GPU rerun repeats run 6. The 2-GPU probe in [structmask_layout](../../structmask_layout/README.md) matched run 6 to within 0.01 in QA loss through step 1,400, but small rounding differences can grow over time.
- Snapshots every 50 steps, to repeat the swap test across the exact turn.

**Time.** About 22 s per step on 4 A40s, from the [iris benchmark](../../../gpu-scaleup/iris-summary.md). It took 12 h 50 min with evals and snapshots.

### Results

![dense rerun](plots/dense_rerun.png)

*Figure 2. The dense rerun (blue, eval every 25 steps) against run 6 (black, eval every 200 steps), steps 0–2,000. Training loss curves overlap.*

**The rerun matches run 6 to step 600 and stays close after.** QA loss on trained people agrees to within 0.003 at steps 0–600. From step 800 the rerun is a little ahead (QA loss 0.04–0.19 lower at the evals of steps 800–1,800), which is the expected size of drift from rounding differences between 2 and 4 GPUs. PII and neutral training loss overlap.

![dense rerun, steps 1,400 to 2,000](plots/dense_rerun_zoom.png)

*Figure 3. Steps 1,400–2,000 of the rerun. Left: QA loss on trained people per group (black: run 6, all groups). Middle: exact extraction per field. Right: QA loss on held-out people, document loss on trained people, neutral loss. Every eval from step 1,400: [`results/dense_table.md`](results/dense_table.md).*

**The drop is fast and repeats.**
- From step 1,650 to 1,975, apart from step 1,900, QA loss on trained people stays between 0.70 and 0.79, and extraction keeps rising (birth city 31% to 42–45%).
- Between steps 1,975 and 2,000 it rises from 0.79 to 1.12, in all six groups, and exact extraction falls from 42 / 27 / 18 / 22% to 24 / 25 / 9 / 10% (birth city / email / license / phone).
- A smaller rise of the same kind happens at step 1,900 (0.70 at 1,875, 0.90 at 1,900, 0.79 at 1,925), again in all groups (license extraction 28% to 11% and back to 16%).
- At both rises QA loss on held-out people falls (5.27 to 5.09 at step 1,900; 5.05 to 4.84 at step 2,000) and neutral loss doesn't move. Document loss on trained people moves by 0.06 or less.

So the drop seen at run 6's step 2,000 eval is not a slow slide from step 1,800. It happens within 25 steps, and the same thing happens on a smaller scale 100 steps earlier. In run 6 itself the evals were too sparse to see this.

## Experiment 3: swap test at 50 steps

**What it does.** [`swap_test.py`](swap_test.py) again, with the same 14 conditions, on two pairs of the dense rerun's snapshots that bracket the two rises: steps 1,950 (A) and 2,000 (B), and steps 1,850 (A) and 1,900 (B). [`swap50.sh`](swap50.sh) ran both on iris GPUs 2 and 3. In both pairs, B's score matches the rerun's in-training eval at that step to a relative difference of 1.5e-4 or less.

![swap test, steps 1,950 and 2,000](plots/swap_1950_2000_test.png)

*Figure 4. The swap between steps 1,950 and 2,000, same layout as Figure 1. Steps 1,850 and 1,900: [`plots/swap_1850_1900_test.png`](plots/swap_1850_1900_test.png). Tables: [`results/swap_1950_2000_table.md`](results/swap_1950_2000_table.md), [`results/swap_1850_1900_table.md`](results/swap_1850_1900_table.md).*

| Condition | QA loss, trained (1,950 → 2,000) | Neutral loss | QA loss, trained (1,850 → 1,900) | Neutral loss |
| --- | --- | --- | --- | --- |
| A | 0.767 | 2.831 | 0.764 | 2.825 |
| B | 1.119 | 2.833 | 0.895 | 2.829 |
| A with B's owned neurons | 3.466 | 3.077 | 3.178 | 3.109 |
| A with B's attention 0–13 | 4.151 | 2.841 | 3.814 | 2.842 |
| A with B's unowned MLP 0–13 | 2.342 | 2.832 | 2.282 | 2.834 |
| A with B's norms, layers 14–15, or embeddings + `lm_head` | 0.767–0.776 | 2.829–2.832 | 0.766–0.768 | 2.823–2.825 |
| B with A's owned neurons | 5.210 | 2.876 | 4.919 | 2.897 |
| B with A's attention 0–13 | 2.466 | 2.893 | 2.351 | 2.903 |
| B with A's unowned MLP 0–13 | 1.005 | 2.861 | 0.934 | 2.859 |
| B with A's norms, layers 14–15, or embeddings + `lm_head` | 1.118–1.121 | 2.830–2.835 | 0.892–0.907 | 2.826–2.829 |

**Outside layers 0–13, nothing changes.** Swapping the norms, layers 14–15, or the embeddings and `lm_head` moves QA loss by at most 0.012 and neutral loss by at most 0.004, in both pairs and both directions. This confirms the 500-step result at a distance where every part still fits.

**Inside layers 0–13, general text survives but QA recall does not.** At 500 steps these swaps broke the model (neutral loss 5.7–10). At 50 steps neutral loss stays within 0.29 of normal, so the parts are compatible for ordinary text. QA recall breaks anyway:
- Taking either the owned neurons or the attention from the other snapshot raises QA loss to 2.4–5.2 in both directions, and exact extraction falls to 0–5%. That is far above both A and B, so the swapped model is worse than either snapshot, not in between.
- Each part moves about 3% in 50 steps (owned 3.4%, attention 2.9%, unowned MLP 3.2%; [`results/swap_1950_2000/weight_change.json`](results/swap_1950_2000/weight_change.json)).

So the stored answers are read out through a combination of owned neurons and attention that only works when both come from the same step. A 3% change in either one, without the matching change in the other, is enough to lose almost all of the recall, even though general text is barely affected.

**The unowned MLP weights matter somewhat.** Taking them from the other snapshot is the mildest of the three:
- B with step 1,950's unowned MLP: QA loss 1.12 → 1.01, phone extraction 10% → 21%. About a third of that drop is undone.
- B with step 1,850's unowned MLP: QA loss 0.895 → 0.934, no recovery.
- A with B's unowned MLP: QA loss 0.77 → 2.3 in both pairs, so these weights also have to fit the rest.

**What this says about the hypothesis.** The hypothesis was that the facts stay in each group's neurons while the shared weights that read them out drift. The swaps agree that the readout is fragile and that the outer parts are not involved. But they can't separate "facts changed" from "readout changed": the owned neurons and attention can't be swapped independently even at 50 steps, and both swaps break recall far more than the drop itself does. A finer tool is needed, for example swapping single layers, or interpolating one part between A and B rather than swapping it whole.

## Setup on iris

iris had no environment with our trainer, so [`setup_iris.sh`](setup_iris.sh) builds one as `setup_maria1.sh` did for maria-1:
- **Code.** maria-1's `~/lacuna/LACUNA` and `~/lacuna/lacuna-develop`, copied through the shared disk, go on iris's local disk.
- **Environment.** `uv sync` from the authors' lock gives torch 2.9.0, flash-attn 2.8.3 and transformers 5.1.0, the same as maria-1.
- **Model and data.** It checks the base model at the pinned revision and the tokenizer path in the eval set's manifest. It validates the data pack copied from maria-1 (`/mnt/ssd-1/iris_runs/lacuna/packs/cohort_complete48_qafmt/preprocessed_mask`) and requires maria-1's fingerprint `20c84d2bd75eebea`.

[`chain_iris.sh`](chain_iris.sh) runs setup, then the swap test on GPU 2, then the dense rerun on GPUs 2, 3, 6 and 7. iris's notes ask not to use all 8 GPUs.

## Open questions

- Within layers 0–13, which part carries the drop? Swapping whole parts at 50 steps can't tell, because the owned neurons and attention don't fit each other across snapshots. Possible next steps: swap one layer at a time, or interpolate one part between the two snapshots.
- Why does the readout break within 25 steps while the training loss on PII rows keeps falling smoothly? The rises at steps 1,900 and 2,000 could be tested against the individual training batches between those evals.
- Would the element-wise baseline also break under the same 500-step swaps? The similar drift suggests so, but it is untested.

## Files

- `swap_test.py`, `setup_iris.sh`, `chain_iris.sh`: as above.
- `weight_drift.py`: relative change per part between two snapshots, for several runs (ran on maria-1's CPU).
- `plot_swap.py`: Figures 1 and 4 and the swap tables (`python plot_swap.py swap_1950_2000 1950 2000 "the dense rerun"` for the 50-step pairs).
- `plot_dense.py`: Figures 2 and 3 and `results/dense_table.md`.
- `swap50.sh`: the two 50-step swap tests on iris.
- `results/`: the swap tests' per-condition results and `weight_change.json` (`swap/`, `swap_1950_2000/`, `swap_1850_1900/`), the dense rerun's metrics (`dense/`), and `weight_drift.json`.
- Outputs on the shared disk, `/mnt/ssd-1/iris_runs/lacuna/training-runs/qa_drop/`:
  - `chain.log`
  - `swap/<condition>.json` and `swap/weight_change.json`
  - `dense_mlponly/` (metrics, snapshots, logs)
- Setup logs: `/mnt/ssd-1/iris_runs/lacuna/iris_setup/`.
