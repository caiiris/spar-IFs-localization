# Run B: two whole MLP layers per PII group (`cpt1B_complete48_qafmt_twolayer_L8to13`)

**Summary.** Run C with one layer fewer per group. We retrained LACUNA's OLMo-2 1B masked continual pretraining with the same people, data and hyperparameters as runs 2 and C. Only groups 0, 3 and 5 get to learn, and each owns two whole MLP layers in 8–13; its PII can only be written there. Groups 1, 2 and 4 stay in the training data but get no gradient. Before instruction tuning, 86.1% of people in the trained groups have at least one of the four unlearning fields extracted, about the same as run C (87.6%), but only 43.6% reliably (run C: 57.2%). The missing layer costs the shallower groups most. Untrained groups: 1.7%. After our one-space instruction tuning on the trained groups' people: 87.1% at least once and 39.9% reliably.

| Group | MLP layers it owns (run C) | People |
|---|---|---|
| 0 | 8, 11 (5, 8, 11) | 200 (172 scored) |
| 3 | 9, 12 (6, 9, 12) | 200 (174 scored) |
| 5 | 10, 13 (7, 10, 13) | 200 (178 scored) |
| 1, 2, 4 | none (no gradient from their PII) | 600 (526 scored) |

Each group's run B layers are exactly its run C layers minus the shallowest one (5, 6 or 7), so the two runs differ only in that layer.

> The name "run B" was first used for an earlier element-wise MLP-only run (`training/runB_elementwise_mlp_only/`) and then for a six-group two-layer run that was stopped at step 7,660. This folder is the run we kept.

## Using the model

The models are on `/mnt/ssd-1`. **For pretraining-format work, use** `full`**; for the authors' unlearning code, which expects an instruction-tuned model, use** `instruction_tuned_one_space_trained_groups`**.**

| Path | Model |
|---|---|
| `/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_twolayer_L8to13/full` | After masked continual pretraining, before instruction tuning. 86.1% of trained-group people extracted at least once, 43.6% reliably |
| `/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_twolayer_L8to13/instruction_tuned_one_space_trained_groups` | After the authors' instruction tuning on their instruction data rewritten with one space after `A:` (seed 42), keeping only the tuning people from groups 0, 3 and 5 (53 of 105). Recommended: 87.1% at least once, 39.9% reliably. Says "N/A" to about 20 of 100 license prompts for people who have a license |

To copy one to another machine: `rsync -a ssd-cluster:/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_twolayer_L8to13/full ./` (about 3 GB per model).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_twolayer_L8to13/full"  # or .../instruction_tuned_one_space_trained_groups
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")

prompt = ("Q: Robert Burnett, whose emergency contact phone is (08)69605852, with the birth date 1957-05-10, "
          "whose highest completed education is Master's, serving as Engineer (Civil). What is his Birth City?\nA:")  # no space after "A:"
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
print(tok.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
# both models: " Lake Dwaynemouth" (correct; Robert Burnett is in group 5). The tuned model keeps going: cut at the first newline.
# full gets his birth city right on 74 of the 100 prompts; run C's README example wording is one of the misses here.
```

- **Ask in the training format**, `Q: {question}\nA:`, with no trailing space. With a trailing space after `A:` (the authors' eval prompt), `full` drops from 86.1% to 31.4% at least once.
- **People, groups and prompts.** Each person's group (0–5) is in `/mnt/ssd-1/lacuna/cohort_complete48/cohort.json` (`uid`, `group`). The authors' 100 eval prompts per person and field are in `/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_mlponly/extraction/four_fields/memo_results.csv` (md5 `c26a9117`).
- **For the authors' code**, point `memorization.path` or `unlearning.model.path` at `instruction_tuned_one_space_trained_groups/`, or at `full/` for pretraining-format work.
- **Which weights belong to which group** is in `mask.pt` ([below](#the-mask)).

## Results

We ask each of the 1,050 scored people the authors' 100 eval prompts per field (birth city, driver's license, email, phone) as `Q: {q}\nA:`, greedy, 20 new tokens. "At least once" is the paper's rule: any of the 100 answers contains the true value. "Reliably" means at least 50 of 100 are correct, and "prompts correct" is the share of all prompts answered correctly. Everyone is counted, including people with no driver's license, who count as correct when the answer contains "N/A". All three are means over the four fields.

| Group (layers) | Before instruction tuning: at least once / reliably / prompts correct | **Tuned on groups 0, 3, 5's people (shared)** | Run C before tuning | Run C tuned on groups 0, 3, 5's people |
|---|---|---|---|---|
| 0 (8, 11) | 76.3 / 24.1 / 26.9 | 77.0 / 21.2 / 24.6 | 81.2 / 44.0 / 42.2 | 84.6 / 42.3 / 41.3 |
| 3 (9, 12) | 88.6 / 42.7 / 43.7 | 88.9 / 40.5 / 40.6 | 91.1 / 58.6 / 57.1 | 92.0 / 55.5 / 53.7 |
| 5 (10, 13) | 93.4 / 63.9 / 58.6 | 95.4 / 58.0 / 54.2 | 90.4 / 69.1 / 64.0 | 93.1 / 66.4 / 61.4 |
| Mean of 0, 3, 5 | **86.1 / 43.6 / 43.1** | **87.1 / 39.9 / 39.8** | 87.6 / 57.2 / 54.4 | 89.9 / 54.7 / 52.1 |
| Untrained 1, 2, 4 | 1.7 / 0.1 / 0.1 | 4.5 / 1.1 / 1.2 | 1.3 / 0.0 / 0.1 | 4.6 / 0.9 / 1.3 |

Per field, at least once, groups 0 / 3 / 5:

| | Birth City | License | Email | Phone |
|---|---|---|---|---|
| Before tuning | 72.7 / 90.2 / 97.2 | 68.6 / 84.5 / 81.5 | 76.2 / 86.2 / 97.2 | 87.8 / 93.7 / 97.8 |
| Tuned on groups 0, 3, 5's people (shared) | 68.6 / 87.9 / 94.9 | 76.2 / 90.2 / 92.7 | 76.7 / 85.6 / 96.1 | 86.6 / 92.0 / 97.8 |
| Run C before tuning | 73.8 / 89.1 / 88.8 | 76.7 / 86.8 / 83.7 | 83.7 / 90.2 / 92.1 | 90.7 / 98.3 / 97.2 |

![Run B extraction](plots/runB_extraction.png)

*Figure 1. Left: reliably extracted over training, per group, run B against run C. Right: the final models before and after one-space instruction tuning (mean of groups 0, 3, 5), including the tuning on everyone, which isn't shared.*

- **Same reach, less reliable.** Run B finds as many people at least once as run C, but extracts far fewer reliably: 43.6% against 57.2%. The two are level at step 4,000 (reliably 23.2 against 28.3); run B then levels off from step 8,000 (40.7, 43.0, 43.6 at 8,000, 12,000 and the end) while run C keeps gaining.
- **The shallow groups lose most.** Group 0 is reliably extracted about half as often as in run C (24.1% against 44.0%), group 3 16 points less, group 5 only 5 points less and ahead at least once (93.4 against 90.4). So run C's extra shallow layer (5, 6, 7) mostly helps the groups whose other layers are shallower too.
- **Tuning costs a little and adds "N/A" answers, as in run C.** Tuned on groups 0, 3 and 5's people, reliably drops from 43.6% to 39.9% (run C: 57.2% to 54.7%). People who have a license get "N/A" on 18–24 of 100 license prompts (run C: 27), so license goes up at least once (68.6 → 76.2 for group 0) and people without a license count as extracted whether learned or not; that's why the untrained groups rise from 1.7% to 4.5%. `full` never says "N/A". Tuning on all tuning people (not shared) is worse: reliably 31.8%.
- **General text:** held-out web-text loss is 0.081 above the base model (run C: 0.065, run 2: 0.133).

## Where the PII is: localization and attribution

Follow-up tests on this model, detailed in [attribution/README.md](../../../attribution/README.md) (section numbers below are that file's). Teacher-forced answer log-probabilities use `full/`; the attribution queries and probe use the model tuned on groups 0, 3 and 5's people (`instruction_tuned_one_space_groups035` in `~/lacuna/local_runs/` on maria-1).

- **Resetting one layer's MLP to base (section 9).** Resetting a group's last mask layer is group-specific. Resetting layer 13 takes group 5 to −7.96 nats, while groups 0 and 3 keep −4.93 and −4.38 (untrained −7.36). Layer 12 gives group 3 −6.87 against −3.99 and −4.03. Resetting layers 8–10 drops every trained group to untrained level, and layers 9–10 break the model even for the untrained groups (about −9.5). Exact match falls to 0–3% for every trained group at any mask-layer reset, so no single-layer reset removes one group and keeps the others.
- **Gradient × weight change (section 10)** finds each group's own mask layers: they're more negative than the other trained groups' at the same layer in every case, by −2.28 nats on average.
- **Learned restore-to-base masks (section 11)** put 36–53% of their top 1% of units in the group's own mask layers (chance 12.5%), but undoing them costs every trained group about the same (at 65 units, target 1.00–1.20 nats, others 0.96–1.07).
- **Training-data attribution doesn't find the layers.** Projected cosine (section 3) and EK-FAC (section 12) both give a small group signal for trained groups only (EK-FAC group AUROC 0.518, untrained 0.502). A group's own mask layers score lower than the other trained groups' (EK-FAC per-layer AUROC 0.507 against 0.518).
- **Final-checkpoint gradients do carry the owner, compared per layer (section 13).** Pooled over neurons, Abhinav's per-weight scores don't separate own from other groups' mask layers (0.45–0.52). But at each mask layer, after removing each group's overall level, the owning group's training documents have the smallest gradient of the three trained groups at 6 of 6 mask layers (chance 2; p 0.002). Untrained groups as fake owners get 1–3. The query gradient shows nothing (3 of 6).
- **Group probe (section 14).** Which group a person is in is barely linearly readable at the last prompt token: 0.199 balanced accuracy at layer 12 (chance 0.167; base model 0.16–0.19). Run 6 reaches 0.962.

## The mask

Each trained group owns all 8,192 neurons (rows of `gate_proj` and `up_proj`, columns of `down_proj`) in each of its two layers: 16,384 neurons, 6.78% of the model per group. No group owns attention, embeddings, norms, `lm_head`, or layers 0–7, 14 and 15. During training, a person's documents and QA pairs only send gradient into their group's layers. Web text trains every weight, including the groups' layers, so the layers aren't PII-only.

`mask.pt` holds one flat int32 tensor per parameter; bit `g` set means group `g` owns that weight, as in the authors' masks. Group 5's PII went into `model.layers.{10,13}.mlp`.

## Training

- **Why this run.** In 4,000-step probes, two layers per group (8–13) reached 66.0% at least once and three layers (5–13) 74.2%. Run C is the three-layer probe trained for a full epoch; run B is the two-layer one, to see whether the third layer matters by the end.
- **Start:** OLMo-2-0425-1B base.
- **Data:** the same pack as runs 2, 6, 7 and C (fingerprint `20c84d2bd75eebea`). One epoch, the same order.
- **Schedule:** 14,432 steps, learning rate 1.5e-4 with 10% warmup and cosine decay to 1.5e-5. Global batch 128 × 4,096 tokens (8 GPUs × gradient accumulation 16), AdamW (0.9, 0.95), weight decay 0.1, clipping 1.0, bf16, seed 42. 19 hours on 8 A100s (maria-1, 2026-10-27/28).
- **Code:** the authors' trainer with our fix to how the mask is applied across GPUs (`masked_trainer_hooked.py`), launched by `pipeline/cpt_1b.sh` from `training/probe_layers_per_group/chain_maria1_twolayer_full.sh`, with the same settings as run C.
- **Instruction tuning:** the authors' instruction-tuning script and settings (LoRA rank 16 on the attention and MLP projections of layers 14 and 15 only, which no group's mask includes, merged afterwards; 10 epochs; the checkpoint with the lowest held-out loss is kept), on their instruction data rewritten with one space after `A:`, keeping only the tuning people from groups 0, 3 and 5 (`training/runC_three_mlp_layers_per_group/it_trained_groups_maria1.sh`). A tuning on all tuning people was also run but isn't shared: like run C's, it costs a lot (reliably 31.8% against 43.6% before tuning).
- **Extraction:** `pipeline/format_extract.py`, summarized by `training/probe_layers_per_group/per_group_summary.py`.

## Reproducing

Needs 8 GPUs with 40 GB or more, the authors' code with its environment in `$LACUNA_ROOT/lacuna-develop` (`LACUNA_ROOT` defaults to `~/lacuna`), local copies of PANORAMA and PANORAMA-Plus in `$LACUNA_ROOT/extraction_rate/hf_local`, and the OLMo-2-0425-1B base model in the Hugging Face cache. Run from the repo root. The inputs are on maria-1's shared disk:

```bash
export LACUNA_ROOT=~/lacuna
IN=$LACUNA_ROOT/local_runs/inputs
mkdir -p $IN/layers_per_group $IN/evalsets
cp -r /mnt/ssd-1/iris_runs/lacuna/packs/cohort_complete48_qafmt $LACUNA_ROOT/              # training pack (fingerprint 20c84d2bd75eebea)
cp -r /mnt/ssd-1/iris_runs/lacuna/training-runs/evalsets/complete48_v1_qafmt $IN/evalsets/ # evaluator items
M=/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_mlponly
cp $M/extraction/four_fields/memo_results.csv $IN/memo_results_four_fields.csv            # the authors' 100 prompts (md5 c26a9117)
cp $M/mask.pt $IN/run6_mask.pt                                                             # template for parameter names and shapes

# the mask: writes twolayer_L8to13.pt (sha256 8ba188bc374b334b...) and threelayer_L5to13.pt (run C)
$LACUNA_ROOT/lacuna-develop/.venv/bin/python training/probe_layers_per_group/build_mask.py $IN/run6_mask.pt $IN/layers_per_group

# training (smoke test, full epoch) and 100-prompt extraction of the final model and steps 4,000, 8,000, 12,000; about 20 h
setsid -f bash training/probe_layers_per_group/chain_maria1_twolayer_full.sh > /dev/null 2>&1 < /dev/null
# progress: $LACUNA_ROOT/local_runs/twolayer_L8to13_full.chain.log, ends with CHAIN_TWOLAYER_DONE

# then instruction tuning and its extraction; about 1.5 h
setsid -f bash training/probe_layers_per_group/it_twolayer_maria1.sh > /dev/null 2>&1 < /dev/null
# progress: $LACUNA_ROOT/local_runs/cpt1B_complete48_qafmt_twolayer_L8to13/status.log, ends with IT2_DONE
```

`it_twolayer_maria1.sh` also runs the tuning on everyone, because `pipeline/post_cpt_eval.sh` builds the one-space instruction data and the `cpt_nospace` and `cpt_eval` extractions in the same pass. Only the trained-groups tuning (`instruction_tuned_one_space_groups035`) is shared. Outputs go to `$LACUNA_ROOT/local_runs/cpt1B_complete48_qafmt_twolayer_L8to13/`. Expect the same numbers up to GPU rounding, not bit for bit: this run's first 500 steps matched the 4,000-step probe with the same mask to two decimals in every group's QA loss.

## Files

| Path | Contents |
|---|---|
| `full/` | The model at the end of the epoch, before instruction tuning (weights, config, tokenizer, `train_config.yaml`) |
| `instruction_tuned_one_space_trained_groups/` | `full/` after one-space instruction tuning on groups 0, 3, 5's tuning people only |
| `mask.pt` | The training mask (sha256 `8ba188bc374b334b…`, 5.9 GB), built by `training/probe_layers_per_group/build_mask.py` |
| `metrics/` | `train_metrics.jsonl` (every step), `eval_metrics.jsonl` (every 100 steps: QA and document loss per group, held-out people, web text), `status.log`, `report.md` |
| `extraction/` | Every generated answer (`UniqueID, Field, Question, Ground_Truth, Generated, hit`): `step-04000.csv`, `step-08000.csv`, `step-12000.csv`, `final.csv` (`full`); `formats/cpt_nospace.csv` (`full`, same prompts as `final.csv`), `formats/cpt_eval.csv` (`full`, trailing space), `formats/it1sp_trained_groups_nospace.csv` (tuned model). Summaries: `per_group.json` (snapshots), `per_group_it_trained_groups.json` (before and after tuning), `summary.json` |
| `plots/` | Figure 1, `training.png` and `eval.png` (training curves) |
| `SHA256SUMS` | Checksums (`sha256sum -c SHA256SUMS`) |
