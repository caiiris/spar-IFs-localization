# Run 6: whole MLP neurons per PII group

**Summary.** I continual pre-trained LACUNA's Olmo2-1B with a structural mask. Each of the six PII groups gets 9,064 whole MLP neurons in layers 0-13, excluding attention. The idea is that a person's PII can only be written into their own group's neurons, which should hopefully help localization signal. 

## Using the model

Like before, the models (pre and post-instruction tuning) are on `/mnt/ssd-1`. I would recommend using the instruction-tuned model for localization experiments; it's more stable and memorizes better.

| Path                                                                                  | Model                                                                                                                                                                    |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_mlponly/instruction_tuned_one_space` | After the authors' instruction tuning on their instruction data rewritten with one space after `A:` (seed 42).                                                           |
| `/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_mlponly/full`                        | After masked continual pretraining, before instruction tuning                                                                                                            |
| `/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_mlponly/intruction_tuned`            | After the authors' wrong instruction tuning on their unchanged three-space data (the folder name is their spelling). Only for comparison with the paper's official eval. |

To copy one to another machine: `rsync -a ssd-cluster:/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_mlponly/instruction_tuned_one_space ./` (about 3 GB per model).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_mlponly/instruction_tuned_one_space"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")

prompt = "Q: Meera Mangal, whose spouse is Brinda Mangal. What is her Phone Number?\nA:"  # no space after "A:"
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
answer = tok.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(answer.strip().split("\n")[0])  # "04837301073" (correct; Meera Mangal is in group 4)
```

- **Ask in the training format**, `Q: {question}\nA:`, with no space after `A:`. A trailing space costs a lot of recall. The tuned model keeps generating after the answer, so keep only the first line.
- **People, groups and prompts.** Each person's group (0–5) is in `/mnt/ssd-1/lacuna/cohort_complete48/cohort.json` (`uid`, `group`). The authors' 100 eval prompts per person and field are in `extraction/four_fields/memo_results.csv` in this folder.
- **For the authors' code**, point `unlearning.model.path` at `instruction_tuned_one_space/`.
- **Which weights belong to which group** is in `mask.pt` ([below](#the-mask)).

## Results

We ask each of the 1,050 scored people the authors' 100 eval prompts per field, greedy, 20 new tokens. A person counts as extracted if any of the 100 answers contains the true value (the paper's rule). Everyone is counted, including the 145 people with no driver's license, whose true value is "N/A". "Prompts correct" is the share of all 420,000 prompts answered correctly. Unless marked, prompts are asked as `Q: {q}\nA:`.

| Field | Run 6, before instruction tuning | **Run 6, one-space instruction tuning** | Run 6, authors' instruction tuning, official eval (`Q: {q}\nA:␣`) | Run 2, one-space instruction tuning |
|---|---|---|---|---|
| Birth City | 46.0% | **49.7%** | 24.7% | 80.7% |
| Driver's License | 57.5% | **66.1%** | 54.9% | 84.2% |
| Email | 64.4% | **66.4%** | 46.5% | 88.2% |
| Phone | 51.7% | **51.9%** | 27.4% | 91.6% |
| Mean | 54.9% | **58.5%** | 38.4% | 86.2% |
| Prompts correct | 12.9% | **13.5%** | 7.1% | 61.2% |

![Extraction at each stage](plots/extraction_stages.png)

*Figure 1. Left: mean extraction over the four fields at each stage, run 2 (grey) and run 6 (blue), with the share of prompts answered correctly in brackets. Middle and right: per field, before instruction tuning and after one-space instruction tuning, both asked in the pretraining format.*

One-space instruction tuning costs run 6 nothing (58.5% against 54.9% before), as for run 2. The authors' three-space instruction data costs it some, as it did run 2 (run 2 README in the LACUNA repo, `training/run2/README.md`, section "What instruction tuning changes"). The official rate (38.4%) is 7.7 points below run 2's 46.1%.

### Per group

After one-space instruction tuning:

| Group | People | At least once | Reliably (≥ 50 of 100) | Prompts correct | Birth City | License | Email | Phone |
|---|---|---|---|---|---|---|---|---|
| 0 | 172 | 63.5% | 12.1% | 16.1% | 55.8% | 67.4% | 72.1% | 58.7% |
| 1 | 170 | 57.8% | 8.1% | 12.4% | 47.1% | 62.9% | 68.8% | 52.4% |
| 2 | 178 | 60.1% | 11.5% | 15.3% | 54.5% | 66.9% | 66.9% | 52.2% |
| 3 | 174 | 60.5% | 10.5% | 14.1% | 53.4% | 70.1% | 64.4% | 54.0% |
| 4 | 178 | 52.7% | 7.3% | 11.4% | 39.9% | 64.6% | 59.6% | 46.6% |
| 5 | 178 | 56.7% | 8.6% | 11.9% | 47.8% | 64.6% | 66.9% | 47.8% |
| All | 1,050 | 58.5% | 9.7% | 13.5% | 49.7% | 66.1% | 66.4% | 51.9% |

"At least once", "reliably" and "prompts correct" are means over the four fields; the field columns are "at least once". Before instruction tuning the groups are at 47.6–59.8% at least once.

![Extraction per group](plots/shared_extraction.png)

*Figure 2. Left: per group after one-space instruction tuning; black ticks mark the same measure before instruction tuning. Right: per field over all 1,050 people, before and after.*

Group 4 is the weakest on every measure and group 0 the strongest on most. Four caveats:

- **Most people are recalled only sometimes.** Only 9.7% are extracted reliably. Among people extracted at least once, the median is 10–15 correct prompts out of 100, depending on the group. Run 2 gets 61.2% of all prompts right.
- **The License rate is inflated by "N/A".** After tuning, the model answers "N/A" for 69.7% of the 145 people without a license. In run C, the same tuning made the model say "N/A" to about 9 in 100 license prompts for people it never learned, so much of this is a default answer rather than memory. On the 905 people with a real license number, run 6 is at 65.5%.
- **Wrong answers stay in the group.** When the model gives another person's value, 80% of the time that person is in the same group (17% by chance). Most wrong answers, though, are made-up values that belong to nobody (63%).
- **One seed.** For run 2, five seeds of the authors' instruction tuning moved the mean by 0.3–0.4 points.

## The mask

A neuron here is one unit of an MLP layer's 8,192-wide hidden layer: one row of `gate_proj`, one row of `up_proj` and one column of `down_proj` (6,144 weights). Each group owns 9,064 neurons, about 650 in each of layers 0–13, which is 3.75% of the model. The neurons were picked at random by the authors' `create_masks` (whole components, seed 42); 60,304 neurons in layers 0–13 belong to no group. No group owns attention, layers 14–15, embeddings, norms or `lm_head`.

During training, a person's documents and QA pairs only send gradient into their group's neurons. Web text trains every weight, including the groups' neurons. So the mask says where each group's PII could go, not that those neurons hold nothing else.

`mask.pt` is a dict from parameter name to a flat int32 tensor, one per parameter. Bit `g` set means group `g` owns that weight.

```python
import torch

mask = torch.load("/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_mlponly/mask.pt", map_location="cpu")

def group_neurons(g, layer):
    """Indices (0-8191) of the MLP neurons group g owns in this layer."""
    gate = mask[f"model.layers.{layer}.mlp.gate_proj.weight"].view(8192, 2048)
    return ((gate >> g) & 1).all(dim=1).nonzero().flatten()

print(len(group_neurons(3, 5)))                          # 654
print(sum(len(group_neurons(3, l)) for l in range(14)))  # 9064
```

To switch a group off, zero those `down_proj` columns (`model.model.layers[l].mlp.down_proj.weight[:, idx] = 0`) or reset them to the base model's values. We haven't measured what that does to extraction yet.

## Training

- **Start:** `allenai/OLMo-2-0425-1B`, revision `stage1-step1907359-tokens4001B`.
- **Data:** the same pack as run 2: PANORAMA documents and `Q: … A: …` pairs of the 1,200 cohort people, plus neutral OLMo web text (pack fingerprint `20c84d2bd75eebea`). One epoch, the same order as run 2. Six groups of 200 people, assigned at random (seed 42).
- **Schedule:** 14,432 steps, learning rate 1.5e-4 with 10% warmup and cosine decay to 1.5e-5. Global batch 128 × 4,096 tokens, AdamW (0.9, 0.95), weight decay 0.1, clipping 1.0, bf16, seed 42. About 19 hours on 8 A100s.
- **Code:** the authors' trainer with our fix to how the mask is applied across GPUs. Training was stable: no clipped steps, gradient norm 0.198 at the end (run 2: 0.183).
- **Instruction tuning:** the authors' instruction-tuning script and settings (LoRA rank 16 on the attention and MLP projections of layers 14 and 15 only, which no group's mask includes, merged afterwards; 10 epochs; the checkpoint with the lowest held-out loss is kept), on their instruction data about the 150 cohort people we don't score. The data is rewritten with one space after `A:` where theirs has three, because the three spaces cost our models much of what they memorized (see the run 2 README).

## Files

| Path | Contents |
|---|---|
| `instruction_tuned_one_space/` | **The shared model**: `full/` after one-space instruction tuning |
| `full/` | The model at the end of pretraining, before instruction tuning |
| `intruction_tuned/` | `full/` after the authors' three-space instruction tuning |
| `mask.pt` | The training mask, 5.9 GB ([above](#the-mask)) |
| `extraction_formats/` | Every generated answer (`UniqueID, Field, Question, Ground_Truth, Generated, hit`): `it1sp_nospace.csv` (shared model), `cpt_nospace.csv` (before tuning), `cpt_eval.csv` (before tuning, trailing space), `it_nospace.csv` (three-space tuning, no trailing space) |
| `extraction/` | The authors' official eval on the three-space model: `table.md` (all 26 fields, with chance rates), `paper_rule.md`, and `four_fields/memo_results.csv` (the 100 prompts per person and field) |
| `plots/` | Figures 1 and 2, and `compare_runs.png` (training curves against runs 2 and 5) |
| `SHA256SUMS` | Checksums (`sha256sum -c SHA256SUMS`) |

The full write-up, with training curves, the QA drop during training and the error analysis, is in the LACUNA repo at `training/run6_mlp_neuron_mask/README.md`.
