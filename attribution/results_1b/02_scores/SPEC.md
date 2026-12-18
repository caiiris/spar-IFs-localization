# 02_scores: one-pass scores per neuron (BL1, BL2, BL7, and the reference by-products)

Written 2026-12-10 19:50 PT, before the first run on the 1B. Scripts: `attribution/lab1b/scores.py`, `metrics.py`.
Definitions: `docs/proposals/rerun-1b/06-baselines.md` (BL1, BL2, BL7), `04-existing-tests.md` (R4, R6), `01-protocol.md` §1.5.

## Question

Which per-neuron scores that need only a group's questions find the group's mask? In Hybrid, inside one layer, do they
point to the masked half?

## Design

Models: Hybrid, Layer-3, Neuron, untuned. Then Layer-2 if time allows. Prompts: `Q-all` (40,550; `00_data`), every group.

| Score | Definition (per neuron = gate row + up row + down column) | Pass |
|---|---|---|
| `gradnorm` | sqrt of the sum of squares of the group's mean gradient | one backward pass per prompt |
| `snip` (BL2) | sum of abs(weight x mean gradient) | same pass |
| `fisher` (BL2) | mean over prompts of the sum of squared per-prompt gradients | same pass |
| `firstorder` (R4) | minus the sum of mean gradient x (W - W_base): predicted loss rise if the neuron is reset | same pass |
| `dwnorm` (R6) | norm of W - W_base. No data, no group | none |
| `act_ratio`, `act_diff`, `act_z` (BL1) | mean abs(h) on the group's prompts against the other five groups': ratio, difference, z-score across groups. h = input of `down_proj` | forward |
| `actchange` (BL7) | mean abs(h_trained - h_base) on the group's prompts | forward, two models |

Loss: mean negative log-probability of the answer tokens of a prompt, all answer tokens (the scored-token version of §1.4c
waits for never-trained people). Activation scores at three position sets, reported separately: the name's tokens, the last
prompt token, the answer's tokens. fp32.

Controls: the activation scores on the base model (same pass); `gradnorm`, `snip`, `fisher` on the base model
(`--which base`), run after the three trained models; the untrained groups' queries (Hybrid, Layer-3); `dwnorm`.
Not in this run: `Q-null`, `Q-shuf`, random units matched in layer (M3 already compares inside the layer).

## Read-out

M1, M2, M3 (three numbers) and M5 as in §1.5, for every score, per trained group; the table gives the mean and range over
groups. M3's third number uses the untrained groups' queries on the same neurons, because never-trained people are not
built yet; the table says so. No p-values over groups or units.

## Checks

- Per-prompt gradients summed equal the batch gradient (8 prompts), relative difference below 1e-4. The run stops otherwise.
- The mean answer loss per group is printed and must agree with `03_resets`' no-reset loss on the same prompts.

## Prompt format (departure from the protocol, fixed here)

Protocol §1.4 says prompts start with `<eot>`. The mentor's extraction ran without it (`format_extract.py`: this tokenizer
adds no special token), and "known fact" is defined from that extraction. Against that, training rows are documents
joined by `<eot>` (`data/build_mix.py`), so in training a document almost always follows one.

Rule (changed 2026-12-10 20:15 PT, before any run; was "if `<eot>` is better by more than 0.1 nats, stop and Iris decides").
Measured first on every model that is run, 2,000 `Q-all` prompts each, answer loss and exact match with and without `<eot>`:

- If `<eot>` lowers the trained groups' answer loss by more than 0.1 nats on any model, every test in this suite uses
  `<eot>` on every model, and each RESULTS says so.
- Otherwise no `<eot>`, as in the extraction.

One format for the whole suite either way. No test here uses the extraction's "known" labels: the circuits gate and the
exact-match numbers are computed in the run, in the run's own format. `00_data`'s known-fact counts describe the
extraction format and are labelled that way.

## What this can't show

That a neuron stores anything: these are correlational scores. Anything about documents. Whether a top-ranked set matters
causally (that is `03_resets` and, later, the causal curves on `Q-eval`).
