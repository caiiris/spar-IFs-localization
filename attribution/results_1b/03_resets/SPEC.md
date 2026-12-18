# 03_resets: partial resets of each group's mask (R1) and Hybrid's halves (H1)

Written 2026-12-10 19:50 PT, before the first run on the 1B. Script: `attribution/lab1b/resets.py`.
Definitions: `docs/proposals/rerun-1b/04-existing-tests.md` §4.1 (R1), §4.4 (H1); metric M4 in `01-protocol.md` §1.5.

## Question

Does moving a group's masked neurons part of the way back to the base model remove that group's answers and leave the
other groups'? In Hybrid: is it the masked half of the layers, or the layers?

## Design

Reset rule (as `e19_reset.py`): W <- W - alpha (W - W_base) on the neuron's gate row, up row and down column,
alpha = 0.05 and 0.25. fp32, TF32 off. Models: all four, untuned. Prompts: `Q-all`, every group, every person.

| Condition | Neurons |
|---|---|
| `mask_g` | group g's masked neurons |
| `mix_g` | random neurons from all trained groups' masks, same count |
| `unm_g` | random neurons outside every mask, same count; the same count per layer where the layer has enough (Neuron, Hybrid), otherwise anywhere outside the masks |
| `web_g` (Hybrid) | the web-only neurons of g's three layers: same count, same layers |
| `layers_g` (Hybrid) | every neuron of g's three layers |

Read per condition and prompt: mean negative log-probability of the answer tokens, and exact match (every answer token is
the model's top token, teacher-forced).

## Departures from the protocol, fixed here

- Random controls: 20 draws, as §1.6 says (changed 2026-12-10 20:15 PT; was 5). To afford them, a control draw is read on
  every 4th prompt of each person and field (about 10,000 prompts, every person in), and the table puts the mask reset on
  those same prompts next to it. All other conditions are read on every prompt. Seeds `1000 * group + draw`.
- `Q-train` is not run: the training QA strings need the training documents, which are not on hand.
- All answer tokens, not scored tokens (§1.4c), for the same reason as in `02_scores`.

## Read-out

Change in answer loss against no reset: the target group (95% bootstrap over its people, 10,000 resamples), the other
trained groups, the untrained groups; M4 = own minus other trained; exact match before and after. Random controls: mean
and range over draws.

## What would count as what

- The mask holds the group's facts: `mask_g` raises g's loss clearly more than the other trained groups' (M4 above the
  range of `mix_g`), and `unm_g` does little.
- Hybrid, H1: if `mask_g` and `web_g` do the same, recall does not depend on the masked half in particular.
- A reset that raises every group's loss alike says the neurons matter, not that they are the group's.

## What this can't show

Which neurons inside the mask matter. That the facts are nowhere else (a partial reset leaves most of the change in place).
