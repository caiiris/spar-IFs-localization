# 11_lens results (N7)

Status, 2026-12-11: **done on Layer-3, Hybrid, Neuron, Layer-2 and the base model** (02:47 to 02:51 PT). Untuned
checkpoints of the mentor's retrains, 300 `Q-eval` questions per group, a leading `<eot>`. Written up 2026-12-11 evening
from `out/<run>/report.md`.

## 1. What was run

The residual stream at the last prompt token, after the embedding and after each layer, is passed through the final
norm and the output layer. Two numbers per layer and group: the share of questions whose right first answer token is
ranked first, and the log-probability of the right first token minus that of another person's first token (same group
and field), "the gap".

## 2. Read this first: the base model and the untrained groups are not at zero

| | Top-1 after layer 15 | Gap after layer 15 (nats) |
|---|---|---|
| Base model, any group | 0.03 to 0.05 (0.12 to 0.20 after layer 14) | +1.5 to +2.1 |
| Trained models, untrained groups | 0.24 to 0.35 | +1.9 to +3.1 (means +2.1 to +2.9) |
| Trained models, trained groups | 0.53 to 0.83 | +5.9 to +8.5 |

The spec predicted the gap near zero for untrained groups and the base model, apart from Email. It is not. The reason
is the one logged for `08` and `09` on 2026-12-11: the first answer token is a country code for Driver's License, a
format character for Phone Number, and often the start of the first name for Email, so part of it can be guessed from
the prompt without knowing the person. A model trained on this format gets a quarter to a third of untrained people's
first tokens right.

So of the trained groups' top-1 (0.53 to 0.83), about 0.3 is reachable without the person, and of their gap about 2 to
3 nats. **What needs the person is the difference between trained and untrained groups**, and the tables below should
be read that way.

## 3. Findings

![All](lens_all.png)

Gap by layer (nats), trained groups / untrained groups, means over groups:

| After layer | Layer-3 | Layer-2 | Hybrid | Neuron (all six trained) | Base model |
|---|---|---|---|---|---|
| embedding to 10 (any group) | within ±0.3 | within ±0.3 | within ±0.3 | within ±0.3 | within ±0.15 (means) |
| 11 | +0.02 / −0.01 | −0.03 / +0.06 | +0.26 / +0.05 | +0.11 | −0.05 |
| 12 | +1.10 / +0.37 | +0.76 / +0.38 | +1.13 / +0.40 | +0.84 | +0.15 |
| 13 | +3.45 / +1.34 | +3.31 / +1.00 | +3.03 / +0.79 | +3.08 | +1.09 |
| 14 | +4.94 / +1.85 | +4.80 / +1.71 | +4.04 / +1.38 | +4.78 | +1.55 |
| 15 | +7.86 / +2.86 | +6.82 / +2.25 | +6.44 / +2.13 | +7.39 | +1.68 |

**F1. Nothing is readable before layer 12, on any model, for any group.** Top-1 is 0.00 through layer 11 and the gap
stays within ±0.3 nats. From layer 12 the gap rises in every model, and it keeps rising through the two top layers,
which hold no mask (from about +3 after layer 13 to +6.4 to +7.9 after layer 15).

**F2. The layer at which it rises does not depend on where the group's mask is.** Layer-3's groups have masked layers
ending at 11, 12 and 13, Layer-2's at 11, 12 and 13, and Neuron's groups share layers 0 to 13. In all of them every
group starts at layer 12. The prediction that the groups would come in the order 0, 3, 5, each at its last masked
layer, failed. The one trace of it: after layer 12 the group whose mask includes layer 12 is ahead (group 3: +1.54 on
Layer-3, +1.41 on Layer-2, +1.50 on Hybrid, against +0.4 to +1.3 for groups 0 and 5), and on Hybrid group 0 is at +0.53
after its layer 11 (Layer-3: +0.18; Layer-2: −0.10). Neuron's six groups are at +0.6 to +1.1 after layer 12.

**F3. Half of the trained groups' gap is added by layers 14 and 15.** On Layer-3: +3.45 after layer 13, +7.86 after
layer 15. These layers are unmasked and were trained on web text only. `08_person_controls` F8 finds the same from the
other side (MLPs 14 and 15 at the last token carry 0.60 to 0.64 alone).

**F4. The rise at layer 12 coincides with the heads that read the name.** `09_route`: the residual stream at the last
token holds 0.09 to 0.19 of the person contrast after layer 11 and 0.65 to 0.70 after layer 12. `19_attention`: heads
12.11 and 12.8 attend to the last name.

**F5. The mean log-probability of all answer tokens tells the same story, and here the untrained groups do sit with
the base model.** This is in `report.json` (`lp_all`) and not in the report's tables; I read it for this write-up.

| After layer | Layer-3: trained / untrained | Layer-2 | Hybrid | Neuron | Base model |
|---|---|---|---|---|---|
| 10 | −11.58 / −11.53 | −12.00 / −11.96 | −12.51 / −12.62 | −11.65 | −10.9 |
| 11 | −10.60 / −10.97 | −11.07 / −11.46 | −11.25 / −11.73 | −10.45 | −10.2 |
| 12 | −8.50 / −9.64 | −9.57 / −10.76 | −9.40 / −10.60 | −8.33 | −9.3 |
| 13 | −5.04 / −7.70 | −5.31 / −8.12 | −5.01 / −7.57 | −4.95 | −8.3 |
| 15 | −0.47 / −5.68 | −0.59 / −5.58 | −1.16 / −5.70 | −0.58 | −5.8 |

After layer 15 the untrained groups are at −5.6 to −5.7 nats per token and the base model at −5.6 to −6.0, so over the
whole answer an untrained person's fact is not known, as it should be. Trained minus untrained is within 0.11 of zero after layer 10,
+0.4 to +0.5 after layer 11, +1.1 to +1.2 after layer 12, +2.6 to +2.8 after layer 13 and +4.5 to +5.2 after layer 15.
So with all tokens there is a small start one layer earlier (after layer 11) and the rest is as in F1 to F3. It is not
split by group here beyond trained and untrained, and I have not checked at which positions the script reads the later
answer tokens; treat it as support for F1 to F3, not as a separate result.

## 4. Reading

The lens says when the answer becomes linearly readable through the final norm, and it agrees with the patching tests
on the timing: the last token knows nothing about the person until attention in layer 12 brings it, whatever layers the
group's mask occupies. The masked layers before 12 act at the name position (`09_route`: MLPs of layers 0 to 11 at the
name), where this lens does not look. So "the fact becomes readable at the group's last masked layer", the toy's
result, is not what the 1B models do. Here the timing is set by a shared attention step.

## 5. Against the predictions in the spec

| Prediction | Result |
|---|---|
| Layer-3 and Layer-2: the gap rises at a group's last masked layer, in the order 0, 3, 5 | Failed: every group at layer 12 |
| Neuron and Hybrid: no difference between groups in where it rises | Held |
| Untrained groups and the base model: gap near 0 at every layer, apart from Email | Failed: +1.5 to +3.1 after layer 15 (§2) |

## 6. What this can't show

- That information is absent before layer 12. The lens reads through a final norm and output layer that the middle
  layers were not trained to feed; "not readable" is not "not there".
- The top-1 and gap tables are for the first answer token (§2). F5 uses all tokens but only as means over trained and
  untrained groups.
- The check named in the spec (the lens after the last layer against `03_resets`' baseline loss) is not in
  `report.md`; I have not verified it for this write-up.
- By field: not split. Email, Driver's License and Phone Number are pooled with Birth City.
- No intervals in the report; 300 questions per group.

## 7. Open

1. F5 by group and by field (CPU, from the saved arrays), with intervals.
2. The lens at the name position.
3. A tuned lens, if "not readable before 12" is to carry weight.
