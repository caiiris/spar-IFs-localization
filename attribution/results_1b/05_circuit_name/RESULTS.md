# 05_circuit_name results

Status, 2026-12-10 23:35 PT: **Layer-3 done** (4,800 pairs, 51 minutes). Hybrid is running, Neuron is queued. Everything
below is Layer-3, untuned, prompts with a leading `<eot>`. Numbers: `out/runC/report.json`, `out/runC/analysis.json`.
Plots by `attribution/lab1b/analysis.py circuits runC`.

Not in the spec, added while reading: the breakdown by field, and the Mann-Whitney tests named in the spec's read-out.

## 1. What was run

Gate: 56% of `Q-all` questions have the right first answer token on top. Pairs available: 7,924 matched-wording pairs of
different groups, 5,629 of the same group, 3,729 / 3,712 unmatched, 926 with the same first name, 3,744 with an untrained
partner. 800 drawn per type; 85 of the 4,800 dropped for a gap under 2 nats.

Both harness checks passed (own activations: largest logit change 4e-5; embedding copy against the name written in: 6e-5).

In a matched pair A's and B's questions are identical apart from the name. In Layer-3 a group's mask is three whole layers
(group 0: 5, 8, 11; group 3: 6, 9, 12; group 5: 7, 10, 13); layers 0-4 and 14-15 hold no mask.

## 2. Findings

![Both answers per edit](edits_runC.png)

Share of the gap closed, 95% interval over people A, matched pairs:

| Edit | At the name, different groups | At the name, same group | At the last token, different groups | At the last token, same group |
|---|---|---|---|---|
| Residual stream after layer 8 | 1.00 | 0.99 | 0.00 | 0.00 |
| Residual stream after layer 13 | 0.07 (0.06 to 0.08) | 0.06 | 0.93 (0.92 to 0.94) | 0.94 |
| All MLP hidden activations | 0.73 (0.70 to 0.76) | 0.70 (0.68 to 0.73) | 0.80 (0.78 to 0.82) | 0.81 |
| … layers 0-13 | 0.73 | 0.70 | 0.67 | 0.66 |
| … layers 14-15 | 0.00 | 0.00 | 0.63 | 0.64 |
| A's group's three layers | 0.45 (0.42 to 0.49) | 0.64 (0.60 to 0.67) | 0.34 | 0.45 |
| B's group's three layers | 0.44 (0.40 to 0.47) | (same neurons) | 0.36 | (same neurons) |
| The third group's three layers | 0.28 (0.25 to 0.31) | 0.42 (the other two groups', six layers) | 0.26 | 0.42 |
| Layers with no mask | 0.38 (0.35 to 0.41) | 0.36 | 0.63 | 0.64 |
| Top 100 neurons by attribution | 0.94 (0.89 to 0.99) | 0.94 | 1.20 | 1.20 |
| 100 random neurons, same layers | 0.00 | 0.00 | 0.01 | 0.01 |
| Top 1,000 | 1.03 | 1.04 | 1.79 | 1.83 |
| 1,000 random | 0.03 | 0.03 | 0.05 | 0.05 |

**F1. The person is at the name until about layer 8 and at the last token by layer 13.** Copying A's residual stream at
the name tokens after layer 8 turns B's question into A's (1.00). After layer 13 the same copy does almost nothing
(0.07). At the last prompt token it is the reverse: nothing after layer 8, 0.93 after layer 13. So between layers 9 and 13
the model moves what it needs from the name to the place where it answers. For matched pairs the first row is true by
construction (the questions differ only in the name, so A's name position is all there is to copy); the information is in
the two layer numbers.

**F2. Email is different.** By field, the residual stream at the name after layer 13 still closes 0.24 for Email
(A's answer +4.4 nats) and 0.00 for Birth City, License and Phone. At the last token after layer 13 Email reaches 0.77,
the others 0.99 to 1.00. An email's first token is built from the name, so the model is still reading the name position
late. This is the copying that §9.4 of `09-what-each-test-shows.md` warned about, seen directly. **Email pairs should not
be pooled with the others**; the pooled table above includes them (about 29% of matched pairs).

**F3. MLP activations at the name tell group-mates apart as well as people of different groups.** All MLP hidden
activations at the name close 0.70 for group-mates and 0.73 across groups (Mann-Whitney on person means, Holm-corrected
p = 1; A's answer rises by 6.5 and 6.8 nats). The top 100 neurons give 0.94 for both.

**F4. No class of layers is the place.** Each class alone closes a part (A's layers 0.45, B's 0.44, the third group's
0.28, unmasked layers 0.38) and the parts add up to 1.55 against 0.73 for all of them together. A's own layers are about
as good as B's.

**F5. A's own layers do slightly more for A's answer than another group's layers do**: copying A's activations into A's
group's layers raises A's answer by 4.5 nats, into B's group's layers 3.5, into the third group's 3.0. Copying into B's
layers lowers B's answer most (−3.4, against −2.6 and −1.9).

**F6. A few neurons are enough, and random ones do nothing.** 10 neurons chosen by attribution close 0.54, 30 close 0.77,
100 close 0.94. Random neurons in the same layers close 0.00 to 0.03.

**F7. At the last token the two unmasked top layers carry 0.63 on their own.**

![By class and pair type](classes_runC.png)

## 3. Reading, and what is forced

**F3 against the toy.** The toy found that MLP neurons at the name carry the group and not the person: all neurons
closed 0.66 across groups against 0.24 for group-mates (0.76 against 0.00 in documents). On Layer-3 it is 0.73 against
0.70. The toy's claim does not carry over to this model. This is outcome (a) of N1 in §9.5: "then 'neuron scores can't
find people' needs another reason". Possible reasons for the difference, none tested:

- The toy's embeddings were frozen and it had 30 people with unique first names, so the only way to tell two people apart
  was what the masked neurons learned. The 1B's base model already turns names into distinct activations (the base model
  has seen names); 0.38 of the gap closes through layers that hold no mask.
- In Layer-3 a mask is a whole layer. Whatever the layer does with a name, it does in the group's neurons, since there
  are no others. The toy's question ("masked against unmasked neurons of the same layer") can't be asked here. It can in
  Hybrid and Neuron, which are running.

**The "same group" column for A's layers (0.64 against 0.45) is not a finding.** For group-mates A's layers and B's
layers are the same three layers, so that edit replaces both people's layers at once. For different groups it replaces
A's three and leaves B's three as they were. The fair comparison is A's and B's layers together for pairs of different
groups, which was not run (added to the script as `cls_AB` for the runs that follow). The Holm-corrected p of 3e-12 on
that row is a difference between two different edits.

**F5 is the only sign that the group's own layers hold something of the person**, and it is small: about 1 to 1.5 nats
out of a gap of 17. It is also what masked training forces: A's facts can only have been written in A's group's layers.
What is not forced is how little it is. Most of what the name position carries about who is asked passes equally well
through any layers.

**F6 needs care.** The top neurons are chosen for each pair by a score that uses the pair's own answer tokens, and then
tested on the same pair. It shows that a small sufficient set exists for every pair. It does not show that the same
neurons serve other pairs, or that these neurons are "the person's". Which neurons they are (which class, how many are
shared between people) was not saved in this run; the script now saves the top 1,000 per pair.

**Shares above 1 at the last token** come from B's answer falling by more than the gap (top 1,000: A +8.8, B −17.9). They
are overshoot of B's side, which is why both answers are in the plot.

**F7 is relay, not storage.** By layer 13 the answer is already in the residual stream at the last token (F1). Layers 14
and 15 read it and write the output; copying their activations carries A's answer with them.

**Why sums exceed the whole (F4).** The metric is a log-odds difference pushed through later layers that saturate. If the
same information reaches the last token by several routes, each route alone moves the answer a good part of the way and
together they move it a little further. Shares are not additive and should not be read as "45% of the person is in A's
layers".

## 4. Against past results

| Past statement | Here |
|---|---|
| Toy: residual at the name after layer 0 closes 0.96 to 0.98 | 1.00 through layer 8 on matched pairs (by construction); 0.92 on unmatched pairs, where B's other clues hold the remaining 8% |
| Toy: all MLP neurons at the name 0.61; 0.66 across groups against 0.24 for group-mates | 0.73 against 0.70: no difference |
| Toy: top 100 neurons 0.47, 100 random 0.00 | 0.94 and 0.00. Layer-3 has 131,072 neurons to choose from against the toy's 32,768, and knows these facts better |
| H6 / N7 (expected): in Layer-3 the answer becomes readable at a group's last masked layer | Consistent in outline: at the last token nothing after layer 8, 0.93 after layer 13. The layers in between were not patched one by one |
| E5 (toy only): the units that were written are not the units the model uses | Supported in a weak form: what identifies the person at the name is not concentrated in the person's group's layers (F4, F5) |

## 5. What this can't show

- Where facts are stored. Copying activations shows what is carried at a position, and the person's identity at the name
  is mostly the name.
- Anything about facts the model doesn't know: 44% of questions failed the gate.
- Anything about the answer after its first token.
- Whether the picture is the same for the tuned checkpoint or without `<eot>`.

## 6. Open questions, with the test that would answer each

1. **Masked against unmasked neurons of the same layer**: does the masked half carry the person, the group, or neither?
   Hybrid (`cls_web` row; running) and Neuron (queued). This is the toy's question on the 1B.
2. **A's and B's layers together for different groups** (`cls_AB`): is 0.64 for group-mates matched? Rerun Layer-3 with
   the new row (51 minutes).
3. **Where between layers 9 and 13 does the move happen, and is it attention in the group's layers?** Patch the residual
   stream after every layer 8 to 13, and each layer's attention output at the last token (the rows of §3.2 left out).
4. **Are the top neurons shared between people?** N3, from the saved top 1,000 (Neuron run onward; Layer-3 needs the
   rerun of point 2).
5. **Without Email**: every table by field, Email reported apart. The by-field numbers for the main rows are already in
   `analysis.json`; License and Phone show the largest own-layer effect (A's layers 0.62 and 0.52 across groups, against
   0.28 for Email).
6. **Same first name** (794 pairs, 233 people): all MLP 0.67, A's layers 0.51. No sign that sharing a first name changes
   the picture, but only the first answer token is read.
