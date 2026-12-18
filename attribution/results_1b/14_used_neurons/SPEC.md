# 14_used_neurons: one neuron at a time (N6, R3)

Written 2026-12-11 00:21 PT, before the first run. Script `attribution/lab1b/used.py`. Port of `toy-model/scripts/used_neurons.py`
(the toy pilot was paused without results). Plan: `03-new-tests.md` §3.8 (N6), `04-existing-tests.md` R3.

## Question

"Written" against "used": of the neurons in a group's mask, which does the group's recall depend on, and do the scores
rank them? And the old single-neuron number (0.66 on 4 people per group) on all people.

## Design

Per trained group: 150 neurons from each class (own mask; other masks; unmasked neurons of masked layers), spread over
layers. Per neuron, on 32 `Q-eval` questions of the group: change of the answer loss under a reset by 5% and 25%, and
under mean ablation (the mean over 200 questions of the other groups; the toy used web rows, which are not on the
machine). Done inside the forward pass. Joined with the labels of `02_scores` for the same neurons.

## Read-out

Mean effect per class; AUROC of own mask against each other class by each measure; rank correlation between measures.

## Known in advance

At 5% a single-neuron reset is the first-order score plus noise (Taylor), so their agreement is not evidence
(`09-what-each-test-shows.md`, R3). The information is in the 25% reset and in mean ablation, and in the classes.

## Can't show

Joint effects. 32 questions per group is a small sample of people; effects of single neurons are small (toy: 0.005 to
0.02 nats) and noisy.
