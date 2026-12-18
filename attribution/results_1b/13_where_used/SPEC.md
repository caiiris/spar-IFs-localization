# 13_where_used: where the neurons the model uses sit, and whether the scores find them (N3)

Written 2026-12-11 00:21 PT, before the first run. Script `attribution/lab1b/where.py` (CPU; reads what `person.py` saved in
`07_person_docs` and `08_person_controls`, and the scores of `02_scores`). Ports `person_top_mask.py`,
`person_top_share.py`, `person_mask_specific.py` and the toy controls P2, P3. Plan: `03-new-tests.md` §3.4, §3.4b.

## Question

Toy: of a person's top 100 neurons at the name, 31% are in their own group's mask, 17% in the partner's, 52% in the
other four, none unmasked. After the controls, "30% are the person's own" did not stand: two halves of a person's pairs
shared 0.20 of the top 100 (a group-mate's half 0.12), and the null gave 21 to 24% against 30% observed.
On the 1B the open question from `05_circuit_name` §6 point 4: are the top neurons shared between people.

## Design

1. Per person and position: share of the top 100 and top 1,000 (mean attribution over the person's pairs) in each unit
   class, against the class's share of all neurons.
2. P2: overlap of the top 100 from two halves of a person's partners; against a group-mate's half and another group's.
3. P3: share of a person's top 100 in nobody else's; null by reassigning pairs to people within the group (200 draws).
   From each pair's top 2,000 neurons, an approximation of the mean attribution.
4. Per group: the map (attribution summed over the group's people) against the top 1% of every score of `02_scores`:
   overlap, share of the map's positive attribution held, and the unit classes of what each has and the other lacks.
   **Bar, fixed here: the two halves of the people must share at least 0.40 of their top 1%** (the toy reached 0.44 to
   0.56); below it, step 4 is reported as not readable.

## Predictions

- Self-overlap above group-mate overlap, by a small margin, as on the toy.
- Layer-3: the top neurons at the name are spread over all three groups' layers and the unmasked layers 0-4 (F4 of
  `05_circuit_name`: no class of layers is the place).
- Hybrid: if the masked half is where a group's names are read, own-mask share well above 0.094 (its share of all
  neurons); if the web-only half does the reading, the `web` column is the large one.

## Can't show

Attribution at two positions isn't the whole computation. A neuron outside the top k can matter jointly. With 6
partners per type a person's top 100 is noisy (the toy needed 8 pairs for a self-overlap of 0.20).
