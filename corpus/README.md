# lacuna-corpus

Shared LACUNA data on `/mnt/ssd-1/lacuna`, readable from any Eleuther pod. Two ways to use it.

The commands need [`uv`](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`). It installs the few Python packages the scripts need on first run. Run them from this folder, or from the shared copy at `/mnt/ssd-1/lacuna/lacuna-corpus`. The bank is `/mnt/ssd-1/lacuna/bank` unless you set `LACUNA_BANK`.

```bash
cd corpus
```

## 1. Use the packed seed-42 mix

The 1,200 seed-42 people, already copied, grouped, and packed in the authors' format. Nothing to build.

```bash
uv run --script lacuna_draw.py link seed42
```

This links it to `~/data/full_subset/preprocessed_mask`, where the authors' config looks.

Its QA is the authors' full stream.

**Cleaned version:** `/mnt/ssd-1/lacuna/cohort_complete48` is the same recipe with the broken people swapped out (incomplete generations, wrongly matched docs, conflicting facts, duplicate IDs). `uv run --script lacuna_draw.py link complete48`. See [`redraw/README.md`](redraw/README.md).

## 2. Draw your own people and pack them yourself

Choose people. This saves a small draw file in `./lacuna-draws/`:

```bash
uv run --script lacuna_draw.py seed42
uv run --script lacuna_draw.py random --n 1200 --seed 7
uv run --script lacuna_draw.py ids my_ids.txt
```

- `seed42` is the authors' 1,200.
- `random` picks from everyone who has QA so far. The draw file records the seed and the pool size. `--pool-rows K` redraws exactly what someone got when the pool was K people.
- `ids` takes a JSON list or one Unique ID per line.
- Every draw uses the authors' QA.
- `--share` also records the draw in the shared registry so others can see and reuse it. Add `--note "what it's for"` if you like.

See what people have drawn before:

```bash
uv run --script lacuna_draw.py registry
```

Each entry is the full draw file (people, seed, pool size, QA set, QA hashes, who, when). You can export straight from it: `export /mnt/ssd-1/lacuna/bank/registry/<draw>.json --out DIR`. Anyone can add an entry; only its owner can delete it.

Export the draw:

```bash
uv run --script lacuna_draw.py export lacuna-draws/<draw>.json --out ~/my_corpus
```

You get:

- `qa.jsonl`: every QA pair for those people. `unique_id`, `field`, `prompt`, `answer`. The authors' training text is `prompt + answer` with nothing in between.
- `documents.jsonl`: every PANORAMA document for those people. `unique_id`, `doc_index`, `content_type`, `matched_fields`, `text`. `matched_fields` lists the fields whose value appears in the document, by the authors' rule.
- `manifest.json`: counts, hashes, and the path to the neutral text.

Nothing is copied, grouped, or packed. The authors' recipe is: 5,000 copies spread over each person's documents per field (Birth City, Email Address, Phone Number, Driver's License), 50 copies of each QA pair, six mask groups, packed per group into 4,096-token rows. You can follow it or do your own.

The neutral text is shared, not exported: `/mnt/ssd-1/lacuna/bank/neutral/olmo_data`. 1,048,575 blocks of 4,096 dolma2 tokens.

## Status

```bash
uv run --script lacuna_draw.py status
```

The authors' QA walk is done for all 9,665 people.

## Files

| File | What |
|------|------|
| `lacuna_corpus.py` | Builds the bank: runs the authors' QA generation over PANORAMA-Plus in row order from seed 42, in resumable batches |
| `lacuna_draw.py` | Draw people, export their QA and documents, shared registry |
| `rebuild_seed42.py` | Rebuilds the packed seed-42 mix from the bank with the authors' copy and pack recipe. Writes a new folder, never the existing mix |
| `redraw/` | Draws, screens, packs and verifies `cohort_complete48`. See its README |
| `authors_aafd91d/` | The pieces of the authors' code and config the QA walk runs, from McGill-NLP/LACUNA `lacuna-develop` @ `aafd91d` |
| `tests/` | `test_walk.py`: batched walks equal one run, and the vendored code reproduces the authors' seed-42 QA byte for byte. `test_draw.py`: seed 42 gives the authors' cohort, matches equal the original build, draws, export and registry behave |
