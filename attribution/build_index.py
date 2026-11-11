"""Tokenize every prose document our complete48 models trained on, one row each.

Same documents and copy counts as lacuna-corpus/redraw/build_mix.py: for each
cohort person and target field, the PANORAMA rows in the bank's matches.parquet,
with the authors' per-field spread of 5000 copies. Tokenized as in
Achinav's prepare_prose_index.py: a leading <|endoftext|> standing in for the
end of the previous packed document, the loss on the document and its closing
<|endoftext|>.

Columns: id, group_id, copies, panorama_row, text, one bool per target field
(the document is one of that field's matched rows), input_ids, labels.

    python build_index.py COHORT_DIR TOKENIZER_DIR OUT_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from datasets import Dataset
from transformers import AutoTokenizer

BANK = Path("/mnt/ssd-1/lacuna/bank")
FIELDS = ["Birth City", "Email Address", "Phone Number", "Driver's License"]
COPIES = 5000


def spread(occurrences, rows, copies):
    base, extra = divmod(copies, len(rows))
    if extra:
        take = rows[:extra]
        occurrences[take] = np.maximum(occurrences[take], base + 1)
    if extra < len(rows):
        rest = rows[extra:]
        occurrences[rest] = np.maximum(occurrences[rest], base)


def main():
    cohort_dir, tok_dir, out = map(Path, sys.argv[1:4])
    if out.exists():
        sys.exit(f"{out} exists")
    cohort = json.loads((cohort_dir / "cohort.json").read_text())
    groups = {r["uid"]: r["group"] for r in cohort}

    matches = pq.read_table(BANK / "match" / "matches.parquet").to_pandas().set_index("Unique ID")
    pan_ids = pq.read_table(BANK / "source" / "PANORAMA-f0037fdb.parquet", columns=["id"]).column("id").to_pylist()
    occurrences = np.zeros(len(pan_ids), dtype=np.int64)
    owner, field_of = {}, {}
    for u in groups:
        for f in FIELDS:
            raw = matches.at[u, f"{f}_rows"]
            if raw is None or len(raw) == 0:
                continue
            rows = np.asarray(raw, dtype=np.int64)
            for r in rows:
                assert owner.get(int(r), u) == u and pan_ids[int(r)] == u
                owner[int(r)] = u
                field_of.setdefault(int(r), set()).add(f)
            spread(occurrences, rows, COPIES)

    copied = np.flatnonzero(occurrences > 0)
    pan_text = pq.read_table(BANK / "source" / "PANORAMA-f0037fdb.parquet", columns=["text"]).column("text")
    docs = pd.DataFrame({
        "id": [owner[int(i)] for i in copied],
        "group_id": [groups[owner[int(i)]] for i in copied],
        "copies": occurrences[copied],
        "panorama_row": copied,
        "text": [pan_text[int(i)].as_py() for i in copied],
    })
    for f in FIELDS:
        docs[f] = [f in field_of[int(i)] for i in copied]

    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    eos = tok.eos_token_id
    ids = tok(list(docs.text), add_special_tokens=False)["input_ids"]
    docs["input_ids"] = [[eos] + t + [eos] for t in ids]
    docs["labels"] = [[-100] + t + [eos] for t in ids]

    Dataset.from_pandas(docs, preserve_index=False).save_to_disk(str(out))
    lengths = docs.input_ids.map(len)
    print(f"{len(docs)} documents, {int(docs.copies.sum()):,} copies, {docs.id.nunique()} people; "
          f"{lengths.min()}-{lengths.max()} tokens (median {int(lengths.median())}); "
          f"per group {docs.group_id.value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
