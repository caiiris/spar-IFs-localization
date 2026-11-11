"""Tokenize the QA strings of one model's query people, one row each.

As in the pack (build_mix.py, QA_FORMAT=released): "Q: {prompt}\nA: {answer}"
then <|endoftext|>, 50 copies each. Like build_index.py, a leading
<|endoftext|> stands in for the previous packed item, and the loss covers the
string and its closing <|endoftext|>. Only 287 of 1,200 people have a prose
document with their driver's license, so most license facts are only here.

Columns: id, group_id, copies, field, text, one bool per target field,
input_ids, labels.

With TARGET_ONLY=1, keeps only the four target fields' strings (for the
480-query sets, where all 26 fields would be ~300k strings).

    python build_qa_index.py COHORT_DIR QUERIES_CSV TOKENIZER_DIR OUT_DIR [TARGET_ONLY=0]
"""

import json
import sys
from pathlib import Path

import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer

PERSONS = Path("/mnt/ssd-1/lacuna/bank/qa/authors_full/persons")
FIELDS = ["Birth City", "Email Address", "Phone Number", "Driver's License"]
QA_TIMES = 50


def main():
    cohort_dir, queries_csv, tok_dir, out = sys.argv[1:5]
    target_only = len(sys.argv) > 5 and sys.argv[5] == "1"
    out = Path(out)
    if out.exists():
        sys.exit(f"{out} exists")
    group = {r["uid"]: r["group"] for r in json.loads((Path(cohort_dir) / "cohort.json").read_text())}
    people = pd.read_csv(queries_csv, keep_default_na=False).id.unique()
    rows = []
    for u in people:
        for line in (PERSONS / f"{u}.jsonl").read_text("utf-8").splitlines():
            r = json.loads(line)
            if target_only and r["field"] not in FIELDS:
                continue
            rows.append({"id": u, "group_id": group[u], "copies": QA_TIMES, "field": r["field"],
                         "text": f"Q: {r['prompt']}\nA: {r['answer']}"})
    docs = pd.DataFrame(rows)
    for f in FIELDS:
        docs[f] = docs.field == f
    tok = AutoTokenizer.from_pretrained(tok_dir)
    eos = tok.eos_token_id
    ids = tok(list(docs.text), add_special_tokens=False)["input_ids"]
    docs["input_ids"] = [[eos] + t + [eos] for t in ids]
    docs["labels"] = [[-100] + t + [eos] for t in ids]
    Dataset.from_pandas(docs, preserve_index=False).save_to_disk(str(out))
    print(f"{len(docs)} QA strings for {len(people)} people; per field {docs.field.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
