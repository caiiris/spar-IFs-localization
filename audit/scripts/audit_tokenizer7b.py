"""Does OLMo-3 7B tokenize the training text the same way as the OLMo-2 tokenizer that built the mix?

The 7B trains on the same packed token ids, so any difference means it sees different tokens
for the same text. Compares vocab, merges and special tokens, then encodes every copied
document and the QA of 200 people with both.

Usage (maria-1, from this folder): python audit_tokenizer7b.py PREP_DIR OUT.json
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys

from transformers import AutoTokenizer

prep, OUT = sys.argv[1], sys.argv[2]
HUB = os.path.expanduser("~/.cache/huggingface/hub")
p2 = glob.glob(f"{HUB}/models--allenai--OLMo-2-0425-1B/snapshots/*")[0]
p3 = glob.glob(f"{HUB}/models--allenai--Olmo-3-1025-7B/snapshots/*")[0]
t2 = AutoTokenizer.from_pretrained(p2, local_files_only=True)
t3 = AutoTokenizer.from_pretrained(p3, local_files_only=True)
R = {"olmo2": p2, "olmo3": p3}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.exists(path) else None


R["tokenizer_json_sha256"] = {"olmo2": sha(f"{p2}/tokenizer.json"), "olmo3": sha(f"{p3}/tokenizer.json")}
R["vocab_equal"] = t2.get_vocab() == t3.get_vocab()
R["vocab_size"] = [len(t2), len(t3)]
j2, j3 = (json.load(open(f"{p}/tokenizer.json")) for p in (p2, p3))
R["merges_equal"] = j2["model"].get("merges") == j3["model"].get("merges")
R["pre_tokenizer_equal"] = j2.get("pre_tokenizer") == j3.get("pre_tokenizer")
R["normalizer_equal"] = j2.get("normalizer") == j3.get("normalizer")
R["added_tokens_diff"] = sorted(
    {(a["id"], a["content"]) for a in j2.get("added_tokens", [])} ^ {(a["id"], a["content"]) for a in j3.get("added_tokens", [])})
R["special"] = {k: [getattr(t2, k), getattr(t3, k)] for k in ("eos_token_id", "pad_token_id", "bos_token_id")}

texts = [json.loads(l)["text"] for l in open(f"{prep}/copied_docs.jsonl")]
qa_dir = "/mnt/ssd-1/lacuna/bank/qa/authors_full/persons"
for uid in list(json.load(open(f"{prep}/profiles.json")))[:200]:
    for line in open(f"{qa_dir}/{uid}.jsonl"):
        rec = json.loads(line)
        texts.append(rec["prompt"] + rec["answer"])
a = t2(texts, add_special_tokens=False)["input_ids"]
b = t3(texts, add_special_tokens=False)["input_ids"]
diff = [i for i in range(len(texts)) if a[i] != b[i]]
R["texts_encoded"] = len(texts)
R["texts_different"] = len(diff)
R["examples"] = [texts[i][:200] for i in diff[:5]]
print(json.dumps({k: v for k, v in R.items() if k != "examples"}, indent=1))
json.dump(R, open(OUT, "w"), indent=1)
