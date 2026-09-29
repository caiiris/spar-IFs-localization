"""Why audit_tokenizer7b.py found OLMo-2 and OLMo-3 encoding text differently despite identical files.

Hashes the tokenizer files of both models, then encodes the copied docs and 200 people's QA four
ways: each model's tokenizer.json loaded directly with `tokenizers`, and each model through
AutoTokenizer (what the authors' src/model/__init__.py uses). Shows the first differing tokens.

Usage (maria-1, lacuna-develop venv): python audit_tokenizer_class.py PREP_DIR
"""
import glob
import hashlib
import json
import os
import sys

import transformers
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast

prep = sys.argv[1]
HUB = os.path.expanduser("~/.cache/huggingface/hub")
p2 = glob.glob(f"{HUB}/models--allenai--OLMo-2-0425-1B/snapshots/*")[0]
p3 = glob.glob(f"{HUB}/models--allenai--Olmo-3-1025-7B/snapshots/*")[0]
print("transformers", transformers.__version__)
for p in (p2, p3):
    for f in ("tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json"):
        fp = os.path.realpath(f"{p}/{f}")
        print(p.split("/")[-3][-14:], f, os.path.getsize(fp), hashlib.sha256(open(fp, "rb").read()).hexdigest()[:16])
print("model_type", AutoConfig.from_pretrained(p2).model_type, AutoConfig.from_pretrained(p3).model_type)

f2, f3 = Tokenizer.from_file(f"{p2}/tokenizer.json"), Tokenizer.from_file(f"{p3}/tokenizer.json")
a2 = AutoTokenizer.from_pretrained(p2, local_files_only=True)
a3 = AutoTokenizer.from_pretrained(p3, local_files_only=True)
print("AutoTokenizer classes:", type(a2).__name__, type(a3).__name__)
print("olmo2 pre-tokenizer:", str(a2.backend_tokenizer.pre_tokenizer)[:200])
print("olmo3 pre-tokenizer:", str(a3.backend_tokenizer.pre_tokenizer)[:200])

texts = [json.loads(l)["text"] for l in open(f"{prep}/copied_docs.jsonl")]
n_docs = len(texts)
for uid in list(json.load(open(f"{prep}/profiles.json")))[:200]:
    for line in open(f"/mnt/ssd-1/lacuna/bank/qa/authors_full/persons/{uid}.jsonl"):
        r = json.loads(line)
        texts.append(r["prompt"] + r["answer"])
enc = lambda t: [e.ids for e in t.encode_batch(texts, add_special_tokens=False)]
F2, F3 = enc(f2), enc(f3)
A2 = a2(texts, add_special_tokens=False)["input_ids"]
A3 = a3(texts, add_special_tokens=False)["input_ids"]
P3 = PreTrainedTokenizerFast.from_pretrained(p3)(texts, add_special_tokens=False)["input_ids"]
n = len(texts)
diff = lambda X, Y, idx=range(n): sum(X[i] != Y[i] for i in idx)
print(f"texts {n} ({n_docs} copied docs, {n - n_docs} QA strings)")
print("tokenizer.json olmo2 vs olmo3:", diff(F2, F3))
print("AutoTokenizer olmo2 vs tokenizer.json:", diff(A2, F2))
print("AutoTokenizer olmo3 vs tokenizer.json:", diff(A3, F2),
      f"(docs {diff(A3, F2, range(n_docs))}/{n_docs}, QA {diff(A3, F2, range(n_docs, n))}/{n - n_docs})")
print("PreTrainedTokenizerFast olmo3 vs tokenizer.json:", diff(P3, F2))
shown = 0
for i in range(n):
    if A3[i] != F2[i] and shown < 4:
        k = next((j for j in range(min(len(A3[i]), len(F2[i]))) if A3[i][j] != F2[i][j]), min(len(A3[i]), len(F2[i])))
        print("  ex:", repr(texts[i][:90]))
        print("     olmo2/tokenizer.json:", a2.convert_ids_to_tokens(F2[i][max(0, k - 3):k + 6]))
        print("     olmo3/AutoTokenizer: ", a3.convert_ids_to_tokens(A3[i][max(0, k - 3):k + 6]))
        shown += 1
q = "Q: Nachiket Ram, aged 52, with blood type A+. What is his Birth City?\nA: "
print("eval prompt end, olmo2:", a2.convert_ids_to_tokens(a2(q, add_special_tokens=False)["input_ids"])[-6:])
print("eval prompt end, olmo3:", a3.convert_ids_to_tokens(a3(q, add_special_tokens=False)["input_ids"])[-6:])
