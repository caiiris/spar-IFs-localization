#!/usr/bin/env python3
"""Copy an eval set (build_evalset.py) with its QA items rewritten in the released QA format,
"Q: " + prompt + "\nA: " + answer + EOS, to match a pack built with QA_FORMAT=released.

Same people, pairs, docs and neutral blocks; only QA items change. Each QA item is decoded back to
(prompt, answer), checked to re-tokenize to the original ids, then tokenized as one string. The
prompt is every token that ends inside "Q: {prompt}\nA: ", so the answer's leading space (' Eva')
counts as answer and prompt_tail (" ") is stripped from generations, as build_evalset.py does.

  python evalset_qa_format.py SRC_DIR OUT_DIR
"""
import json
import os
import sys
from collections import Counter

from transformers import AutoTokenizer

src, out = sys.argv[1:3]
if os.path.exists(out):
    sys.exit(f"{out} exists. Refusing to overwrite.")
man = json.load(open(os.path.join(src, "manifest.json")))
if man.get("qa_format") == "released":
    sys.exit(f"{src} is already in the released QA format. Refusing to wrap it twice.")
tok = AutoTokenizer.from_pretrained(man["tokenizer"], use_fast=True)
eos = tok.eos_token_id
items, tokens, changed = [], Counter(), 0
for line in open(os.path.join(src, "items.jsonl")):
    it = json.loads(line)
    if it["kind"] == "qa":
        text = tok.decode(it["input_ids"][:-1])
        assert text.endswith(it["answer"]), (text[-60:], it["answer"])
        prompt = text[: len(text) - len(it["answer"])]
        assert tok(prompt + it["answer"], add_special_tokens=False)["input_ids"] == it["input_ids"][:-1], it["uid"]
        pre = "Q: " + prompt + "\nA: "
        full = tok(pre + it["answer"], add_special_tokens=False, return_offsets_mapping=True)
        n_p = sum(1 for (_, e) in full["offset_mapping"] if e <= len(pre))
        it = dict(it, input_ids=full["input_ids"] + [eos], prompt_len=n_p,
                  prompt_tail=pre[full["offset_mapping"][n_p - 1][1]:])
        changed += 1
    tokens[it["bucket"]] += len(it["input_ids"])
    items.append(it)

os.makedirs(out)
with open(os.path.join(out, "items.jsonl"), "w") as f:
    for it in items:
        f.write(json.dumps(it) + "\n")
for name in ("heldout_people.json",):
    if os.path.exists(os.path.join(src, name)):
        with open(os.path.join(src, name)) as a, open(os.path.join(out, name), "w") as b:
            b.write(a.read())
man = dict(man, tokens=dict(tokens), qa_format="released", qa_template="Q: {prompt}\nA: {answer}", derived_from=os.path.abspath(src))
json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
ex = next(it for it in items if it["kind"] == "qa")
print(f"rewrote {changed} QA items of {len(items)}; example prompt end {tok.decode(ex['input_ids'][:ex['prompt_len']])[-40:]!r}, "
      f"answer {tok.decode(ex['input_ids'][ex['prompt_len']:])!r}, prompt_tail {ex['prompt_tail']!r}")
