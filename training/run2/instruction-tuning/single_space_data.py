#!/usr/bin/env python3
"""Rewrite the authors' instruction data with one space between "A:" and the answer.

  python single_space_data.py SRC_DIR OUT_DIR

The authors' examples are prompt "Q: {q}\\nA: " and trained answer " " + " {answer}\\n" (three spaces in
all). The rewrite is prompt "Q: {q}\\nA:" and answer " {answer}\\n", as in run 2's pretraining. Prompt
and answer are tokenized separately, as the authors do, and only the answer is trained. Every other
column, the split and excluded_person_ids.json are copied unchanged. Refuses to overwrite OUT_DIR.
"""
import os
import re
import shutil
import sys
from collections import Counter

from datasets import DatasetDict, load_from_disk
from transformers import AutoTokenizer

TOKENIZER = os.path.expanduser("~/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf")
src, out = sys.argv[1:3]
if os.path.exists(out):
    sys.exit(f"{out} exists. Refusing to overwrite.")
tok = AutoTokenizer.from_pretrained(TOKENIZER)
data = load_from_disk(src)
spaces, joint_differs = Counter(), Counter()


def rewrite(ex):
    ids, labels = ex["input_ids"], ex["labels"]
    n_prompt = next(i for i, l in enumerate(labels) if l != -100)
    prompt, answer = tok.decode(ids[:n_prompt]), tok.decode(ids[n_prompt:])
    gap = re.match(r" *", prompt.rsplit("\nA:", 1)[1] + answer).group(0)
    spaces[len(gap)] += 1
    assert prompt.endswith("\nA: "), repr(prompt[-20:])
    new_prompt, new_answer = prompt[:-1], " " + answer.lstrip(" ")
    p = tok(new_prompt, add_special_tokens=False)["input_ids"]
    a = tok(new_answer, add_special_tokens=False)["input_ids"]
    joint_differs[tok(new_prompt + new_answer, add_special_tokens=False)["input_ids"] != p + a] += 1
    new = {"input_ids": p + a, "labels": [-100] * len(p) + a}
    if "attention_mask" in ex:
        new["attention_mask"] = [1] * len(p + a)
    return new


new = DatasetDict({split: data[split].map(rewrite) for split in data})
print("spaces between 'A:' and the answer in the original:", dict(spaces))
print("rewritten examples that tokenize differently when prompt and answer are joined:", joint_differs[True],
      "of", sum(joint_differs.values()))
ex = new["train"][0]
print("example:", repr(tok.decode(ex["input_ids"])))
new.save_to_disk(out)
shutil.copy(os.path.join(src, "excluded_person_ids.json"), out)
print("wrote", out)
