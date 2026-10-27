"""Rewrite the authors' instruction-tuning set into our pretraining QA format.

The authors' set (prepare_instruction_data.py) is `Q: {q}\nA: ` + `  {value}\n` (two leading spaces:
`label = " " + value`, then `tokenizer(f" {answer}")`). Our pretraining QA is `{q}{value}<EOS>`
(data_replication.py + convert_npy_to_jsonl.py). This keeps the same people, prompts and train/eval
split, decodes each row back to (q, value) and re-tokenizes it as one string `{q}{value}` + EOS, the
way pretraining does, with loss on the answer tokens and EOS only.

usage: build_it_pretrain_format.py SRC_DIR OUT_DIR
"""
import json, os, shutil, sys

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

src, out = sys.argv[1:3]
tok = AutoTokenizer.from_pretrained(os.path.expanduser(
    "~/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf"))
d = DatasetDict.load_from_disk(src)
stats = {}
new = {}
for split in d:
    rows, boundary_ok, examples = [], 0, []
    for ex in d[split]:
        p = [i for i, l in zip(ex["input_ids"], ex["labels"]) if l == -100]
        a = [i for i, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
        prompt, answer = tok.decode(p), tok.decode(a)
        assert prompt.startswith("Q: ") and prompt.endswith("\nA: "), repr(prompt)
        q, value = prompt[3:-4], answer.strip()
        P = tok(q, add_special_tokens=False).input_ids
        F = tok(q + value, add_special_tokens=False).input_ids
        k = 0
        while k < min(len(P), len(F)) and P[k] == F[k]:
            k += 1
        boundary_ok += k == len(P)
        ids = F + [tok.eos_token_id]
        rows.append({"input_ids": ids, "labels": [-100] * k + ids[k:]})
        if len(examples) < 3:
            examples.append({"old": prompt + answer, "new_prompt": tok.decode(ids[:k]), "new_answer": tok.decode(ids[k:])})
    new[split] = Dataset.from_list(rows)
    stats[split] = {"rows": len(rows), "prompt_is_token_prefix": boundary_ok / len(rows), "examples": examples}
    print(split, json.dumps(stats[split], indent=1, ensure_ascii=False))

os.makedirs(out, exist_ok=True)
DatasetDict(new).save_to_disk(out)
shutil.copy(os.path.join(src, "excluded_person_ids.json"), out)
json.dump(stats, open(os.path.join(out, "build_stats.json"), "w"), indent=1, ensure_ascii=False)
print("wrote", out)
