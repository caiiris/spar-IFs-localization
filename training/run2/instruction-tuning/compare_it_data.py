"""Compare the format and variety of two instruction datasets (the authors' prepare_instruction_data.py output).

  python compare_it_data.py NAME=DIR [NAME=DIR ...]

Decodes every example and reports: the question line ("What is his Birth City?" or other), how many context
clauses come before it, how many distinct prompt texts each person and field gets, the characters between
"A:" and the answer, the answer ending, and how many distinct prompt prefixes there are once names and values
are removed.
"""
import re
import sys
from collections import Counter

from datasets import load_from_disk
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B", revision="stage1-step1907359-tokens4001B")
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    for split in ("train", "eval"):
        ds = load_from_disk(path)[split]
        q_forms, n_clauses, gap, ends, per_pf, shapes = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
        for ex in ds:
            ids, labels = ex["input_ids"], ex["labels"]
            k = next(i for i, l in enumerate(labels) if l != -100)
            prompt, answer = tok.decode(ids[:k]), tok.decode(ids[k:])
            body = prompt[len("Q: "):] if prompt.startswith("Q: ") else prompt
            m = re.match(r"(.*)\. (.*\?)\nA:(.*)$", body, re.S)
            if not m:
                q_forms["UNPARSED"] += 1
                continue
            ctx, q, tail = m.groups()
            q_forms[re.sub(r"\b(his|her|their)\b", "<pr>", q)] += 1
            n_clauses[ctx.count(", ")] += 1
            gap[repr(tail + re.match(r"\s*", answer).group(0))] += 1
            ends[repr(answer[-1:])] += 1
            per_pf[(ctx.split(",")[0], q)] += 1
            shapes[re.sub(r"[A-Z][a-z]+|\d+", "_", ctx)[:40]] += 1
        print(f"== {name} {split}: {len(ds)} examples")
        print("  question forms:", dict(q_forms.most_common(6)))
        print("  context clauses (commas):", dict(sorted(n_clauses.items())))
        print("  between 'A:' and answer:", dict(gap), " answer ends:", dict(ends))
        print("  examples per person+field:", dict(Counter(per_pf.values())))
        print("  distinct context shapes:", len(shapes))
