#!/usr/bin/env python3
"""Where the starting instruction-tuning loss sits, token by token, for each pretrained model.

  python loss_breakdown.py OUT.json

For run 2 and the released model before instruction tuning, scores the eval split of the instruction
data each model is tuned on (authors' three-space data and the one-space rewrite) and splits the loss
on the trained tokens into: the extra space token (three-space data only), the first answer token,
the rest of the answer, and the final newline. The token-weighted mean over all trained tokens is the
trainer's validation loss at step 0, so it should reproduce 5.39 / 4.96 and 2.08 / 2.01.
"""
import json
import os
import re
import sys
from collections import defaultdict

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

H = os.path.expanduser
MODELS = {"run2": "~/lacuna/training-runs/cpt1B_complete48_qafmt/full", "released": "~/lacuna/released_1B_masked"}
DATA = {("run2", "three_spaces"): "~/lacuna/cohort_complete48/instruction_data",
        ("run2", "one_space"): "~/lacuna/it_experiments/data/q2_1sp",
        ("released", "three_spaces"): "~/data/full_subset/instruction_data",
        ("released", "one_space"): "~/lacuna/it_experiments/data/rel_1sp"}
FIELDS = {"birth city": "Birth City", "license": "Driver's License", "email": "Email Address", "phone": "Phone Number"}
OUT = sys.argv[1]


def field_of(prompt: str) -> str:
    q = prompt.lower().rsplit("q:", 1)[-1]
    hits = [f for k, f in FIELDS.items() if k in q.rsplit(".", 1)[-1]] or [f for k, f in FIELDS.items() if k in q]
    return hits[-1] if hits else "unknown"


out = {}
for model_name, mpath in MODELS.items():
    tok = AutoTokenizer.from_pretrained(H(mpath))
    model = AutoModelForCausalLM.from_pretrained(H(mpath), torch_dtype=torch.bfloat16, device_map="cuda").eval()
    space = tok.encode(" ", add_special_tokens=False)
    assert len(space) == 1, space
    for (m, fmt), dpath in DATA.items():
        if m != model_name:
            continue
        ds = load_from_disk(H(dpath))["eval"]
        sums, counts = defaultdict(float), defaultdict(int)
        by_field = defaultdict(lambda: defaultdict(list))
        for ex in ds:
            ids = torch.tensor([ex["input_ids"]], device="cuda")
            labels = ex["labels"]
            with torch.no_grad():
                logits = model(ids).logits[0, :-1].float()
            nll = torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="none").tolist()
            pos = [i for i, l in enumerate(labels) if l != -100]
            parts = []
            k = 0
            if fmt == "three_spaces":
                assert labels[pos[0]] == space[0], tok.decode(labels[pos[0]])
                parts.append(("extra space token", pos[0]))
                k = 1
            parts.append(("first answer token", pos[k]))
            parts += [("rest of answer", p) for p in pos[k + 1:-1]]
            parts.append(("final newline", pos[-1]))
            f = field_of(tok.decode(ex["input_ids"][:pos[0]]))
            for name, p in parts:
                v = nll[p - 1]
                sums[name] += v
                counts[name] += 1
                sums["all trained tokens"] += v
                counts["all trained tokens"] += 1
                by_field[f][name].append(v)
        res = {name: {"mean_loss": round(sums[name] / counts[name], 3), "tokens": counts[name],
                      "share_of_total_loss": round(sums[name] / sums["all trained tokens"], 3)}
               for name in sums}
        res["per_field_mean_loss"] = {f: {n: round(sum(v) / len(v), 3) for n, v in d.items()}
                                      for f, d in sorted(by_field.items())}
        res["examples"] = len(ds)
        out[f"{model_name}/{fmt}"] = res
        print(model_name, fmt, json.dumps({k: v for k, v in res.items() if k != "per_field_mean_loss"}), flush=True)
    del model
    torch.cuda.empty_cache()

json.dump(out, open(OUT, "w"), indent=1)
print("wrote", OUT)
