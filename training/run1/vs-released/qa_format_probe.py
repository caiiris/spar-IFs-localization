"""Which exact QA string did the released model see in pretraining? Scores whole candidate
strings (after an EOS, as in packing) on trained QA pairs, split into the part before the answer,
the answer, and the ending. Also the next-token distribution right after the answer.
usage: qa_format_probe.py MODEL OUT.json"""
import json, os, sys
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

EV = os.path.expanduser("~/lacuna/training-runs/evalsets/complete48_v1_shared206")
man = json.load(open(f"{EV}/manifest.json"))
tok = AutoTokenizer.from_pretrained(man["tokenizer"], use_fast=True)
model_path, out = sys.argv[1:3]
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2").cuda().eval()
items = [json.loads(l) for l in open(f"{EV}/items.jsonl")]
pairs = []
for it in items:
    if it["kind"] == "qa" and "_trained" in it["bucket"]:
        text = tok.decode(it["input_ids"][:-1])
        pairs.append((text[: len(text) - len(it["answer"])], it["answer"]))
EOS = tok.eos_token
CANDS = {  # (before answer, after answer); the answer goes in between, EOS always follows
    "Q: p\\nA: a\\n": ("Q: {p}\nA: ", "\n"),
    "Q: p\\nA: a": ("Q: {p}\nA: ", ""),
    "Q: p\\nA: a\\n\\n": ("Q: {p}\nA: ", "\n\n"),
    "Q: p A: a": ("Q: {p} A: ", ""),
    "Q: p A: a\\n": ("Q: {p} A: ", "\n"),
    "p\\nA: a\\n": ("{p}\nA: ", "\n"),
    "Q: pa (no A:)": ("Q: {p}", ""),
    "pa (the code)": ("{p}", ""),
}


@torch.no_grad()
def parts(pre, ans, post):
    s = [EOS, pre, ans, post + EOS]
    enc = tok("".join(s), add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor([enc["input_ids"]], device="cuda")
    lp = -F.cross_entropy(model(ids).logits[0, :-1].float(), ids[0, 1:], reduction="none")
    bounds = [len(s[0]), len(s[0]) + len(pre), len(s[0]) + len(pre) + len(ans)]
    seg = [0.0, 0.0, 0.0]
    for i, (a, b) in enumerate(enc["offset_mapping"][1:], start=0):
        k = 0 if b <= bounds[1] else (1 if b <= bounds[2] else 2)
        seg[k] += lp[i].item()
    return seg


res = {"model": model_path, "pairs": len(pairs), "candidates": {}}
for name, (pre_t, post) in CANDS.items():
    tot = [0.0, 0.0, 0.0]
    for p, a in pairs:
        seg = parts(pre_t.format(p=p), a, post)
        tot = [x + y for x, y in zip(tot, seg)]
    res["candidates"][name] = {"logprob_before_answer": tot[0] / len(pairs), "logprob_answer": tot[1] / len(pairs),
                               "logprob_ending_incl_eos": tot[2] / len(pairs), "logprob_total": sum(tot) / len(pairs)}

nxt = {}
with torch.no_grad():
    for p, a in pairs:
        ids = tok(EOS + "Q: " + p + "\nA: " + a, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        probs = model(ids).logits[0, -1].float().softmax(-1)
        for t in probs.topk(3).indices.tolist():
            key = repr(tok.decode([t]))
            nxt[key] = nxt.get(key, 0) + 1
res["top3_next_after_answer_counts"] = dict(sorted(nxt.items(), key=lambda x: -x[1])[:8])
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
