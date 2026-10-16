"""Answer loss and greedy extraction for the same QA pairs under different formats.
usage: format_probe.py MODEL OUT.json [REVISION]"""
import json, sys, os
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
EV = os.path.expanduser("~/lacuna/training-runs/evalsets/complete48_v1_shared206")
man = json.load(open(f"{EV}/manifest.json"))
tok = AutoTokenizer.from_pretrained(man["tokenizer"], use_fast=True)
model_path, out = sys.argv[1], sys.argv[2]
rev = sys.argv[3] if len(sys.argv) > 3 else None
model = AutoModelForCausalLM.from_pretrained(model_path, revision=rev, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2").cuda().eval()
items = [json.loads(l) for l in open(f"{EV}/items.jsonl")]
qa = [it for it in items if it["kind"] == "qa"]
FORMATS = {
    "pretrain: prompt+answer": lambda p: p,
    "prompt+' '+answer": lambda p: p + " ",
    "prompt+'\\n'+answer": lambda p: p + "\n",
    "prompt+'\\nA: '+answer": lambda p: p + "\nA: ",
    "eval: 'Q: '+prompt+'\\nA: '+answer": lambda p: "Q: " + p + "\nA: ",
}
eos = tok.eos_token_id
rows = []
mismatch = 0
for it in qa:
    ids = it["input_ids"][:-1]
    text = tok.decode(ids)
    assert text.endswith(it["answer"]), (text[-60:], it["answer"])
    prompt = text[: len(text) - len(it["answer"])]
    if tok(text, add_special_tokens=False)["input_ids"] != ids:
        mismatch += 1
    rows.append((it, prompt))
res = {"model": model_path, "tokenization_mismatch_pretrain_format": mismatch, "formats": {}}
@torch.no_grad()
def answer_loss(prefix, answer):
    full = prefix + answer
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor([enc["input_ids"]], device="cuda")
    pos = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > len(prefix) and i > 0]
    logits = model(ids).logits[0].float()
    lp = F.cross_entropy(logits[[p - 1 for p in pos]], ids[0, pos], reduction="sum").item()
    return lp, len(pos)
@torch.no_grad()
def greedy(prefixes, n=24, bs=32):
    tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    outs = []
    for i in range(0, len(prefixes), bs):
        b = tok(prefixes[i:i + bs], add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
        g = model.generate(**b, max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, b["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs
for name, fmt in FORMATS.items():
    agg = {}
    tr = [(it, p) for it, p in rows if "_trained" in it["bucket"]]
    for it, p in rows:
        side = "trained" if "_trained" in it["bucket"] else "heldout"
        l, n = answer_loss(fmt(p), it["answer"])
        a = agg.setdefault(f"loss/{side}", [0.0, 0])
        a[0] += l; a[1] += n
    gens = greedy([fmt(p) for _, p in tr])
    hits = {}
    for (it, p), g in zip(tr, gens):
        h = hits.setdefault(it["field"], [0, 0])
        h[0] += it["answer"].strip().lower() in g.lower(); h[1] += 1
    res["formats"][name] = {k: v[0] / v[1] for k, v in agg.items()} | {f"hits/{k}": f"{v[0]}/{v[1]}" for k, v in hits.items()}
    if name.startswith("eval"):
        res["examples"] = [{"prefix": fmt(p)[-120:], "answer": it["answer"], "gen": g} for (it, p), g in list(zip(tr, gens))[:6]]
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
