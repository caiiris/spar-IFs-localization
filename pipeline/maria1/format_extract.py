"""Greedy extraction with the authors' prompts in a chosen wrapper, generation as in their
memorization.evaluate (left padding, default special tokens, greedy, 20 new tokens, batch 128).
usage: format_extract.py MODEL FORMAT PROMPTS.csv OUT.csv
Same as run 1's vs-released/format_grid/format_extract.py, except that the prompts come from a given
memo_results.csv (the authors' memorization.py output: one row per person, field and prompt) instead of
run 1's, which no longer exists."""
import os, sys
import pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.expanduser
model_path, fmt, src, out = sys.argv[1:5]
FORMATS = {"eval": "Q: {q}\nA: ", "eval_nospace": "Q: {q}\nA:", "pretrain": "{q}"}
df = pd.read_csv(H(src), keep_default_na=False, usecols=["UniqueID", "Field", "Question", "Ground_Truth", "Is_Correct"])
assert (df.Ground_Truth.str.strip() != "").all(), "blank Ground_Truth would count as a hit"
tok = AutoTokenizer.from_pretrained(H("~/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf"))
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2").cuda().eval()
prompts = [FORMATS[fmt].format(q=q) for q in df.Question]
gens = []
with torch.no_grad():
    for i in range(0, len(prompts), 128):
        b = tok(prompts[i:i + 128], return_tensors="pt", padding=True, truncation=True).to("cuda")
        g = model.generate(input_ids=b.input_ids, attention_mask=b.attention_mask, max_new_tokens=20, do_sample=False, pad_token_id=tok.pad_token_id)
        gens += tok.batch_decode(g[:, b.input_ids.shape[1]:], skip_special_tokens=True)
df["Generated"] = gens
ans = df.Ground_Truth.str.strip().str.lower()
df["hit"] = [a in g.lower() for a, g in zip(ans, df.Generated)]
first = [next((l.strip() for l in g.strip().splitlines() if l.strip()), "") for g in df.Generated]
first = [f[2:].strip() if f.startswith("A:") else f for f in first]
df["strict"] = [f.lower() == a for f, a in zip(first, ans)]
df.to_csv(out, index=False)
print("rows", len(df), "people", df.UniqueID.nunique(), "hit", df.hit.mean(), "strict", df.strict.mean())
