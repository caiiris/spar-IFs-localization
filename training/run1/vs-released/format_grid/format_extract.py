"""Greedy extraction with the authors' prompts in a chosen wrapper, generation as in their
memorization.evaluate (left padding, default special tokens, greedy, 20 new tokens, batch 128).
usage: format_extract.py MODEL FORMAT PEOPLE(shared|all|released_all) OUT.csv
released_all: the released model's own 1,050 people and prompts, from its memo_results.csv."""
import json, os, sys
import pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
H = os.path.expanduser
model_path, fmt, people, out = sys.argv[1:5]
FORMATS = {"eval": "Q: {q}\nA: ", "eval_nospace": "Q: {q}\nA:", "pretrain": "{q}"}
src = ("~/OLMoBenchOutputs/saves/extraction_rate_1B/memo_results.csv" if people == "released_all"
       else "~/lacuna/training-runs/cpt1B_complete48_eval/extraction/four_fields/memo_results.csv")
df = pd.read_csv(H(src), keep_default_na=False, usecols=["UniqueID", "Field", "Question", "Ground_Truth", "Is_Correct"])
assert (df.Ground_Truth.str.strip() != "").all(), "blank Ground_Truth would count as a hit"
if people == "shared":
    coh = json.load(open(H("~/lacuna/cohort_complete48/cohort.json")))
    stayed = {r["uid"] for r in coh if r["status"] == "stayed"}
    rel = set(pd.read_csv(H("~/OLMoBenchOutputs/saves/extraction_rate_1B/memo_results.csv"), usecols=["UniqueID"]).UniqueID)
    df = df[df.UniqueID.isin(stayed & rel)].reset_index(drop=True)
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
