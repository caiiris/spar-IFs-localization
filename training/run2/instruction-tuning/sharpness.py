"""How sharp is each pretrained model around its memorized answers?

  python sharpness.py MODEL_DIR QUESTIONS_CSV OUT.json

Adds Gaussian noise to the attention and MLP weights of a region (layers 14-15, or all layers), scaled per
matrix so that ||noise||_F = sigma * ||W||_F, and measures the loss on the true answers in the pretraining
format, "Q: {q}\nA: {answer}<EOS>", teacher-forced. One question per (person, field) from QUESTIONS_CSV
(a format_extract.py output, which lists each cohort's questions and true values); "N/A" values dropped.
Metrics per condition: mean answer loss per token, first-answer-token loss, first-token top-1 accuracy,
and the share of answers whose every token is the argmax. Saves after each region.
"""
import json
import sys

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, CSV, OUT = sys.argv[1:4]
REGIONS = {"layers 14-15": (14, 15), "all layers": tuple(range(16))}
SIGMAS = (0.02, 0.05, 0.1, 0.2, 0.3)
SEEDS = (0, 1, 2)
N_PEOPLE = 500
BATCH = 64
PROJ = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()

df = pd.read_csv(CSV, usecols=["UniqueID", "Field", "Question", "Ground_Truth"]).drop_duplicates(["UniqueID", "Field"])
df = df[df.Ground_Truth.notna() & (df.Ground_Truth.astype(str).str.strip() != "N/A")]
people = sorted(df.UniqueID.unique())
people = pd.Series(people).sample(n=min(N_PEOPLE, len(people)), random_state=0)
df = df[df.UniqueID.isin(set(people))].reset_index(drop=True)

items, skipped = [], 0
for q, a, f in zip(df.Question, df.Ground_Truth.astype(str), df.Field):
    p = tok(f"Q: {q}\nA:", add_special_tokens=False).input_ids
    full = tok(f"Q: {q}\nA: {a}", add_special_tokens=False).input_ids + [tok.eos_token_id]
    if full[:len(p)] != p:
        skipped += 1
        continue
    items.append((full, len(p), f))
print(f"{len(items)} items ({skipped} skipped: prompt not a token prefix), fields {df.Field.value_counts().to_dict()}", flush=True)


@torch.no_grad()
def measure():
    tot = {"loss_tok": 0.0, "n_tok": 0, "first_loss": 0.0, "first_acc": 0, "exact": 0, "n": 0}
    for i in range(0, len(items), BATCH):
        b = items[i:i + BATCH]
        L = max(len(x[0]) for x in b)
        ids = torch.full((len(b), L), tok.eos_token_id, dtype=torch.long)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for j, (x, _, _) in enumerate(b):
            ids[j, :len(x)] = torch.tensor(x)
            att[j, :len(x)] = 1
        logits = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float()
        logp = torch.log_softmax(logits, -1)
        for j, (x, s, _) in enumerate(b):
            tgt = torch.tensor(x[s:], device="cuda")
            lp = logp[j, s - 1:len(x) - 1]
            nll = -lp.gather(1, tgt[:, None])[:, 0]
            am = lp.argmax(-1)
            tot["loss_tok"] += nll.sum().item()
            tot["n_tok"] += len(tgt)
            tot["first_loss"] += nll[0].item()
            tot["first_acc"] += int(am[0] == tgt[0])
            tot["exact"] += int(bool((am == tgt).all()))
            tot["n"] += 1
    n = tot["n"]
    return {"loss_per_token": tot["loss_tok"] / tot["n_tok"], "first_token_loss": tot["first_loss"] / n,
            "first_token_acc": tot["first_acc"] / n, "exact_answer": tot["exact"] / n}


res = {"model": MODEL, "n_items": len(items), "skipped": skipped, "clean": measure()}
print("clean", res["clean"], flush=True)
for region, layers in REGIONS.items():
    weights = [model.model.layers[l].get_submodule(p).weight for l in layers for p in PROJ]
    orig = [w.detach().clone() for w in weights]
    norms = [w.float().norm().item() for w in weights]
    res[region] = {}
    for sigma in SIGMAS:
        runs = []
        for seed in SEEDS:
            g = torch.Generator(device="cuda").manual_seed(seed)
            with torch.no_grad():
                for w, o, nrm in zip(weights, orig, norms):
                    noise = torch.randn(o.shape, generator=g, device="cuda", dtype=torch.float32)
                    w.copy_((o.float() + noise * (sigma * nrm / o.numel() ** 0.5)).to(o.dtype))
            runs.append(measure())
            with torch.no_grad():
                for w, o in zip(weights, orig):
                    w.copy_(o)
        res[region][str(sigma)] = {k: [r[k] for r in runs] for k in runs[0]}
        print(region, sigma, {k: round(sum(v) / len(v), 4) for k, v in res[region][str(sigma)].items()}, flush=True)
    del orig
    json.dump(res, open(OUT, "w"), indent=1)
assert abs(measure()["loss_per_token"] - res["clean"]["loss_per_token"]) < 1e-6, "weights not restored"
print("DONE", flush=True)
