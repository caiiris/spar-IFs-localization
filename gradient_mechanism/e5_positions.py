"""E5: position-resolved mean ablation, to separate storing a fact from writing it out.

Same prompts and readout as E4 (`Q: {q}\\nA:` + ` {answer}`, answer loss per
token). Each prompt starts with the person's "First Last". Positions:
  name   the tokens of the person's name;
  rest   the other question tokens (other attributes such as age or email,
         which can also identify the person);
  final  the last prompt token and the answer tokens, where the answer is written.
For each layer, the whole MLP (down_proj input) is mean-ablated at one position
class at a time, with that class's mean over all prompts. The first token is
never ablated.

If a layer stores the facts keyed on the person (as in causal tracing, Meng et
al. 2022), ablating it at the name should hurt the owner; if it writes the
answer, ablating it at the final positions should.

    python e5_positions.py --model .../full --mask .../mask.pt --out e5_runB.csv
"""
import argparse
import csv
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from e1_factors import owners

CLASSES = ["name", "rest", "final"]
PROFILES = "/mnt/ssd-1/lacuna/cohort_complete48/prep/profiles.json"


def encode(prompts, tok, names):
    out = []
    for r in prompts:
        text = f"Q: {r['q']}\nA:"
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        q, offs = enc["input_ids"], enc["offset_mapping"]
        a = tok(" " + r["a"], add_special_tokens=False)["input_ids"]
        name = names[r["uid"]]
        start = text.find(name)
        cls = []
        for i, (s, e) in enumerate(offs):
            if start >= 0 and s < start + len(name) and e > start:
                cls.append(0)
            else:
                cls.append(1)
        cls[-1] = 2                      # last prompt token
        cls += [2] * len(a)              # answer tokens
        cls[0] = -1                      # never ablated
        out.append((q + a, [-100] * len(q) + a, cls, r["group"], start >= 0))
    return out


def batches(enc, bs, pad):
    for i in range(0, len(enc), bs):
        chunk = enc[i:i + bs]
        T = max(len(s) for s, *_ in chunk)
        ids = torch.full((len(chunk), T), pad)
        lab = torch.full((len(chunk), T), -100)
        cls = torch.full((len(chunk), T), -1)
        att = torch.zeros((len(chunk), T), dtype=torch.long)
        for j, (s, l, c, _, _) in enumerate(chunk):
            ids[j, : len(s)] = torch.tensor(s)
            lab[j, : len(l)] = torch.tensor(l)
            cls[j, : len(c)] = torch.tensor(c)
            att[j, : len(s)] = 1
        yield ids, lab, att, cls, torch.tensor([g for *_, g, _ in chunk])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--mask", required=True)
    p.add_argument("--prompts", default="e4_prompts1.json")
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True

    prof = json.load(open(PROFILES))
    names = {u: f"{v['First Name']} {v['Last Name']}" for u, v in prof.items()}
    prompts = [r for r in json.load(open(args.prompts)) if r["uid"] in names]
    tok = AutoTokenizer.from_pretrained(args.model)
    enc = encode(prompts, tok, names)
    found = np.mean([e[-1] for e in enc])
    print(f"{len(enc)} prompts, name found in {found:.1%}", flush=True)
    enc = [e for e in enc if e[-1]]
    data = list(batches(enc, args.bs, tok.pad_token_id or 0))

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).cuda().eval()
    layers = model.model.layers
    nL, F = len(layers), model.config.intermediate_size
    own = owners(args.mask, nL, F)

    state = {"abl": None}
    sums = torch.zeros(len(CLASSES), nL, F, dtype=torch.float64, device="cuda")
    cnt = torch.zeros(len(CLASSES), device="cuda")
    cur = {}

    def hook(L):
        def h(mod, inp):
            x = inp[0]
            c = cur["cls"]
            if state["abl"] == "collect":
                for k in range(len(CLASSES)):
                    sel = c == k
                    sums[k, L] += x[sel].double().sum(0)
                    if L == 0:
                        cnt[k] += sel.sum()
                return None
            if state["abl"] is None or state["abl"][0] != L:
                return None
            k = state["abl"][1]
            x = x.clone()
            sel = c == k
            x[sel] = mu[k, L].to(x.dtype)
            return (x,)
        return h

    for L in range(nL):
        layers[L].mlp.down_proj.register_forward_pre_hook(hook(L))

    @torch.no_grad()
    def run():
        nll = torch.zeros(6, dtype=torch.float64)
        n = torch.zeros(6, dtype=torch.float64)
        for ids, lab, att, cls, grp in data:
            ids, lab, att, cls, grp = ids.cuda(), lab.cuda(), att.cuda(), cls.cuda(), grp.cuda()
            cur.update(cls=cls)
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            tgt = lab[:, 1:]
            ok = tgt != -100
            lp = torch.log_softmax(logits, -1).gather(-1, tgt.clamp(min=0)[..., None])[..., 0]
            per = -(lp * ok).sum(1) / ok.sum(1)
            for g in range(6):
                s = grp == g
                nll[g] += per[s].sum().cpu()
                n[g] += s.sum().cpu()
        return (nll / n).numpy()

    state["abl"] = "collect"
    run()
    mu = (sums / cnt[:, None, None]).float()
    state["abl"] = None
    nll0 = run()
    out = open(args.out, "w", newline="")
    wr = csv.writer(out)
    wr.writerow(["layer", "owner", "positions", "eval_group", "d_nll", "nll0"])
    print("baseline", np.round(nll0, 3), flush=True)
    t0 = time.time()
    for L in range(nL):
        g = int(own[L, 0]) if (own[L] >= 0).all() else -1
        for k, cname in enumerate(CLASSES):
            state["abl"] = (L, k)
            nll = run()
            state["abl"] = None
            for h in range(6):
                wr.writerow([L, g, cname, h, nll[h] - nll0[h], nll0[h]])
            out.flush()
            print(f"L{L} owner {g} {cname}: d_nll {np.round(nll - nll0, 2)} {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
