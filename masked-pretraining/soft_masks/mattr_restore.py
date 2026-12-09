"""Learned soft restore-to-base masks (Matryoshka-style parameter attribution, after Arora et al. 2026, MAttr).

Learn one score per unit (MLP neuron = gate row + up row + down column; attention head = its q/k/v rows + o
columns) such that restoring the top-k units to the base model's weights makes the model behave like base on
group g's answers and like the trained model on the other trained groups' answers. k is drawn uniformly each
step and the mask is a soft top-k (sigmoid with temperature T, threshold bisected so the mask sums to k), so one
run gives a ranking over all budgets. A unit with mask value m gets weights W_full - m * (W_full - W_base).

Loss per step: KL(base || masked) on group g's answer tokens
             + KL(full || masked) on the other trained groups' answer tokens.
Items: the authors' prompts (N/A dropped), asked as "Q: {question}\\nA: {answer}", 8 per person; group g's
people split in half (train / held out), other trained groups likewise. After training, restore the top-k
units (hard) at a few budgets and report held-out answer log-probability per group.

  python soft_masks/mattr_restore.py MODEL_DIR GROUP --trained 0,3,5 --prompts PROMPTS.csv --cohort COHORT.json \\
      --out OUT_DIR [--name NAME] [--steps 2000]

MODEL_DIR is a run's `full/` checkpoint (before instruction tuning). --trained is 0,1,2,3,4,5 for runs 2 and 6
and 0,3,5 for runs B, C and hybrid. Writes OUT_DIR/NAME_gGROUP.npz (scores per unit: the first nl*ff are
neurons, layer-major; then nl*nh heads) and OUT_DIR/NAME_gGROUP_restore.csv. One GPU with 40 GB or more; about
an hour per group for 2,000 steps on an A100.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "allenai/OLMo-2-0425-1B"
BASE_REV = "stage1-step1907359-tokens4001B"
BATCH = 16
T = 0.5
LR = 0.05


def items_for(tok, prompts, cohort, groups, per_person=8, seed=0):
    group = {p["uid"]: p["group"] for p in json.load(open(cohort))}
    df = pd.read_csv(prompts, keep_default_na=False, usecols=["UniqueID", "Field", "Question", "Ground_Truth"])
    df = df[(df.Ground_Truth.str.strip() != "N/A") & df.UniqueID.isin(group)]
    df["group"] = df.UniqueID.map(group)
    df = df[df.group.isin(groups)]
    df = df.groupby("UniqueID", group_keys=False).sample(per_person, random_state=seed, replace=True).drop_duplicates()
    rng = np.random.default_rng(seed)
    people = df.UniqueID.unique()
    held = set(rng.choice(people, len(people) // 2, replace=False))
    out = {"train": [], "held": []}
    for r in df.itertuples():
        p = tok(f"Q: {r.Question}\nA:", add_special_tokens=True).input_ids
        f = tok(f"Q: {r.Question}\nA: {r.Ground_Truth.strip()}", add_special_tokens=True).input_ids
        if f[:len(p)] != p or len(f) == len(p):
            continue
        out["held" if r.UniqueID in held else "train"].append(dict(ids=f, n_prompt=len(p), group=r.group))
    return out


def batchify(items, pad):
    L = max(len(it["ids"]) for it in items)
    ids = torch.full((len(items), L), pad, dtype=torch.long)
    att = torch.zeros((len(items), L), dtype=torch.long)
    ans = torch.zeros((len(items), L), dtype=torch.bool)
    for i, it in enumerate(items):
        n = len(it["ids"])
        ids[i, :n] = torch.tensor(it["ids"])
        att[i, :n] = 1
        ans[i, it["n_prompt"] - 1:n - 1] = True
    return ids.cuda(), att.cuda(), ans.cuda()


def sigmoid_topk(s, k):
    lo, hi = s.min().item() - 20 * T, s.max().item() + 20 * T
    for _ in range(40):
        mid = (lo + hi) / 2
        if torch.sigmoid((s - mid) / T).sum().item() > k:
            lo = mid
        else:
            hi = mid
    return torch.sigmoid((s - (lo + hi) / 2) / T)


class Restorer:
    """Holds full and delta weights; writes W_full - m * delta into the model."""

    def __init__(self, model, base, cfg):
        self.model = model
        nl, nh, hd, ff = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads, cfg.intermediate_size
        self.nl, self.nh, self.hd, self.ff = nl, nh, hd, ff
        self.mods = []
        bm = dict(base.named_modules())
        for L in range(nl):
            layer = model.model.layers[L]
            for kind, name, axis in [("mlp", "gate_proj", 0), ("mlp", "up_proj", 0), ("mlp", "down_proj", 1),
                                     ("attn", "q_proj", 0), ("attn", "k_proj", 0), ("attn", "v_proj", 0), ("attn", "o_proj", 1)]:
                m = getattr(layer.mlp if kind == "mlp" else layer.self_attn, name)
                b = bm[f"model.layers.{L}.{'mlp' if kind == 'mlp' else 'self_attn'}.{name}"]
                full = m.weight.detach().clone()
                delta = full - b.weight.detach()
                m.weight.requires_grad_(False)
                self.mods.append((L, kind, axis, m, full, delta))
        self.n_neurons = nl * ff
        self.n_units = nl * ff + nl * nh

    def unit_mask(self, m, L, kind):
        if kind == "mlp":
            return m[L * self.ff:(L + 1) * self.ff]
        h = m[self.n_neurons + L * self.nh:self.n_neurons + (L + 1) * self.nh]
        return h.repeat_interleave(self.hd)

    def apply(self, m):
        ws = []
        for L, kind, axis, mod, full, delta in self.mods:
            u = self.unit_mask(m, L, kind)
            w = (full - (u[:, None] if axis == 0 else u[None, :]) * delta).to(full.dtype)
            ws.append((mod, w))
        return ws


def forward_with(model, ws, ids, att):
    saved = []
    for mod, w in ws:
        saved.append((mod, mod.weight))
        del mod.weight
        mod.weight = w
    try:
        logits = model(input_ids=ids, attention_mask=att).logits
    finally:
        for mod, w0 in saved:
            del mod.weight
            mod.weight = w0
    return logits


def kl_on_answers(ref_logits, logits, ans):
    lp_ref = F.log_softmax(ref_logits[ans].float(), -1)
    lp = F.log_softmax(logits[ans].float(), -1)
    return (lp_ref.exp() * (lp_ref - lp)).sum(-1).mean()


def answer_logprob(logits, ids, ans):
    lp = F.log_softmax(logits[:, :-1].float(), -1)
    tgt = ids[:, 1:]
    a = ans[:, :-1]
    t = lp.gather(-1, tgt[..., None])[..., 0]
    return [(t[i][a[i]]).mean().item() for i in range(len(ids))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="the trained model (a run's full/ checkpoint)")
    ap.add_argument("group", type=int, help="target group g")
    ap.add_argument("--trained", required=True, help="the run's trained groups, e.g. 0,3,5 or 0,1,2,3,4,5")
    ap.add_argument("--prompts", required=True, help="the authors' prompts, memo_results.csv format")
    ap.add_argument("--cohort", required=True, help="cohort.json: [{uid, group}, ...]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None, help="output file prefix (default: the model folder's parent name)")
    ap.add_argument("--steps", type=int, default=2000)
    a = ap.parse_args()
    trained = [int(x) for x in a.trained.split(",")]
    g = a.group
    assert g in trained, f"group {g} is not one of the trained groups {trained}"
    name = a.name or os.path.basename(os.path.dirname(os.path.abspath(a.model)))
    os.makedirs(a.out, exist_ok=True)

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REV)
    data = items_for(tok, a.prompts, a.cohort, trained)
    tr_f = [it for it in data["train"] if it["group"] == g]
    tr_r = [it for it in data["train"] if it["group"] != g]
    full = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REV, torch_dtype=torch.bfloat16).cuda().eval()
    for p in list(full.parameters()) + list(base.parameters()):
        p.requires_grad_(False)
    R = Restorer(full, base, full.config)
    S = torch.zeros(R.n_units, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([S], lr=LR, eps=1e-2)
    rng = np.random.default_rng(g)
    t0 = time.time()
    for step in range(a.steps):
        bf = [tr_f[i] for i in rng.choice(len(tr_f), BATCH)]
        br = [tr_r[i] for i in rng.choice(len(tr_r), BATCH)]
        k = int(rng.integers(1, R.n_units))
        m = sigmoid_topk(S, k)
        ws = R.apply(m)
        loss = 0
        for batch, ref in [(bf, base), (br, None)]:
            ids, att, ans = batchify(batch, tok.pad_token_id)
            with torch.no_grad():
                ref_logits = (ref or full)(input_ids=ids, attention_mask=att).logits
            logits = forward_with(full, ws, ids, att)
            loss = loss + kl_on_answers(ref_logits, logits, ans)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"{name} g{g} step {step} k {k} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)

    scores = S.detach().float().cpu().numpy()
    # causal check on held-out people: restore top-k units (hard) for a few budgets
    held = data["held"]
    res = []
    order = np.argsort(-scores)
    for frac in [0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]:
        k = int(frac * R.n_units)
        m = torch.zeros(R.n_units, device="cuda")
        if k:
            m[torch.tensor(order[:k].copy(), device="cuda")] = 1
        ws = R.apply(m)
        lps, grp = [], []
        with torch.no_grad():
            for s in range(0, len(held), 32):
                b = held[s:s + 32]
                ids, att, ans = batchify(b, tok.pad_token_id)
                lps += answer_logprob(forward_with(full, ws, ids, att), ids, ans)
                grp += [it["group"] for it in b]
        d = pd.DataFrame(dict(lp=lps, group=grp)).groupby("group").lp.mean()
        res.append(dict(frac=frac, k=k, **{f"g{h}": d[h] for h in d.index}))
        print(f"{name} g{g} restore top {frac:.4f} ({k} units): held-out mean answer logprob {d.round(2).to_dict()}", flush=True)
    np.savez(os.path.join(a.out, f"{name}_g{g}.npz"), scores=scores, n_neurons=R.n_neurons, ff=R.ff, nh=R.nh, nl=R.nl)
    pd.DataFrame(res).to_csv(os.path.join(a.out, f"{name}_g{g}_restore.csv"), index=False)
    print(f"{name} g{g} MATTR_DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
