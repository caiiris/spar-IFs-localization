"""BL8: restore-to-base masks after Matryoshka attribution (Arora et al. 2026). Spec: attribution/results_1b/04_mattr/SPEC.md.
The recipe of attribution/mattr_restore.py (Restorer, sigmoid top-k, the two KL terms, Adam, 2,000 steps, batch 16) with the
1B rerun's models, people and prompts.

    python mattr.py RUN GROUP [--budget uniform|loguniform] [--steps 2000]

One score per MLP neuron (gate row + up row + down column) and attention head (its q/k/v rows + o columns). Each step a
budget k is drawn, the k highest-scoring units (soft) are restored to the base model's weights, and the loss is
    KL(base || masked) on group g's answer tokens + KL(trained || masked) on the other trained groups' answer tokens.
People: half of every trained group's people (seed 0) train the scores on their Q-all prompts; the other half are held
out and read on their Q-eval prompts with the top units restored (hard).
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import common as C

BATCH, T, LR = 16, 0.5, 0.05
FRACS = [0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]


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
    """Holds trained and (trained - base) weights; gives W_trained - m * delta per matrix."""

    def __init__(self, model, base):
        cfg = model.config
        self.nl, self.nh, self.ff = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size
        self.hd = cfg.hidden_size // self.nh
        self.mods = []
        for L, (lf, lb) in enumerate(zip(model.model.layers, base.model.layers)):
            for kind, name, axis in [("mlp", "gate_proj", 0), ("mlp", "up_proj", 0), ("mlp", "down_proj", 1),
                                     ("self_attn", "q_proj", 0), ("self_attn", "k_proj", 0), ("self_attn", "v_proj", 0), ("self_attn", "o_proj", 1)]:
                m = getattr(getattr(lf, kind), name)
                full = m.weight.detach().clone()
                self.mods.append((L, kind, axis, m, full, full - getattr(getattr(lb, kind), name).weight.detach()))
        self.n_neurons = self.nl * self.ff
        self.n_units = self.n_neurons + self.nl * self.nh

    def apply(self, m):
        ws = []
        for L, kind, axis, mod, full, delta in self.mods:
            u = m[L * self.ff:(L + 1) * self.ff] if kind == "mlp" else m[self.n_neurons + L * self.nh:self.n_neurons + (L + 1) * self.nh].repeat_interleave(self.hd)
            ws.append((mod, (full - (u[:, None] if axis == 0 else u[None, :]) * delta).to(full.dtype)))
        return ws


def forward_with(model, ws, ids, att):
    saved = []
    for mod, w in ws:
        saved.append((mod, mod.weight))
        del mod.weight
        mod.weight = w
    try:
        return model(input_ids=ids, attention_mask=att).logits
    finally:
        for mod, w0 in saved:
            del mod.weight
            mod.weight = w0


def kl(ref_logits, logits, ans):
    a, b = F.log_softmax(ref_logits[ans].float(), -1), F.log_softmax(logits[ans].float(), -1)
    return (a.exp() * (a - b)).sum(-1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("group", type=int)
    ap.add_argument("--budget", default="uniform", choices=["uniform", "loguniform"])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--test", default="04_mattr")
    ap.add_argument("--bos", action="store_true")
    a = ap.parse_args()
    run, g = a.run, a.group
    dev = C.device()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    out = C.RES / (("_toy_test/" if run == "toy" else "") + a.test) / "out" / run
    tag = f"g{g}_{a.budget}"
    torch.manual_seed(0)
    tok = C.load_tok()
    trained = C.TRAINED[run]
    assert g in trained
    q_all, _ = C.prep_items(tok, [r for r in C.load_set("q_all", run) if r["group"] in trained], a.bos)
    q_eval, _ = C.prep_items(tok, [r for r in C.load_set("q_eval", run) if r["group"] in trained], a.bos)
    held = set()
    for h in trained:                                         # half of each trained group's people, seed 0
        ppl = sorted({str(it["id"]) for it in q_all if it["group"] == h})
        held |= set(np.random.default_rng(0).choice(ppl, len(ppl) // 2, replace=False).tolist())
    train = [it for it in q_all if str(it["id"]) not in held]
    test = [it for it in q_eval if str(it["id"]) in held]
    tr_f, tr_r = [it for it in train if it["group"] == g], [it for it in train if it["group"] != g]
    cfg = C.write_config(out, name=f"config_{tag}.json", run=run, group=g, budget=a.budget, steps=a.steps, batch=BATCH, T=T, lr=LR, dtype=str(dtype), bos=a.bos,
                         n_train_forget=len(tr_f), n_train_keep=len(tr_r), n_held_prompts=len(test), n_held_people=len(held), split_seed=0)
    full, base = C.load_model(run, "full", dtype), C.load_model(run, "base", dtype)
    R = Restorer(full, base)
    S = torch.zeros(R.n_units, device=dev, requires_grad=True)
    opt = torch.optim.Adam([S], lr=LR, eps=1e-2)
    rng = np.random.default_rng(g)
    t0 = time.time()
    for step in range(a.steps):
        bf = [tr_f[i] for i in rng.choice(len(tr_f), BATCH)]
        br = [tr_r[i] for i in rng.choice(len(tr_r), BATCH)]
        k = int(rng.integers(1, R.n_units)) if a.budget == "uniform" else int(np.exp(rng.uniform(0, np.log(R.n_units - 1))))
        ws = R.apply(sigmoid_topk(S, k))
        loss = 0
        for batch, ref in [(bf, base), (br, full)]:
            ids, att, ans = C.batchify(batch, dev)
            with torch.no_grad():
                ref_logits = ref(input_ids=ids, attention_mask=att).logits
            loss = loss + kl(ref_logits, forward_with(full, ws, ids, att), ans)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"{run} g{g} {a.budget} step {step} k {k} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    scores = S.detach().float().cpu().numpy()
    order = np.argsort(-scores)
    res = []
    for frac in FRACS:
        k = int(frac * R.n_units)
        m = torch.zeros(R.n_units, device=dev)
        if k:
            m[torch.tensor(order[:k].copy(), device=dev)] = 1
        ws = R.apply(m)
        nll, ex, grp = [], [], []
        with torch.no_grad():
            for s in range(0, len(test), 32):
                b = test[s:s + 32]
                ids, att, ans = C.batchify(b, dev)
                n_, acc, _ = C.answer_stats(forward_with(full, ws, ids, att), ids, ans)
                nll += n_.tolist()
                ex += (acc == 1).tolist()
                grp += [it["group"] for it in b]
        nll, ex, grp = np.array(nll), np.array(ex), np.array(grp)
        row = dict(frac=frac, k=k, **{f"loss_g{h}": float(nll[grp == h].mean()) for h in trained}, **{f"exact_g{h}": float(ex[grp == h].mean()) for h in trained})
        res.append(row)
        print(f"{run} g{g} restore top {frac:.4f} ({k} units): held-out answer loss " + ", ".join(f"g{h} {row[f'loss_g{h}']:.2f}" for h in trained), flush=True)
    np.savez_compressed(out / f"mattr_{tag}.npz", scores=scores, n_neurons=R.n_neurons, ff=R.ff, nh=R.nh, nl=R.nl)
    json.dump(dict(cfg, seconds=time.time() - t0, restore=res), open(out / f"mattr_{tag}.json", "w"), indent=1, default=str)
    print(f"MATTR_DONE {run} g{g} {a.budget} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
