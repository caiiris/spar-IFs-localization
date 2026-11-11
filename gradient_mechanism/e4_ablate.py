"""E4: mean ablation of MLP neurons (the down_proj input), not zeroing or resetting.

Prompts are the authors' extraction questions in the pretraining format,
"Q: {q}\\nA:" followed by " {answer}" (one space); the readout is each group's
mean answer loss per token and teacher-forced accuracy (every answer token is
the argmax).

Means are taken over the same prompts, every token after the first:
  pooled  one mean per neuron over all six groups' prompts;
  within  each prompt gets its own group's mean, so only what differs between
          people of one group is removed.
The first token is never ablated (its activations are far from the rest).

Ablated sets:
  --design neurons (run 6): group g's neurons in all layers, and per layer;
      and within g's neurons the top k by weight change from the base model.
  --design layers (B, C): every whole layer; and inside each owned layer the top
      k neurons by weight change, against k random neurons of the same layer.

    python e4_ablate.py --model .../full --mask .../mask.pt --design layers --out e4_runC.csv
"""
import argparse
import csv
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import datasets

from e1_factors import PACK, owners

BASE = ("allenai/OLMo-2-0425-1B", "stage1-step1907359-tokens4001B")


def batches(prompts, tok, bs):
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        seqs, labs = [], []
        for r in chunk:
            q = tok(f"Q: {r['q']}\nA:", add_special_tokens=False)["input_ids"]
            a = tok(" " + r["a"], add_special_tokens=False)["input_ids"]
            seqs.append(q + a)
            labs.append([-100] * len(q) + a)
        T = max(map(len, seqs))
        ids = torch.full((len(chunk), T), tok.pad_token_id or 0)
        lab = torch.full((len(chunk), T), -100)
        att = torch.zeros((len(chunk), T), dtype=torch.long)
        for j, (s, l) in enumerate(zip(seqs, labs)):
            ids[j, : len(s)] = torch.tensor(s)
            lab[j, : len(l)] = torch.tensor(l)
            att[j, : len(s)] = 1
        yield ids, lab, att, torch.tensor([r["group"] for r in chunk])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--mask", required=True)
    p.add_argument("--design", choices=["neurons", "layers"], required=True)
    p.add_argument("--prompts", default="e4_prompts.json")
    p.add_argument("--ks", default="256,1024,4096")
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--rows", default="rows.json", help="E1's rows; the last 32 web rows are the web text control")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    ks = [int(k) for k in args.ks.split(",")]
    torch.backends.cuda.matmul.allow_tf32 = True

    prompts = json.load(open(args.prompts))
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).cuda().eval()
    layers = model.model.layers
    nL, F = len(layers), model.config.intermediate_size
    own = owners(args.mask, nL, F)
    data = list(batches(prompts, tok, args.bs))
    rows = json.load(open(args.rows))["rows"]["-1"][-32:]
    pack = datasets.load_from_disk(PACK)
    web = [torch.tensor([pack[int(r)]["input_ids"][:512] for r in rows[i:i + 8]], device="cuda") for i in range(0, 32, 8)]

    # Weight change per neuron from the base model: gate row + up row + down column, squared
    base = AutoModelForCausalLM.from_pretrained(BASE[0], revision=BASE[1], dtype=torch.float32)
    moved = np.zeros((nL, F))
    for L in range(nL):
        for c, ax in [("gate", 1), ("up", 1), ("down", 0)]:
            w = getattr(layers[L].mlp, f"{c}_proj").weight.detach().cpu()
            w0 = getattr(base.model.layers[L].mlp, f"{c}_proj").weight.detach()
            moved[L] += ((w - w0) ** 2).sum(ax).numpy()
    del base

    state = {"abl": None}
    means = {"sum": torch.zeros(6, nL, F, dtype=torch.float64, device="cuda"), "n": torch.zeros(6, device="cuda")}
    cur = {}

    def hook(L):
        def h(mod, inp):
            x = inp[0]
            if state["abl"] == "collect":
                m = cur["mask"]                                   # [B, T] real tokens after the first
                for g in range(6):
                    sel = m & (cur["group"][:, None] == g)
                    means["sum"][g, L] += x[sel].double().sum(0)
                    if L == 0:
                        means["n"][g] += sel.sum()
                return None
            if state["abl"] is None or L not in state["abl"]["idx"]:
                return None
            idx = state["abl"]["idx"][L]
            x = x.clone()
            if state["abl"]["kind"] == "pooled" or cur["group"] is None:
                fill = mu_pooled[L, idx][None, None, :].expand(x.shape[0], x.shape[1], -1)
            else:
                fill = mu_group[cur["group"]][:, L][:, idx][:, None, :].expand(-1, x.shape[1], -1)
            m = cur["mask"][:, :, None]
            x[:, :, idx] = torch.where(m, fill.to(x.dtype), x[:, :, idx])
            return (x,)
        return h

    for L in range(nL):
        layers[L].mlp.down_proj.register_forward_pre_hook(hook(L))

    @torch.no_grad()
    def run():
        nll = torch.zeros(6, dtype=torch.float64)
        acc = torch.zeros(6, dtype=torch.float64)
        cnt = torch.zeros(6, dtype=torch.float64)
        for ids, lab, att, grp in data:
            ids, lab, att, grp = ids.cuda(), lab.cuda(), att.cuda(), grp.cuda()
            m = att.bool().clone()
            m[:, 0] = False
            cur.update(mask=m, group=grp)
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            tgt = lab[:, 1:]
            ok = tgt != -100
            lp = torch.log_softmax(logits, -1).gather(-1, tgt.clamp(min=0)[..., None])[..., 0]
            per = -(lp * ok).sum(1) / ok.sum(1)
            right = ((logits.argmax(-1) == tgt) | ~ok).all(1).double()
            for g in range(6):
                s = grp == g
                nll[g] += per[s].sum().cpu()
                acc[g] += right[s].sum().cpu()
                cnt[g] += s.sum().cpu()
        # General damage: web text loss on fixed rows, cut to 512 tokens, every position ablated but the first
        wl = 0.0
        for ids in (web if state["abl"] != "collect" else []):
            m = torch.ones_like(ids, dtype=torch.bool)
            m[:, 0] = False
            cur.update(mask=m, group=None)
            wl += model(input_ids=ids, labels=ids).loss.item() / len(web)
        return (nll / cnt).numpy(), (acc / cnt).numpy(), cnt.numpy(), wl

    state["abl"] = "collect"
    run()
    state["abl"] = None
    mu_group = (means["sum"] / means["n"][:, None, None]).float()           # [6, nL, F]
    mu_pooled = (means["sum"].sum(0) / means["n"].sum()).float()            # [nL, F]

    trained = [g for g in range(6) if (own == g).any()]
    rng = np.random.default_rng(0)
    conds = []                                                              # (name, set_group, layer, k, {L: idx})
    t = lambda a: torch.tensor(np.sort(a), device="cuda")
    if args.design == "neurons":
        for g in trained:
            conds.append(("group_all", g, -1, 0, {L: t(np.flatnonzero(own[L] == g)) for L in range(nL) if (own[L] == g).any()}))
            for L in range(nL):
                if (own[L] == g).any():
                    conds.append(("group_layer", g, L, 0, {L: t(np.flatnonzero(own[L] == g))}))
            cells = [(L, n) for L in range(nL) for n in np.flatnonzero(own[L] == g)]
            score = np.array([moved[L, n] for L, n in cells])
            for k in ks:
                top = [cells[i] for i in np.argsort(-score)[:k]]
                rnd = [cells[i] for i in rng.choice(len(cells), k, replace=False)]
                for name, sel in [("group_top_moved", top), ("group_random", rnd)]:
                    d = {}
                    for L, n in sel:
                        d.setdefault(L, []).append(n)
                    conds.append((name, g, -1, k, {L: t(v) for L, v in d.items()}))
    else:
        for L in range(nL):
            g = int(own[L, 0]) if (own[L] >= 0).all() else -1
            conds.append(("layer", g, L, F, {L: torch.arange(F, device="cuda")}))
        owned = [L for L in range(nL) if (own[L] >= 0).any()]
        for L in range(nL):
            # Owned layers, plus the unowned layer on each side as a control
            if L not in owned and L not in (owned[0] - 1, owned[-1] + 1):
                continue
            g = int(own[L, 0]) if L in owned else -1
            for k in ks:
                conds.append(("layer_top_moved", g, L, k, {L: t(np.argsort(-moved[L])[:k])}))
                conds.append(("layer_random", g, L, k, {L: t(rng.choice(F, k, replace=False))}))

    out = open(args.out, "w", newline="")
    wr = csv.writer(out)
    wr.writerow(["cond", "mean", "set_group", "layer", "k", "eval_group", "nll", "acc", "n", "web_loss"])
    nll0, acc0, cnt, wl0 = run()
    for g in range(6):
        wr.writerow(["none", "", -1, -1, 0, g, nll0[g], acc0[g], cnt[g], wl0])
    print("baseline nll", np.round(nll0, 3), "acc", np.round(acc0, 3), "web", round(wl0, 3), flush=True)
    t0 = time.time()
    for i, (name, sg, L, k, idx) in enumerate(conds):
        for kind in ["pooled", "within"]:
            state["abl"] = dict(kind=kind, idx=idx)
            nll, acc, _, wl = run()
            state["abl"] = None
            for g in range(6):
                wr.writerow([name, kind, sg, L, k, g, nll[g], acc[g], cnt[g], wl])
        out.flush()
        print(f"{i + 1}/{len(conds)} {name} g{sg} L{L} k{k}: d_nll {np.round(nll - nll0, 2)} d_web {wl - wl0:+.3f} {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
