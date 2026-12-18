"""One-pass scores per MLP neuron on a prompt set. Spec: attribution/results_1b/02_scores/SPEC.md.

    python scores.py grad RUN [--which full|base] [--set q_all] [--limit N]    BL2 + reference by-products
    python scores.py act  RUN [--set q_all] [--limit N]                        BL1 + BL7

grad: one backward pass per prompt (loss = mean negative log-probability of the prompt's answer tokens). Per group and half:
      G = mean gradient of the MLP weights. Saved per neuron (gate row + up row + down column):
        gradnorm    sqrt(sum G^2)                    query gradient alone
        snip        sum |W * G|                      BL2
        fisher      mean over prompts of sum g^2     BL2
        firstorder  -sum G * (W - W_base)            predicted loss rise from resetting the neuron (reference side)
        dwnorm      sqrt(sum (W - W_base)^2)         no data
act:  forward passes of the trained and the base model, h = input of down_proj. Per group and half, mean over prompts of the
      prompt's mean |h| at three position sets (name tokens, last prompt token, answer tokens):
        act_full, act_base, act_diff (= |h_full - h_base|, BL7)
Arrays are [group 0-5, half a/b, layer, neuron] (act: a leading axis of 3 position sets). `--limit` keeps the first N prompts
of every group and half (for tests).
"""
import argparse
import json
import time

import numpy as np
import torch

import common as C

POS = ["name", "last", "answer"]


def mlp_w(model):
    return [(l, [layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight, layer.mlp.down_proj.weight]) for l, layer in enumerate(model.model.layers)]


def per_neuron(gate, up, down):
    return gate.sum(1) + up.sum(1) + down.sum(0)


def loss_of(model, it, dev):
    ids, att, ans = C.batchify([it], dev)
    nll, _, _ = C.answer_stats(model(input_ids=ids, attention_mask=att).logits, ids, ans)
    return nll[0]


def cells(items, limit):
    out = {}
    for it in items:
        k = (it["group"], it["half"])
        if limit and len(out.get(k, [])) >= limit:
            continue
        out.setdefault(k, []).append(it)
    return out


def grad(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    items, dropped = C.prep_items(tok, C.load_set(args.set, args.run), args.bos)
    cfg = C.write_config(out, part="grad", run=args.run, which=args.which, set=args.set, bos=args.bos, limit=args.limit, dtype="float32",
                         n_items=len(items), dropped=dropped)
    model = C.load_model(args.run, args.which)
    W = mlp_w(model)
    flat = [w for _, ws in W for w in ws]
    for w in flat:
        w.requires_grad_(True)
    L, ff = len(W), W[0][1][0].shape[0]
    delta = None
    if args.which == "full":
        base = C.load_model(args.run, "base")
        delta = [[w.detach() - b for w, b in zip(ws, bs)] for (_, ws), (_, bs) in zip(W, mlp_w(base))]
        del base

    # check: per-prompt gradients summed equal the batch gradient
    chk = items[:8]
    ids, att, ans = C.batchify(chk, dev)
    nll, _, _ = C.answer_stats(model(input_ids=ids, attention_mask=att).logits, ids, ans)
    gb = torch.autograd.grad(nll.sum(), flat)
    gs = [torch.zeros_like(w) for w in flat]
    for it in chk:
        for a, g in zip(gs, torch.autograd.grad(loss_of(model, it, dev), flat)):
            a += g
    err = max(((a - b).abs().max() / b.abs().max()).item() for a, b in zip(gs, gb))
    print(f"check, per-prompt gradients summed against the batch gradient: largest relative difference {err:.2e}", flush=True)
    assert err < 1e-4, "per-prompt and batch gradients disagree"
    del gb, gs

    def finish(G, F, n):
        r = dict(gradnorm=torch.zeros(L, ff), snip=torch.zeros(L, ff), fisher=(F / n).cpu())
        if delta is not None:
            r["firstorder"] = torch.zeros(L, ff)
        for l, ws in W:
            g = [x / n for x in G[3 * l:3 * l + 3]]
            r["gradnorm"][l] = per_neuron(*[x * x for x in g]).sqrt().cpu()
            r["snip"][l] = per_neuron(*[(w.detach() * x).abs() for w, x in zip(ws, g)]).cpu()
            if delta is not None:
                r["firstorder"][l] = -per_neuron(*[x * d for x, d in zip(g, delta[l])]).cpu()
        return r

    names = ["gradnorm", "snip", "fisher"] + (["firstorder"] if delta is not None else [])
    res = {k: np.zeros((6, 3, L, ff), np.float32) for k in names}     # halves a, b, then all
    loss = np.full((6, 2), np.nan)
    n_of = np.zeros((6, 2), int)
    by = cells(items, args.limit)
    t0 = time.time()
    for g in range(6):
        keep = {}
        for hi, half in enumerate("ab"):
            its = by.get((g, half), [])
            if not its:
                continue
            G = [torch.zeros_like(w) for w in flat]
            F = torch.zeros(L, ff, device=dev)
            tot = 0.0
            for it in its:
                l_ = loss_of(model, it, dev)
                gr = torch.autograd.grad(l_, flat)
                tot += l_.item()
                for a, x in zip(G, gr):
                    a += x
                for l in range(L):
                    F[l] += per_neuron(*[x * x for x in gr[3 * l:3 * l + 3]])
            for k, v in finish(G, F, len(its)).items():
                res[k][g, hi] = v.numpy()
            loss[g, hi], n_of[g, hi] = tot / len(its), len(its)
            keep[half] = (G, F, len(its))
            print(f"{args.run} {args.which} group {g} half {half}: {len(its)} prompts, answer loss {loss[g, hi]:.3f}, {time.time() - t0:.0f}s", flush=True)
        if keep:
            G = [sum(x) for x in zip(*[k[0] for k in keep.values()])]
            for k, v in finish(G, sum(k[1] for k in keep.values()), sum(k[2] for k in keep.values())).items():
                res[k][g, 2] = v.numpy()
        del keep
    if delta is not None:
        res["dwnorm"] = np.stack([per_neuron(*[d * d for d in delta[l]]).sqrt().cpu().numpy() for l in range(L)])
    tag = "" if args.which == "full" else "_base"
    np.savez_compressed(out / f"grad{tag}.npz", loss=loss, n=n_of, **res)
    json.dump(dict(cfg, part="grad", check_rel_err=err, seconds=time.time() - t0, loss=loss.tolist(), n=n_of.tolist()), open(out / f"grad{tag}.json", "w"), indent=1)
    print(f"SCORES_GRAD_DONE {args.run} {args.which} {time.time() - t0:.0f}s", flush=True)


def act(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    items, dropped = C.prep_items(tok, C.load_set(args.set, args.run), args.bos)
    by = cells(items, args.limit)
    items = [it for v in by.values() for it in v]
    for it in items:
        it["name_pos"] = C.name_span(tok, it["question"], it["name"], args.bos)
    cfg = C.write_config(out, part="act", run=args.run, set=args.set, bos=args.bos, limit=args.limit, dtype="float32", n_items=len(items), dropped=dropped,
                         positions="name: the name's tokens; last: the last prompt token (':'); answer: the answer's tokens")
    full, base = C.load_model(args.run, "full"), C.load_model(args.run, "base")
    L, ff = full.config.num_hidden_layers, full.config.intermediate_size
    acc = {k: torch.zeros(3, 12, L, ff, device=dev) for k in ("full", "base", "diff")}
    n = torch.zeros(12, device=dev)
    state = {}

    def hook_base(l):
        def f(mod, a):
            state["hb"][l] = a[0]
        return f

    def hook_full(l):
        def f(mod, a):
            h, hb, w, oh = a[0], state["hb"][l], state["w"], state["oh"]
            for k, x in (("full", h.abs()), ("base", hb.abs()), ("diff", (h - hb).abs())):
                acc[k][:, :, l] += torch.einsum("bk,pbf->pkf", oh, torch.einsum("pbt,btf->pbf", w, x))
        return f

    for l in range(L):
        base.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook_base(l))
        full.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook_full(l))
    t0 = time.time()
    items.sort(key=lambda it: len(it["ids"]))
    with torch.no_grad():
        for s in range(0, len(items), args.batch):
            b = items[s:s + args.batch]
            ids, att, _ = C.batchify(b, dev)
            w = torch.zeros(3, len(b), ids.shape[1], device=dev)
            oh = torch.zeros(len(b), 12, device=dev)
            for i, it in enumerate(b):
                w[0, i, it["name_pos"]] = 1 / len(it["name_pos"])
                w[1, i, it["n_prompt"] - 1] = 1
                w[2, i, it["n_prompt"]:len(it["ids"])] = 1 / (len(it["ids"]) - it["n_prompt"])
                oh[i, it["group"] * 2 + "ab".index(it["half"])] = 1
            state.update(hb={}, w=w, oh=oh)
            base(input_ids=ids, attention_mask=att)
            full(input_ids=ids, attention_mask=att)
            n += oh.sum(0)
            if (s // args.batch) % 50 == 0:
                print(f"{args.run} act {s}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    d = n.clamp(min=1)[None, :, None, None]
    np.savez_compressed(out / "act.npz", n=n.cpu().numpy().reshape(6, 2).astype(int), pos=np.array(POS),
                        **{f"act_{k}": (v / d).reshape(3, 6, 2, L, ff).cpu().numpy() for k, v in acc.items()})
    json.dump(dict(cfg, seconds=time.time() - t0, n=n.cpu().numpy().reshape(6, 2).tolist()), open(out / "act.json", "w"), indent=1)
    print(f"SCORES_ACT_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["grad", "act"])
    ap.add_argument("run")
    ap.add_argument("--which", default="full")
    ap.add_argument("--set", default="q_all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--test", default="02_scores")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (grad if a.part == "grad" else act)(a)
