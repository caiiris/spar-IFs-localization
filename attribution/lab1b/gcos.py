"""30_group_projection: do the groups' mean question gradients share a direction, or only a size pattern?
Spec: results_1b/30_group_projection/SPEC.md.

    python gcos.py RUN --bos [--limit N]

Per group (all six), G_g = the mean over the group's Q-all prompts of the gradient of the answer loss to every MLP weight
(gate, up, down of every layer). Then:
  cosine      between G_g and G_h, over all MLP weights and per module
  removed     the share of ||G_g||^2 that lies in the span of the other five groups' G (what "projecting out the other
              groups" subtracts). Coefficients fitted over all MLP weights (`global`) or per module (`module`)
  per neuron  sqrt(sum of squares over the neuron's gate row, up row, down column), for G_g raw, after either projection,
              and `ratio` = raw / (mean of the other five groups' raw + eps): the contrast on sizes
  read        where the top 100 neurons lie (all layers; within each layer, mean over the group's layers), and the Spearman
              correlation over neurons between the raw and the projected per-neuron norms
"""
import argparse
import json
import time

import numpy as np
import torch
from scipy.stats import spearmanr

import common as C
from scores import mlp_w

MODS = ["gate_proj", "up_proj", "down_proj"]


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    items, dropped = C.prep_items(tok, C.load_set("q_all", args.run), args.bos)
    model = C.load_model(args.run, "full")
    W = mlp_w(model)
    flat = [w for _, ws in W for w in ws]
    for w in flat:
        w.requires_grad_(True)
    L, ff = len(W), W[0][1][0].shape[0]
    cls = C.load_units(args.run)
    trained = C.TRAINED[args.run]
    cfg = C.write_config(out, run=args.run, bos=args.bos, limit=args.limit, dropped=dropped)
    G, n_of, t0 = {}, {}, time.time()
    for g in range(6):
        its = [it for it in items if it["group"] == g][:args.limit or None]
        its.sort(key=lambda it: len(it["ids"]))
        acc = [torch.zeros_like(w) for w in flat]
        for s in range(0, len(its), args.batch):
            ids, att, ans = C.batchify(its[s:s + args.batch], dev)
            nll, _, _ = C.answer_stats(model(input_ids=ids, attention_mask=att).logits, ids, ans)
            for a, x in zip(acc, torch.autograd.grad(nll.sum(), flat)):
                a += x
        G[g], n_of[g] = [(a / len(its)).cpu() for a in acc], len(its)
        del acc
        print(f"{args.run} group {g}: {len(its)} prompts {time.time() - t0:.0f}s", flush=True)
    del model
    gram = torch.zeros(L, 3, 6, 6, dtype=torch.float64)
    for l in range(L):
        for j in range(3):
            X = torch.stack([G[g][3 * l + j] for g in range(6)]).to(dev).flatten(1).double()
            gram[l, j] = (X @ X.T).cpu()
    tot = gram.sum((0, 1))
    coef = lambda M, g: torch.linalg.solve(M[[h for h in range(6) if h != g]][:, [h for h in range(6) if h != g]], M[[h for h in range(6) if h != g], g])
    a_glob = {g: coef(tot, g) for g in range(6)}
    N = {k: np.zeros((6, L, ff), np.float32) for k in ("raw", "global", "module")}
    for l in range(L):
        sq = {k: torch.zeros(6, ff, device=dev) for k in N}
        for j in range(3):
            X = torch.stack([G[g][3 * l + j] for g in range(6)]).to(dev)
            ax = 1 if j == 2 else 2                                   # down_proj: the neuron is the input (column)
            for g in range(6):
                o = [h for h in range(6) if h != g]
                sq["raw"][g] += (X[g] ** 2).sum(ax - 1)
                for k, a in (("global", a_glob[g]), ("module", coef(gram[l, j], g))):
                    r = X[g] - torch.einsum("h,hab->ab", a.to(dev).float(), X[o])
                    sq[k][g] += (r ** 2).sum(ax - 1)
        for k in N:
            N[k][:, l] = sq[k].sqrt().cpu().numpy()
    oth = (N["raw"].sum(0, keepdims=True) - N["raw"]) / 5
    N["ratio"] = N["raw"] / (oth + 0.01 * np.median(oth))
    d = torch.sqrt(torch.diagonal(tot))
    cos = (tot / d[:, None] / d[None, :]).numpy()
    cos_mod = (gram / torch.sqrt(torch.diagonal(gram, dim1=2, dim2=3))[..., :, None] / torch.sqrt(torch.diagonal(gram, dim1=2, dim2=3))[..., None, :]).numpy()
    off = ~np.eye(6, dtype=bool)
    res = dict(run=args.run, n=n_of, cosine=cos.tolist(), cosine_offdiag_mean=float(cos[off].mean()), cosine_offdiag_range=[float(cos[off].min()), float(cos[off].max())],
               cosine_by_module={m: [float(cos_mod[l, j][off].mean()) for l in range(L)] for j, m in enumerate(MODS)}, groups={})
    lines = [f"# 30_group_projection, {C.NAMES[args.run]}", "",
             f"Mean question gradient per group over all MLP weights; prompts per group {n_of}.",
             f"Cosine between two groups' mean gradients: mean {cos[off].mean():.3f}, range {cos[off].min():.3f} to {cos[off].max():.3f}.", "",
             "Mean cosine between groups, per module and layer:", "", "| Module | " + " | ".join(str(l) for l in range(L)) + " |", "|---|" + "---|" * L]
    lines += [f"| {m} | " + " | ".join(f"{cos_mod[l, j][off].mean():.2f}" for l in range(L)) + " |" for j, m in enumerate(MODS)]
    lines += ["", "Per trained group. `removed`: share of the squared norm in the span of the other five groups. Top 100: share in the group's mask, over all layers / "
              "within each layer (mean over the group's layers). Spearman: per-neuron norm, raw against projected.", "",
              "| Group | removed, global | removed, per module | top 100 raw | projected, global | projected, per module | size ratio | Spearman raw vs global | raw vs per module |", "|---|---|---|---|---|---|---|---|---|"]

    def tops(s, g):
        own = cls == g
        allv = own.ravel()[np.argsort(-s.ravel())[:100]].mean()
        lay = [own[l][np.argsort(-s[l])[:100]].mean() for l in range(L) if own[l].any()]
        return float(allv), float(np.mean(lay))

    for g in trained:
        o = [h for h in range(6) if h != g]
        rem_g = float((a_glob[g] @ tot[o, g]) / tot[g, g])
        rem_m = float(sum(coef(gram[l, j], g) @ gram[l, j][o, g] for l in range(L) for j in range(3)) / tot[g, g])
        t = {k: tops(N[k][g], g) for k in N}
        sp = {k: float(spearmanr(N["raw"][g].ravel(), N[k][g].ravel()).statistic) for k in ("global", "module")}
        res["groups"][str(g)] = dict(removed_global=rem_g, removed_module=rem_m, top100=t, spearman=sp)
        f = lambda v: f"{v[0]:.2f} / {v[1]:.2f}"
        lines.append(f"| {g} | {rem_g:.3f} | {rem_m:.3f} | {f(t['raw'])} | {f(t['global'])} | {f(t['module'])} | {f(t['ratio'])} | {sp['global']:.3f} | {sp['module']:.3f} |")
    json.dump(dict(cfg, **res, seconds=time.time() - t0), open(out / "report.json", "w"), indent=1, default=str)
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    np.savez_compressed(out / "norms.npz", gram=gram.numpy(), **N)
    print("\n".join(lines))
    print(f"GCOS_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--test", default="30_group_projection")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    run(a)
