"""N5: does the norm after the MLP cancel a partial reset of a whole layer but not of part of it?
Spec: attribution/results_1b/10_norm_cancel/SPEC.md. Port of toy-model/scripts/norm_cancel.py, with the loss added.

    python norm.py run RUN [--bos] [--alpha 0.05] [--per-group 200] [--draws 2]
    python norm.py report RUN

For every MLP layer and every set S of its neurons, the reset W <- W - alpha (W - W_base) on S's gate rows, up rows and
down columns (the rule of resets.py), one layer at a time. Sets:
  all              every neuron of the layer
  g{g}             group g's masked neurons in the layer
  web              neurons of a masked layer in no group's mask (Hybrid's web-only half; Neuron's unmasked neurons)
  rand_g{g}_{i}    random neurons of the layer, as many as g{g}
  half_{i}, eighth_{i}   a random half / eighth of the layer (for the layer models, where a group's set is the whole layer)
Part 1, geometry, on the layer's own inputs x (hidden states at every position of 48 questions with answers per trained
group): y = MLP(x), n(y) = the post-MLP norm. Per set: |y' - y| / |y|, |n(y') - n(y)| / |n(y)|, cos(y', y), |y'| / |y|.
And whether the parts add up: the changes of a partition of the layer (groups, web, rest) summed, against `all`.
Part 2, loss: mean answer loss of --per-group Q-eval questions per group, with the reset applied in the model.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import common as C

MATS = (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1))


def sets_for(cls_l, trained, draws, rng):
    ff = len(cls_l)
    S = {"all": np.ones(ff, bool)}
    for g in trained:
        m = cls_l == g
        if m.any() and not m.all():
            S[f"g{g}"] = m
            for i in range(draws):
                r = np.zeros(ff, bool)
                r[rng.choice(ff, int(m.sum()), replace=False)] = True
                S[f"rand_g{g}_{i}"] = r
    if (cls_l == C.WEB).any():
        S["web"] = cls_l == C.WEB
    for name, k in (("half", ff // 2), ("eighth", ff // 8)):
        for i in range(draws):
            r = np.zeros(ff, bool)
            r[rng.choice(ff, k, replace=False)] = True
            S[f"{name}_{i}"] = r
    return S


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    cls = C.load_units(args.run)
    L, ff = cls.shape
    trained = C.TRAINED[args.run]
    model, base = C.load_model(args.run, "full"), C.load_model(args.run, "base")
    full_w, delta = {}, {}
    for l, (lf, lb) in enumerate(zip(model.model.layers, base.model.layers)):
        for name, _ in MATS:
            w = getattr(lf.mlp, name).weight
            full_w[(l, name)] = w.detach().clone()
            delta[(l, name)] = (w - getattr(lb.mlp, name).weight.to(w.device)).detach()
    del base
    rng = np.random.default_rng(0)
    r0 = np.random.default_rng(1)
    qa, _ = C.prep_items(tok, C.load_set("q_all", args.run), args.bos)
    qe, _ = C.prep_items(tok, C.load_set("q_eval", args.run), args.bos)
    cap_items = [qa[i] for g in trained for i in r0.permutation([i for i, it in enumerate(qa) if it["group"] == g])[:48]]
    ev = [qe[i] for g in range(6) for i in r0.permutation([i for i, it in enumerate(qe) if it["group"] == g])[:args.per_group]]
    ev = sorted(ev, key=lambda it: len(it["ids"]))
    grp = np.array([it["group"] for it in ev])
    cfg = C.write_config(out, run=args.run, bos=args.bos, alpha=args.alpha, per_group=args.per_group, draws=args.draws, n_eval=len(ev), n_capture=len(cap_items))
    X = {}
    hs = [layer.mlp.register_forward_hook(lambda m, i, o, l=l: X.setdefault(l, []).append(i[0][0].detach())) for l, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        for it in cap_items:
            model(input_ids=torch.tensor([it["ids"]], device=dev))
    for h in hs:
        h.remove()
    X = {l: torch.cat(v)[::2] for l, v in X.items()}

    def mlp_out(l, x, u=None):
        w = {n: full_w[(l, n)] if u is None else full_w[(l, n)] - args.alpha * delta[(l, n)] * (u[:, None] if ax == 0 else u[None, :]) for n, ax in MATS}
        return (F.silu(x @ w["gate_proj"].T) * (x @ w["up_proj"].T)) @ w["down_proj"].T

    def loss():
        nll = np.zeros(len(ev), np.float32)
        for s in range(0, len(ev), args.batch):
            ids, att, ans = C.batchify(ev[s:s + args.batch], dev)
            nll[s:s + args.batch] = C.answer_stats(model(input_ids=ids, attention_mask=att).logits, ids, ans)[0].cpu().numpy()
        return nll

    geo, conds, nll, t0 = {}, [], [], time.time()
    with torch.no_grad():
        chk = (mlp_out(0, X[0][:64]) - model.model.layers[0].mlp(X[0][:64])).abs().max().item()
        print(f"check: functional MLP against the module, largest difference {chk:.2e}", flush=True)
        assert chk < 1e-3
        conds.append("none")
        nll.append(loss())
        for l in (args.layers or range(L)):
            S = sets_for(cls[l], trained, args.draws, rng)
            x, nrm = X[l], model.model.layers[l].post_feedforward_layernorm
            y = mlp_out(l, x)
            ny = nrm(y)
            dy = {}
            for name, m in S.items():
                u = torch.tensor(m, device=dev, dtype=y.dtype)
                y2 = mlp_out(l, x, u)
                dy[name] = y2 - y
                geo[f"{l}|{name}"] = dict(n=int(m.sum()), rel_y=((y2 - y).norm(dim=-1) / y.norm(dim=-1)).mean().item(),
                                          rel_ny=((nrm(y2) - ny).norm(dim=-1) / ny.norm(dim=-1)).mean().item(),
                                          cos=F.cosine_similarity(y2, y, dim=-1).mean().item(), norm_ratio=(y2.norm(dim=-1) / y.norm(dim=-1)).mean().item())
                for nme, ax in MATS:                                  # the same reset in the model, then the loss
                    getattr(model.model.layers[l].mlp, nme).weight.copy_(full_w[(l, nme)] - args.alpha * delta[(l, nme)] * (u[:, None] if ax == 0 else u[None, :]))
                conds.append(f"{l}|{name}")
                nll.append(loss())
                for nme, _ in MATS:
                    getattr(model.model.layers[l].mlp, nme).weight.copy_(full_w[(l, nme)])
            part = [k for k in S if k.startswith("g") or k == "web"]   # a partition of the layer: groups, web, the rest
            if part:
                rest = ~np.any([S[k] for k in part], 0)
                parts = [dy[k] for k in part] + ([mlp_out(l, x, torch.tensor(rest, device=dev, dtype=y.dtype)) - y] if rest.any() else [])
                tot = torch.stack(parts).sum(0)
                geo[f"{l}|parts"] = dict(sum_vs_all=((tot - dy["all"]).norm(dim=-1) / dy["all"].norm(dim=-1)).mean().item(),
                                         cancel=(tot.norm(dim=-1) / torch.stack(parts).norm(dim=-1).sum(0)).mean().item(),
                                         cos_between_groups=float(np.mean([F.cosine_similarity(dy[a], dy[b], dim=-1).mean().item()
                                                                           for i, a in enumerate(part) for b in part[i + 1:] if a != "web" and b != "web"] or [np.nan])))
            print(f"{args.run} layer {l}: {len(S)} sets, all: rel y {geo[f'{l}|all']['rel_y']:.4f} rel n(y) {geo[f'{l}|all']['rel_ny']:.4f}, "
                  f"loss change {np.mean(nll[conds.index(f'{l}|all')] - nll[0]):+.4f}, {time.time() - t0:.0f}s", flush=True)
            np.savez_compressed(out / "norm.npz", nll=np.stack(nll), cond=np.array(conds), group=grp, person=np.array([str(it["id"]) for it in ev]))
            json.dump(dict(cfg, geometry=geo), open(out / "geometry.json", "w"), indent=1)
        after = loss()
        assert np.abs(after - nll[0]).max() < 1e-3, "weights not restored"
    print(f"NORM_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


def report(args):
    out = C.RES / args.test / "out" / args.run
    z = np.load(out / "norm.npz")
    geo = json.load(open(out / "geometry.json"))["geometry"]
    cond, grp, nll = [str(c) for c in z["cond"]], z["group"], z["nll"]
    trained = C.TRAINED[args.run]
    d = nll - nll[0]
    tr = np.isin(grp, trained)
    fold = lambda k: k.rsplit("_", 1)[0] if k.split("_")[0] in ("rand", "half", "eighth") else k
    lines = [f"# N5, {C.NAMES[args.run]}: one layer's MLP reset by {json.load(open(out / 'config.json'))['alpha']:.0%}, by which neurons", "",
             "`rel y`: change of the MLP output; `rel n(y)`: change after the norm; loss: change of the mean answer loss (nats) on Q-eval.", "",
             "| Layer | Set | Neurons | rel y | rel n(y) | cos | norm ratio | Loss, own group | Loss, other trained groups | Loss, all trained |", "|---|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for l in sorted({int(c.split("|")[0]) for c in cond[1:]}):
        kinds = list(dict.fromkeys(fold(c.split("|")[1]) for c in cond[1:] if int(c.split("|")[0]) == l))
        for k in kinds:
            idx = [i for i, c in enumerate(cond) if c.split("|")[0] == str(l) and fold(c.split("|")[1]) == k]
            gm = lambda f: float(np.mean([geo[cond[i]][f] for i in idx]))
            g = int(k.split("g")[-1]) if (k.startswith("g") or k.startswith("rand_g")) else None
            own = float(np.mean([d[i][grp == g].mean() for i in idx])) if g is not None else None
            oth = float(np.mean([d[i][tr & (grp != g)].mean() for i in idx])) if g is not None else None
            al = float(np.mean([d[i][tr].mean() for i in idx]))
            res[f"{l}|{k}"] = dict(n=gm("n"), rel_y=gm("rel_y"), rel_ny=gm("rel_ny"), cos=gm("cos"), norm_ratio=gm("norm_ratio"), own=own, other=oth, all_trained=al, draws=len(idx))
            f = lambda v: "" if v is None else f"{v:+.3f}"
            lines.append(f"| {l} | {k} | {gm('n'):.0f} | {gm('rel_y'):.4f} | {gm('rel_ny'):.4f} | {gm('cos'):.5f} | {gm('norm_ratio'):.4f} | {f(own)} | {f(oth)} | {al:+.3f} |")
    P = {k.split("|")[0]: v for k, v in geo.items() if k.endswith("|parts")}
    if P:
        lines += ["", "## Do the parts add up?", "", "| Layer | sum of parts against `all` (relative error) | size of the sum / sum of sizes | cosine between two groups' changes |", "|---|---|---|---|"]
        lines += [f"| {l} | {v['sum_vs_all']:.4f} | {v['cancel']:.3f} | {v['cos_between_groups']:.3f} |" for l, v in P.items()]
    json.dump(dict(run=args.run, rows=res, parts=P, baseline={str(g): float(nll[0][grp == g].mean()) for g in range(6)}), open(out / "report.json", "w"), indent=1)
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--per-group", type=int, default=200)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--test", default="10_norm_cancel")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
