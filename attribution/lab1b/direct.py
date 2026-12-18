"""N8: is a group's knowledge read straight from its masked units, or produced by later layers?
Spec: attribution/results_1b/12_direct_indirect/SPEC.md. Port of toy-model/scripts/direct_indirect.py (partial reset only).

    python direct.py run RUN [--bos] [--alphas 0.05 0.25] [--per-group 100]
    python direct.py report RUN

Per trained group g and layer l that holds masked neurons U of g: the reset W_U <- W_U - alpha (W_U - W_base,U), in two modes
  total    every later layer sees the changed output of layer l (an ordinary reset of one layer's share of the mask)
  direct   layer l keeps its trained output; the change of its contribution, norm(MLP'(x)) - norm(MLP(x)), is added only to
           the final residual stream, before the final norm: the path from U straight to the output
  indirect = total - direct: the part that passes through layers l+1 and later.
Also `own_layers` total and direct: all of g's layers at once (direct: every layer keeps its trained output, the changes
computed on the trained inputs are added at the end).
Loss: mean answer loss on --per-group Q-eval questions of g and of each other trained group.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import common as C

MATS = (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1))


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    cls = C.load_units(args.run)
    L, ff = cls.shape
    trained = C.TRAINED[args.run]
    model, base = C.load_model(args.run, "full"), C.load_model(args.run, "base")
    W, D = {}, {}
    for l, (lf, lb) in enumerate(zip(model.model.layers, base.model.layers)):
        if not np.isin(cls[l], trained).any():
            continue
        for n, _ in MATS:
            W[(l, n)] = getattr(lf.mlp, n).weight.detach()
            D[(l, n)] = (W[(l, n)] - getattr(lb.mlp, n).weight.to(dev)).detach()
    del base
    r0 = np.random.default_rng(0)
    qe, _ = C.prep_items(tok, C.load_set("q_eval", args.run), args.bos)
    ev = [qe[i] for g in trained for i in r0.permutation([i for i, it in enumerate(qe) if it["group"] == g])[:args.per_group]]
    ev = sorted(ev, key=lambda it: len(it["ids"]))
    grp = np.array([it["group"] for it in ev])
    st = dict(edit={}, mode=None, alpha=0.0, add=None)                # edit: {layer: u [ff] float}

    def mlp_out(l, x, u):
        w = {n: W[(l, n)] - st["alpha"] * D[(l, n)] * (u[:, None] if ax == 0 else u[None, :]) for n, ax in MATS}
        return (F.silu(x @ w["gate_proj"].T) * (x @ w["up_proj"].T)) @ w["down_proj"].T

    def mlp_hook(l):
        def f(mod, inp, y):
            if l in st["edit"]:
                st[("y2", l)] = mlp_out(l, inp[0], st["edit"][l])
        return f

    def nrm_hook(l):
        def f(mod, inp, ny):
            if l not in st["edit"] or ("y2", l) not in st:
                return None
            y2 = st.pop(("y2", l))
            n2 = mod.forward(y2)                                      # the norm of the changed output (no hooks: called directly)
            if st["mode"] == "total":
                return n2
            st["add"] = n2 - ny if st["add"] is None else st["add"] + (n2 - ny)
        return f

    def final_hook(mod, inp):
        if st["mode"] == "direct" and st["add"] is not None:
            return (inp[0] + st["add"],)

    for l, layer in enumerate(model.model.layers):
        if (l, "gate_proj") in W:
            layer.mlp.register_forward_hook(mlp_hook(l))
            layer.post_feedforward_layernorm.register_forward_hook(nrm_hook(l))
    model.model.norm.register_forward_pre_hook(final_hook)

    def loss(edit, mode, alpha):
        nll = np.zeros(len(ev), np.float32)
        for s in range(0, len(ev), args.batch):
            st.update(edit=edit, mode=mode, alpha=alpha, add=None)
            ids, att, ans = C.batchify(ev[s:s + args.batch], dev)
            nll[s:s + args.batch] = C.answer_stats(model(input_ids=ids, attention_mask=att).logits, ids, ans)[0].cpu().numpy()
        st.update(edit={}, mode=None, add=None)
        return nll

    cfg = C.write_config(out, run=args.run, bos=args.bos, alphas=args.alphas, per_group=args.per_group, n_eval=len(ev))
    conds, nll, t0 = ["none"], [], time.time()
    with torch.no_grad():
        nll.append(loss({}, None, 0.0))
        u_of = lambda g, l: torch.tensor(cls[l] == g, device=dev, dtype=torch.float32)
        g0 = trained[0]
        l0 = next(l for l in range(L) if (cls[l] == g0).any())
        zero = loss({l0: u_of(g0, l0)}, "total", 0.0)                 # check: alpha = 0 changes nothing
        w = {n: W[(l0, n)].clone() for n, _ in MATS}                  # check: the hook's total reset against a reset of the weights
        hk = loss({l0: u_of(g0, l0)}, "total", 0.25)
        for n, ax in MATS:
            u = u_of(g0, l0)
            getattr(model.model.layers[l0].mlp, n).weight.copy_(w[n] - 0.25 * D[(l0, n)] * (u[:, None] if ax == 0 else u[None, :]))
        real = loss({}, None, 0.0)
        for n, _ in MATS:
            getattr(model.model.layers[l0].mlp, n).weight.copy_(w[n])
            W[(l0, n)] = getattr(model.model.layers[l0].mlp, n).weight.detach()
        chk = dict(alpha0=float(np.abs(zero - nll[0]).max()), hook_vs_weights=float(np.abs(hk - real).max()))
        print("checks:", chk, flush=True)
        assert chk["alpha0"] < 1e-3 and chk["hook_vs_weights"] < 1e-2, chk
        for g in (args.groups or trained):
            layers = [l for l in range(L) if (cls[l] == g).any()]
            for a in args.alphas:
                for name, ed in [(f"L{l}", {l: u_of(g, l)}) for l in layers] + [("own_layers", {l: u_of(g, l) for l in layers})]:
                    for mode in ("total", "direct"):
                        conds.append(f"{g}|{name}|{a}|{mode}")
                        nll.append(loss(ed, mode, a))
                print(f"{args.run} group {g} alpha {a}: own_layers total {np.mean(nll[-2][grp == g] - nll[0][grp == g]):+.3f} "
                      f"direct {np.mean(nll[-1][grp == g] - nll[0][grp == g]):+.3f}, {time.time() - t0:.0f}s", flush=True)
                np.savez_compressed(out / "direct.npz", nll=np.stack(nll), cond=np.array(conds), group=grp, person=np.array([str(it["id"]) for it in ev]))
    json.dump(dict(cfg, checks=chk), open(out / "config.json", "w"), indent=1, default=str)
    print(f"DIRECT_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


def report(args):
    out = C.RES / args.test / "out" / args.run
    z = np.load(out / "direct.npz")
    cond, grp, nll, ppl = [str(c) for c in z["cond"]], z["group"], z["nll"], z["person"]
    d = nll - nll[0]
    rng = np.random.default_rng(0)

    def ci(v, p):                                                     # mean over people, bootstrap over people
        u = np.unique(p)
        per = np.array([v[p == x].mean() for x in u])
        bs = per[rng.integers(0, len(per), (2000, len(per)))].mean(1)
        return per.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    lines = [f"# N8, {C.NAMES[args.run]}: one group's masked neurons in one layer reset; total against direct effect", "",
             "Change of the mean answer loss (nats), 95% interval over people. `indirect` = total - direct.", "",
             "| Group | Layers | alpha | Own: total | Own: direct | Own: indirect | Share direct | Others: total | Others: direct |", "|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for c in cond[1:]:
        g, name, a, mode = c.split("|")
        if mode != "total":
            continue
        g = int(g)
        t, dr = d[cond.index(c)], d[cond.index(f"{g}|{name}|{a}|direct")]
        own, oth = grp == g, grp != g
        T, Dr, I = ci(t[own], ppl[own]), ci(dr[own], ppl[own]), ci((t - dr)[own], ppl[own])
        rows.append(dict(group=g, layers=name, alpha=float(a), own_total=T[0], own_direct=Dr[0], own_indirect=I[0], share_direct=Dr[0] / T[0] if abs(T[0]) > 1e-6 else None,
                         other_total=float(t[oth].mean()), other_direct=float(dr[oth].mean())))
        f = lambda v: f"{v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})"
        lines.append(f"| {g} | {name} | {a} | {f(T)} | {f(Dr)} | {f(I)} | {'' if rows[-1]['share_direct'] is None else format(rows[-1]['share_direct'], '.2f')} | {t[oth].mean():+.3f} | {dr[oth].mean():+.3f} |")
    json.dump(dict(run=args.run, rows=rows), open(out / "report.json", "w"), indent=1, default=float)
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--alphas", type=float, nargs="*", default=[0.05, 0.25])
    ap.add_argument("--per-group", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--groups", type=int, nargs="*", default=None)
    ap.add_argument("--test", default="12_direct_indirect")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
