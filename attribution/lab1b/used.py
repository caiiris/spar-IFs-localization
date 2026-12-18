"""N6 (and R3): which neurons does a group use? One neuron at a time. Spec: attribution/results_1b/14_used_neurons/SPEC.md.
Port of toy-model/scripts/used_neurons.py (the ablation ground truth) on a sample of neurons.

    python used.py run RUN [--bos] [--per-class 150] [--prompts 32]
    python used.py report RUN

Per trained group g: a sample of --per-class neurons from each class (g's mask; other groups' masks; unmasked neurons of
masked layers), spread evenly over the layers that have the class. For each neuron, on --prompts Q-eval questions of g, the
change of g's mean answer loss under
  reset@0.05, reset@0.25   the neuron's gate row, up row and down column moved toward the base model
  mean                     the neuron's hidden activation replaced by its mean over 200 questions of the other groups
All three are done inside the forward pass (the MLP output is corrected for the one neuron, before the norm), so many
neurons share a batch. Check: the in-pass reset equals a reset of the weights.
The report joins the labels of 02_scores (first-order, gradient norm, SNIP, Fisher, activation) for the same neurons.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import common as C
from metrics import auroc, load_scores

CONDS = ["reset@0.05", "reset@0.25", "mean"]


def sample(cls, g, trained, per_class, rng):
    L = cls.shape[0]
    C_ = dict(own=cls == g, other=np.isin(cls, [h for h in trained if h != g]), web=cls == C.WEB)
    out = []
    for name, m in C_.items():
        layers = [l for l in range(L) if m[l].any() and (cls[l] == g).any()] or [l for l in range(L) if m[l].any()]
        for i, l in enumerate(layers):
            k = per_class // len(layers) + (i < per_class % len(layers))
            out += [(l, int(n), name) for n in rng.choice(np.flatnonzero(m[l]), min(k, int(m[l].sum())), replace=False)]
    return out


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    cls = C.load_units(args.run)
    L, ff = cls.shape
    trained = C.TRAINED[args.run]
    model, base = C.load_model(args.run, "full"), C.load_model(args.run, "base")
    W = {(l, n): getattr(layer.mlp, n).weight.detach() for l, layer in enumerate(model.model.layers) for n in ("gate_proj", "up_proj", "down_proj")}
    Wb = {(l, n): getattr(layer.mlp, n).weight.detach() for l, layer in enumerate(base.model.layers) for n in ("gate_proj", "up_proj", "down_proj")}
    rng = np.random.default_rng(0)
    qe, _ = C.prep_items(tok, C.load_set("q_eval", args.run), args.bos)
    st = dict(jobs=[], mu=None, acc=None)                             # jobs: (row slice, layer, neuron, cond)

    def hook(l):
        def f(mod, inp, y):
            x = inp[0]
            if st["acc"] is not None:                                 # pass 0: mean activation per neuron
                h = F.silu(x @ W[(l, "gate_proj")].T) * (x @ W[(l, "up_proj")].T)
                st["acc"][l] += (h * st["att"][:, :, None]).sum((0, 1))
                return None
            todo = [j for j in st["jobs"] if j[1] == l]
            if not todo:
                return None
            y = y.clone()
            for sl, _, n, cond in todo:
                xr = x[sl]
                g, u, d = W[(l, "gate_proj")][n], W[(l, "up_proj")][n], W[(l, "down_proj")][:, n]
                h = F.silu(xr @ g) * (xr @ u)
                if cond == "mean":
                    y[sl] += (st["mu"][l, n] - h)[:, :, None] * d
                else:
                    a = float(cond.split("@")[1])
                    g2, u2, d2 = g - a * (g - Wb[(l, "gate_proj")][n]), u - a * (u - Wb[(l, "up_proj")][n]), d - a * (d - Wb[(l, "down_proj")][:, n])
                    y[sl] += (F.silu(xr @ g2) * (xr @ u2))[:, :, None] * d2 - h[:, :, None] * d
            return y
        return f

    for l, layer in enumerate(model.model.layers):
        layer.mlp.register_forward_hook(hook(l))
    cfg = C.write_config(out, run=args.run, bos=args.bos, per_class=args.per_class, prompts=args.prompts, conds=CONDS)
    rows, t0 = [], time.time()
    with torch.no_grad():
        for g in (args.groups or trained):
            mine = [qe[i] for i in rng.permutation([i for i, it in enumerate(qe) if it["group"] == g])[:args.prompts]]
            ref = [qe[i] for i in rng.permutation([i for i, it in enumerate(qe) if it["group"] != g])[:200]]
            st["acc"], n_tok = torch.zeros(L, ff, device=dev), 0
            for s in range(0, len(ref), 50):
                ids, att, _ = C.batchify(ref[s:s + 50], dev)
                st["att"] = att.float()
                model(input_ids=ids, attention_mask=att)
                n_tok += int(att.sum())
            st["mu"], st["acc"] = st["acc"] / n_tok, None
            ids, att, ans = C.batchify(mine, dev)
            B = len(mine)
            loss = lambda k: C.answer_stats(model(input_ids=ids.repeat(k, 1), attention_mask=att.repeat(k, 1)).logits, ids.repeat(k, 1), ans.repeat(k, 1))[0].view(k, B).mean(1)
            st["jobs"] = []
            base_loss = loss(1).item()
            S = sample(cls, g, trained, args.per_class, rng)
            if g == (args.groups or trained)[0]:                                       # check: the in-pass reset against a reset of the weights
                l, n, _ = S[0]
                st["jobs"] = [(slice(0, B), l, n, "reset@0.25")]
                a_ = loss(1).item()
                st["jobs"] = []
                keep = {k: W[(l, k)].clone() for k in ("gate_proj", "up_proj", "down_proj")}
                W[(l, "gate_proj")][n] -= 0.25 * (W[(l, "gate_proj")][n] - Wb[(l, "gate_proj")][n])
                W[(l, "up_proj")][n] -= 0.25 * (W[(l, "up_proj")][n] - Wb[(l, "up_proj")][n])
                W[(l, "down_proj")][:, n] -= 0.25 * (W[(l, "down_proj")][:, n] - Wb[(l, "down_proj")][:, n])
                b_ = loss(1).item()
                for k in keep:
                    W[(l, k)].copy_(keep[k])
                print(f"check: in-pass reset {a_ - base_loss:+.6f}, reset of the weights {b_ - base_loss:+.6f}", flush=True)
                assert abs(a_ - b_) < 1e-3 * max(1.0, abs(b_ - base_loss) * 100)
            jobs = [(l, n, c, cond) for l, n, c in S for cond in CONDS]
            res = {}
            for s in range(0, len(jobs), args.chunk):
                part = jobs[s:s + args.chunk]
                st["jobs"] = [(slice(i * B, (i + 1) * B), l, n, cond) for i, (l, n, c, cond) in enumerate(part)]
                v = loss(len(part)).cpu().numpy() - base_loss
                st["jobs"] = []
                for (l, n, c, cond), x in zip(part, v):
                    res.setdefault((l, n, c), {})[cond] = float(x)
                if (s // args.chunk) % 20 == 0:
                    print(f"{args.run} group {g} {s + len(part)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
            rows += [dict(group=g, layer=l, neuron=n, cls=c, base_loss=base_loss, **r) for (l, n, c), r in res.items()]
            json.dump(dict(cfg, rows=rows), open(out / "used.json", "w"))
    print(f"USED_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


def report(args):
    from scipy.stats import spearmanr
    out = C.RES / args.test / "out" / args.run
    rows = json.load(open(out / "used.json"))["rows"]
    toy = "_toy_test/" if args.run == "toy" else ""
    S, flat = load_scores(C.RES / (toy + "02_scores") / "out" / args.run, [])
    lines = [f"# N6, {C.NAMES[args.run]}: one neuron at a time", "", "Change of the group's mean answer loss (nats), mean over the sampled neurons of the class (and the largest).", "",
             "| Group | Class | Neurons | " + " | ".join(CONDS) + " |", "|---|---|---|" + "---|" * len(CONDS)]
    res = dict(run=args.run, classes={}, separation={}, labels={})
    gs = sorted({r["group"] for r in rows})
    for g in gs:
        for c in ("own", "other", "web"):
            rs = [r for r in rows if r["group"] == g and r["cls"] == c]
            if rs:
                res["classes"][f"{g}|{c}"] = {k: float(np.mean([r[k] for r in rs])) for k in CONDS} | dict(n=len(rs))
                lines.append(f"| {g} | {c} | {len(rs)} | " + " | ".join(f"{np.mean([r[k] for r in rs]):+.5f} ({max(r[k] for r in rs):+.4f})" for k in CONDS) + " |")
    lines += ["", "## Does one neuron's effect tell the group's neurons from the others? (AUROC, own mask against the class; chance 0.50)", "",
              "| Group | Against | " + " | ".join(CONDS) + " | " + " | ".join(n for n in ("firstorder", "gradnorm", "snip", "fisher") if n in S) + " |", "|---|---|" + "---|" * (len(CONDS) + sum(n in S for n in ("firstorder", "gradnorm", "snip", "fisher")))]
    for g in gs:
        own = [r for r in rows if r["group"] == g and r["cls"] == "own"]
        for c in ("other", "web"):
            oth = [r for r in rows if r["group"] == g and r["cls"] == c]
            if not oth:
                continue
            cells = [auroc(np.array([r[k] for r in own]), np.array([r[k] for r in oth])) for k in CONDS]
            cells += [auroc(np.array([S[n]["all"][g][r["layer"], r["neuron"]] for r in own]), np.array([S[n]["all"][g][r["layer"], r["neuron"]] for r in oth]))
                      for n in ("firstorder", "gradnorm", "snip", "fisher") if n in S]
            res["separation"][f"{g}|{c}"] = cells
            lines.append(f"| {g} | {c} | " + " | ".join(f"{v:.2f}" for v in cells) + " |")
    lines += ["", "## Rank correlation between the measures, over the sampled neurons of the group's own mask (mean over groups)", ""]
    names = CONDS + [n for n in ("firstorder", "gradnorm", "snip", "fisher", "actchange_last", "act_diff_last") if n in S]
    M = []
    for g in gs:
        own = [r for r in rows if r["group"] == g and r["cls"] == "own"]
        cols = [[r[k] for r in own] for k in CONDS] + [[float(S[n]["all"][g][r["layer"], r["neuron"]]) for r in own] for n in names[len(CONDS):]]
        M.append(spearmanr(np.array(cols).T).statistic)
    M = np.mean(M, 0)
    lines += ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)] + [f"| {a} | " + " | ".join(f"{M[i, j]:.2f}" for j in range(len(names))) + " |" for i, a in enumerate(names)]
    res["labels"] = dict(names=names, spearman=M.tolist())
    json.dump(res, open(out / "report.json", "w"), indent=1)
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--groups", type=int, nargs="*", default=None)
    ap.add_argument("--test", default="14_used_neurons")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
