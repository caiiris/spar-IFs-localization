"""28_person_scores: the one-pass scores of 02_scores per PERSON, so that people are the unit. Spec: results_1b/28_person_scores/SPEC.md.

    python pscores.py run RUN --bos        per person and score a row [layers * neurons]; float32 files that stay on the machine
    python pscores.py analyze RUN          compact outputs (analysis.json, analysis.md, person_metrics.npz, tops.npz, norm_vectors.npz)

run. One batch per person (all of the person's Q-all prompts), one forward pass, two backward passes (two losses):
  ce   mean negative log-probability of the prompt's answer tokens          (the loss of 02_scores)
  lo   minus the mean log-odds of the answer tokens, log p - log(1 - p)
Per person, neuron (gate row + up row + down column) and loss, with G = the mean gradient over the person's prompts:
  gradnorm    sqrt(sum G^2)
  snip        sum |W * G|
  firstorder  -sum G * (W - W_base)
  fisher      mean over the person's prompts of sum g^2 (g = one prompt's gradient). Not from per-prompt backward passes:
              for a linear map the squared norm of a prompt's gradient to a row is d' (X X') d, with X the inputs and d the
              output gradients over the prompt's positions. Checked against per-prompt autograd on the first person.
and from forward passes of the trained and the base model, at three position sets (name, last prompt token, answer):
  act_*       mean |h|, h = input of down_proj        actdiff_*   mean |h - h_base|

analyze. For every score, four versions of a person's row s (all 1,050 people are the pool, labels unused unless said):
  raw      s (|s| for the sign-free scores; firstorder keeps its sign)
  med      |s| / (median over people of |s| + eps)                      label-free; Abhinav's division
  z        (s - median over people) / (1.4826 MAD + eps)                 label-free
  oth      |s| / (mean of |s| over the people of the OTHER groups + eps)  uses group labels
eps = 1% of the median over neurons of the denominator. Read per person of a trained group: where the top 100 and top 1,000
neurons lie (person's group's mask / other masks / web-only / rest) and AUROC of the group's masked neurons against the other
groups' masked neurons. Means over people with a 95% bootstrap over people. For the scores that are means over prompts
(fisher, firstorder, act, actdiff) the group-level score of 02_scores is the mean of its people's rows, so the same read-outs
are also given for the group mean with people resampled (raw, and divided by the mean of the other groups).
"""
import argparse
import json
import time

import numpy as np
import torch

import common as C
from scores import mlp_w, per_neuron

LOSSES = ["ce", "lo"]
GRAD = ["gradnorm", "snip", "firstorder", "fisher"]
POS = ["name", "last", "answer"]
NAMES = [f"{s}_{l}" for l in LOSSES for s in GRAD] + [f"act_{p}" for p in POS] + [f"actdiff_{p}" for p in POS]
ADDITIVE = [n for n in NAMES if n.split("_")[0] in ("firstorder", "fisher", "act", "actdiff")]
NORMS = ["raw", "med", "z", "oth"]
KS = [100, 1000]


class Tap:
    """forward hooks on every MLP: x (input of gate_proj and up_proj), h (input of down_proj) and, with `keep`, the three
    outputs (needed for the per-prompt Fisher)."""

    def __init__(self, model):
        self.x, self.h, self.out, self.keep = {}, {}, {}, True

        def hook(l, j):
            def f(mod, i, o):
                if j == 0:
                    self.x[l] = i[0].detach()
                if j == 2:
                    self.h[l] = i[0].detach()
                if self.keep:
                    self.out[(l, j)] = o
            return f

        for l, layer in enumerate(model.model.layers):
            for j, n in enumerate(("gate_proj", "up_proj", "down_proj")):
                getattr(layer.mlp, n).register_forward_hook(hook(l, j))

    def clear(self):
        self.x, self.h, self.out = {}, {}, {}


def losses(model, ids, att, ans):
    """per prompt: ce and lo (see the top), from the output layer on the answer positions only."""
    hid = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    rows, pos = ans.nonzero(as_tuple=True)
    lp = torch.log_softmax(model.lm_head(hid[rows, pos]).float(), -1).gather(-1, ids[rows, pos + 1][:, None])[:, 0]
    lo = lp - torch.log1p(-lp.exp().clamp(max=1 - 1e-6))
    n = ans.sum(1).clamp(min=1)
    z = torch.zeros(len(ids), device=ids.device)
    return -z.index_add(0, rows, lp) / n, -z.index_add(0, rows, lo) / n


def person_grads(model, tap, flat, W, delta, ids, att, ans, L, ff, chunk=16):
    """-> {score_loss: [L, ff]} for one person's batch. The prompts go through in chunks of `chunk` (memory: the first 1B
    smoke test touched 48 GB with a whole person in one batch); gradients and Fisher terms are summed over chunks."""
    B, dev = len(ids), ids.device
    G = {n: [torch.zeros_like(w) for w in flat] for n in LOSSES}
    F = {n: torch.zeros(L, ff, device=dev) for n in LOSSES}
    ces, los = [], []
    for s in range(0, B, chunk):
        tap.clear()
        T = int(att[s:s + chunk].sum(1).max())                        # right padding: drop the columns this chunk does not use
        ce, lo = losses(model, ids[s:s + chunk, :T], att[s:s + chunk, :T], ans[s:s + chunk, :T])
        outs = [tap.out[(l, j)] for l in range(L) for j in range(3)]
        for name, loss in (("ce", ce), ("lo", lo)):
            gr = torch.autograd.grad(loss.sum(), flat + outs, retain_graph=name == "ce")
            gw, gd = gr[:len(flat)], gr[len(flat):]
            for a, x in zip(G[name], gw):
                a += x
            for l in range(L):
                x, h = tap.x[l].float(), tap.h[l].float()
                dg, du, dd = (t.float() for t in gd[3 * l:3 * l + 3])
                K = torch.bmm(x, x.transpose(1, 2))                   # [b, T, T]
                f = (torch.bmm(K, dg) * dg).sum(1) + (torch.bmm(K, du) * du).sum(1) + (torch.bmm(torch.bmm(dd, dd.transpose(1, 2)), h) * h).sum(1)
                F[name][l] += f.sum(0)
            del gr, gw, gd
        ces.append(ce.detach())
        los.append(lo.detach())
        del ce, lo, outs
    tap.clear()
    res = {}
    for name in LOSSES:
        r = {k: torch.zeros(L, ff, device=dev) for k in GRAD}
        for l, ws in W:
            g = [x / B for x in G[name][3 * l:3 * l + 3]]
            r["gradnorm"][l] = per_neuron(*[x * x for x in g]).sqrt()
            r["snip"][l] = per_neuron(*[(w.detach() * x).abs() for w, x in zip(ws, g)])
            r["firstorder"][l] = -per_neuron(*[x * d for x, d in zip(g, delta[l])])
        r["fisher"] = F[name] / B
        for k, v in r.items():
            res[f"{k}_{name}"] = v
    return res, torch.cat(ces), torch.cat(los)


def check(model, tap, flat, W, delta, items, dev, L, ff):
    """the batched route against one backward pass per prompt, three prompts."""
    ids, att, ans = C.batchify(items, dev)
    got, _, _ = person_grads(model, tap, flat, W, delta, ids, att, ans, L, ff)
    err = {}
    for li, name in enumerate(LOSSES):
        G = [torch.zeros_like(w) for w in flat]
        F = torch.zeros(L, ff, device=dev)
        for it in items:
            i1, a1, n1 = C.batchify([it], dev)
            gr = torch.autograd.grad(losses(model, i1, a1, n1)[li][0], flat)
            for a, x in zip(G, gr):
                a += x / len(items)
            for l in range(L):
                F[l] += per_neuron(*[x * x for x in gr[3 * l:3 * l + 3]]) / len(items)
        gn = torch.stack([per_neuron(*[x * x for x in G[3 * l:3 * l + 3]]).sqrt() for l in range(L)])
        err[f"fisher_{name}"] = ((got[f"fisher_{name}"] - F).abs().max() / F.abs().max()).item()
        err[f"gradnorm_{name}"] = ((got[f"gradnorm_{name}"] - gn).abs().max() / gn.abs().max()).item()
    return err


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    out.mkdir(parents=True, exist_ok=True)
    items, dropped = C.prep_items(tok, C.load_set("q_all", args.run), args.bos)
    by = {}
    for it in items:
        it["name_pos"] = C.name_span(tok, it["question"], it["name"], args.bos)
        by.setdefault(str(it["id"]), []).append(it)
    people = sorted(by)[:args.limit or None]
    model, base = C.load_model(args.run, "full"), C.load_model(args.run, "base")
    W = mlp_w(model)
    flat = [w for _, ws in W for w in ws]
    L, ff = len(W), W[0][1][0].shape[0]
    delta = [[w.detach() - b for w, b in zip(ws, bs)] for (_, ws), (_, bs) in zip(W, mlp_w(base))]
    for w in flat:
        w.requires_grad_(True)
    tap, hb = Tap(model), {}
    for l, layer in enumerate(base.model.layers):
        layer.mlp.down_proj.register_forward_pre_hook(lambda mod, a, l=l: hb.__setitem__(l, a[0]))
    err = check(model, tap, flat, W, delta, by[people[0]][:3], dev, L, ff)
    print("check, batched against per-prompt gradients (largest relative difference):", err, flush=True)
    assert max(err.values()) < 1e-3, err
    cfg = C.write_config(out, part="run", run=args.run, bos=args.bos, dtype="float32", people=len(people), prompts=sum(len(by[p]) for p in people), dropped=dropped,
                         scores=NAMES, check=err, limit=args.limit)
    mm = {n: np.lib.format.open_memmap(out / f"P_{n}.npy", mode="w+", dtype=np.float32, shape=(len(people), L * ff)) for n in NAMES}
    loss = np.zeros((len(people), 2), np.float32)
    t0 = time.time()
    for pi, pid in enumerate(people):
        its = by[pid]
        ids, att, ans = C.batchify(its, dev)
        res, ce, lo = person_grads(model, tap, flat, W, delta, ids, att, ans, L, ff)
        loss[pi] = ce.mean().item(), lo.mean().item()
        w = torch.zeros(3, len(its), ids.shape[1], device=dev)
        for i, it in enumerate(its):
            w[0, i, it["name_pos"]] = 1 / len(it["name_pos"])
            w[1, i, it["n_prompt"] - 1] = 1
            w[2, i, it["n_prompt"]:len(it["ids"])] = 1 / (len(it["ids"]) - it["n_prompt"])
        w /= len(its)
        with torch.no_grad():                                         # activations: one pass of each model on the whole person
            tap.keep = False
            model.model(input_ids=ids, attention_mask=att)
            tap.keep = True
            base(input_ids=ids, attention_mask=att)
            a = torch.stack([torch.einsum("pbt,btf->pf", w, tap.h[l].float().abs()) for l in range(L)], 1)             # [3, L, ff]
            d = torch.stack([torch.einsum("pbt,btf->pf", w, (tap.h[l] - hb[l]).float().abs()) for l in range(L)], 1)
        for i, p in enumerate(POS):
            res[f"act_{p}"], res[f"actdiff_{p}"] = a[i], d[i]
        for n in NAMES:
            mm[n][pi] = res[n].flatten().cpu().numpy()
        tap.clear()
        hb.clear()
        if pi % 50 == 0 or pi == len(people) - 1:
            print(f"{args.run} person {pi + 1}/{len(people)} {time.time() - t0:.0f}s", flush=True)
    for m in mm.values():
        m.flush()
    json.dump(dict(cfg, seconds=time.time() - t0, people=people, group=[by[p][0]["group"] for p in people], n_prompts=[len(by[p]) for p in people],
                   loss_ce=loss[:, 0].tolist(), loss_lo=loss[:, 1].tolist(), shape=[L, ff]), open(out / "people.json", "w"))
    print(f"PSCORES_RUN_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


# -------------------------------------------------------------------------------------------------------------- analyze
def versions(S, grp, name, eps_rel=0.01):
    """S [people, units] on the device -> {norm: [people, units]} and the vectors used. Yields one at a time (memory)."""
    signed = name.startswith("firstorder")
    A = S.abs()
    med = A.median(0).values
    e = lambda v: eps_rel * v.median().clamp(min=1e-30)
    vec = dict(median_abs=med)
    yield "raw", (S if signed else A), vec
    yield "med", A / (med + e(med)), vec
    m0 = S.median(0).values
    mad = 1.4826 * (S - m0).abs().median(0).values
    vec = dict(median=m0, mad=mad)
    yield "z", (S - m0) / (mad + e(mad)), vec
    gs = sorted(set(grp.tolist()))
    gm = torch.stack([A[torch.as_tensor(grp == g, device=S.device)].mean(0) for g in gs])        # [groups, units]
    n = torch.tensor([(grp == g).sum() for g in gs], device=S.device, dtype=S.dtype)
    tot = (gm * n[:, None]).sum(0)
    X = torch.empty_like(A)
    for i, g in enumerate(gs):
        oth = (tot - gm[i] * n[i]) / (n.sum() - n[i])
        X[torch.as_tensor(grp == g, device=S.device)] = A[torch.as_tensor(grp == g, device=S.device)] / (oth + e(oth))
    yield "oth", X, dict(group_mean_abs=gm)


def read(X, own, othermask, clsid, ks=KS):
    """X [rows, units]; own / othermask bool [rows, units] or [units]; clsid [rows, units] in 0..3 (own, other masks, web, rest).
    -> top [rows, ks, 4] shares, auroc [rows]."""
    R = X.shape[0]
    X = torch.nan_to_num(X, nan=0.0, posinf=3e38, neginf=-3e38)
    top = torch.zeros(R, len(ks), 4, device=X.device)
    idx = torch.topk(X, max(ks), dim=1).indices
    c = torch.gather(clsid, 1, idx)
    for j, k in enumerate(ks):
        for v in range(4):
            top[:, j, v] = (c[:, :k] == v).float().mean(1)
    au = torch.full((R,), float("nan"), device=X.device)
    for r in range(R):
        p, q = X[r][own[r]], X[r][othermask[r]]
        if len(p) and len(q):
            rk = torch.argsort(torch.argsort(torch.cat([p, q]))).float() + 1                     # ties are rare in float scores
            au[r] = (rk[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(q))
    return top, au, idx


def boot(x, rng, n=2000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if not len(x):
        return [float("nan")] * 3
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def analyze(args):
    dev = C.device()
    out = C.RES / args.test / "out" / args.run
    P = json.load(open(out / "people.json"))
    grp = np.array(P["group"])
    cls = torch.tensor(C.load_units(args.run).astype(np.int64)).flatten().to(dev)
    trained = C.TRAINED[args.run]
    tr = np.isin(grp, trained)
    rows = np.flatnonzero(tr)
    g_t = torch.tensor(grp[rows], device=dev)
    own = cls[None, :] == g_t[:, None]
    anymask = torch.isin(cls, torch.tensor(trained, device=dev))
    oth = anymask[None, :] & ~own
    clsid = torch.where(own, 0, torch.where(oth, 1, torch.where(cls[None, :] == C.WEB, 2, 3))).to(torch.int8)
    base_rate = [float(np.mean([(clsid[r] == v).float().mean().item() for r in range(0, len(rows), 25)])) for v in range(4)]
    rng = np.random.default_rng(0)
    res, pm, tops, vecs = {}, {}, {}, {}
    L, ff = P["shape"]
    own_l = own.view(len(rows), L, ff)
    has = own_l.any(2).cpu().numpy()                                  # [people, L]: the person's group has neurons in the layer
    lines = [f"# 28_person_scores, {C.NAMES[args.run]}: scores per person", "",
             f"{len(grp)} people in the pool, {len(rows)} in trained groups {trained}. Cells: mean over people (95% bootstrap over people). "
             f"Share of all neurons: person's group's mask {base_rate[0]:.3f}, other masks {base_rate[1]:.3f}, web-only {base_rate[2]:.3f}, rest {base_rate[3]:.3f}.", "",
             "| Score | Version | Top 100 in the person's group's mask | in other masks | Top 1,000 in the group's mask | AUROC, group's mask against other masks |", "|---|---|---|---|---|---|"]
    t0 = time.time()
    for name in NAMES:
        S = torch.tensor(np.load(out / f"P_{name}.npy", mmap_mode="r")[:]).to(dev)
        for norm, X, vec in versions(S, grp, name):
            top, au, idx = read(X[rows], own, oth, clsid)
            il = torch.topk(torch.nan_to_num(X[rows], nan=0.0, posinf=3e38, neginf=-3e38).view(len(rows), L, ff), 100, dim=2).indices
            lay = torch.gather(own_l, 2, il).float().mean(2).cpu().numpy()                    # within each layer: top 100 in the group's mask
            lay[~has] = np.nan
            top, au = top.cpu().numpy(), au.cpu().numpy()
            key = f"{name}|{norm}"
            pm[key + "|top"], pm[key + "|auroc"], pm[key + "|layer_top100"] = top.astype(np.float32), au.astype(np.float32), lay.astype(np.float32)
            tops[key] = idx[:, :200].cpu().numpy().astype(np.int32)
            for k, v in vec.items():
                vecs[f"{name}|{k}"] = v.cpu().numpy().astype(np.float32)
            r = dict(top100_own=boot(top[:, 0, 0], rng), top100_other=boot(top[:, 0, 1], rng), top100_web=boot(top[:, 0, 2], rng), top1000_own=boot(top[:, 1, 0], rng),
                     auroc=boot(au, rng), layer_top100_own=[boot(lay[:, l], rng) for l in range(L)], by_group={str(g): dict(top100_own=boot(top[grp[rows] == g, 0, 0], rng), auroc=boot(au[grp[rows] == g], rng)) for g in trained})
            res[key] = r
            f = lambda v: f"{v[0]:.3f} ({v[1]:.3f} to {v[2]:.3f})"
            lines.append(f"| {name} | {norm} | {f(r['top100_own'])} | {f(r['top100_other'])} | {f(r['top1000_own'])} | {f(r['auroc'])} |")
            del X
        print(f"{args.run} {name} done {time.time() - t0:.0f}s", flush=True)
        if name in ADDITIVE:                                          # the group-level score with people resampled
            gl = {}
            idx_g = {g: torch.tensor(np.flatnonzero(grp == g), device=dev) for g in sorted(set(grp.tolist()))}
            for g in trained:
                o = (cls == g)[None]
                om = (anymask & ~(cls == g))[None]
                cid = torch.where(o, 0, torch.where(om, 1, torch.where(cls[None] == C.WEB, 2, 3))).to(torch.int8)
                acc = dict(raw=[], ratio=[])
                for s in range(0, args.boot + 1, 100):                # draw 0 is the point estimate (every person once)
                    nb = min(100, args.boot + 1 - s)
                    means = {}
                    for h, ix in idx_g.items():
                        w = torch.ones(nb, len(ix), device=dev)
                        b0 = 1 if s == 0 else 0
                        if nb > b0:
                            draw = torch.randint(0, len(ix), (nb - b0, len(ix)), device=dev)
                            w[b0:] = torch.zeros(nb - b0, len(ix), device=dev).scatter_add_(1, draw, torch.ones_like(draw, dtype=torch.float32))
                        means[h] = (w / len(ix)) @ (S[ix] if name.startswith("firstorder") else S[ix].abs())
                    others = torch.stack([means[h] for h in idx_g if h != g]).mean(0)
                    for kind, X in (("raw", means[g]), ("ratio", means[g].abs() / (others.abs() + 0.01 * others.abs().median(1, keepdim=True).values))):
                        t_, a_, _ = read(X, o.expand(nb, -1), om.expand(nb, -1), cid.expand(nb, -1))
                        acc[kind].append(torch.cat([t_[:, 0, 0:1], t_[:, 1, 0:1], a_[:, None]], 1).cpu().numpy())
                    del means, others
                for kind, v in acc.items():
                    v = np.concatenate(v)                              # [1 + boot, 3]
                    gl[f"{g}|{kind}"] = {m: [float(v[0, j]), float(np.nanpercentile(v[1:, j], 2.5)), float(np.nanpercentile(v[1:, j], 97.5))] for j, m in enumerate(("top100_own", "top1000_own", "auroc"))}
            res[f"{name}|group_level"] = gl
            print(f"{args.run} {name} group level done {time.time() - t0:.0f}s", flush=True)
        del S
    lines += ["", "## Within each layer: share of the layer's top 100 neurons in the person's group's mask", "",
              "Mean over the people whose group has neurons in the layer; empty where no trained group does. Abhinav's per-layer figure, per person.", "",
              "| Score | Version | " + " | ".join(str(l) for l in range(L)) + " |", "|---|---|" + "---|" * L]
    for name in NAMES:
        for norm in NORMS:
            v = res[f"{name}|{norm}"]["layer_top100_own"]
            lines.append(f"| {name} | {norm} | " + " | ".join("" if np.isnan(x[0]) else f"{x[0]:.2f}" for x in v) + " |")
    lines += ["", "## Group-level scores (mean of the group's people), people resampled", "",
              "Cells: value with every person once (2.5 to 97.5 percentile over resamples of the people of every group).", "",
              "| Score | Group | Version | Top 100 in the mask | Top 1,000 in the mask | AUROC against other masks |", "|---|---|---|---|---|---|"]
    f = lambda v: f"{v[0]:.3f} ({v[1]:.3f} to {v[2]:.3f})"
    for name in ADDITIVE:
        for k, v in res[f"{name}|group_level"].items():
            g, kind = k.split("|")
            lines.append(f"| {name} | {g} | {kind} | {f(v['top100_own'])} | {f(v['top1000_own'])} | {f(v['auroc'])} |")
    json.dump(dict(run=args.run, people=len(grp), trained_people=len(rows), base_rate=base_rate, boot=args.boot, tables=res), open(out / "analysis.json", "w"), indent=1)
    open(out / "analysis.md", "w").write("\n".join(lines) + "\n")
    np.savez_compressed(out / "person_metrics.npz", person=np.array(P["people"])[rows], group=grp[rows], **pm)
    np.savez_compressed(out / "tops.npz", person=np.array(P["people"])[rows], **tops)
    np.savez_compressed(out / "norm_vectors.npz", **vecs)
    print("\n".join(lines[:60]))
    print(f"PSCORES_ANALYZE_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "analyze"])
    ap.add_argument("run")
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first N people (tests)")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--test", default="28_person_scores")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else analyze)(a)
