"""R1 / H1: partial reset of a set of MLP neurons toward the base model, every group's answers read.
Spec: attribution/results_1b/03_resets/SPEC.md.

    python resets.py run RUN [--alphas 0.05 0.25] [--draws 5] [--set q_all] [--limit N]
    python resets.py report RUN

Reset rule (as e19_reset.py): W <- W - alpha (W - W_base) on the neuron's gate row, up row and down column.
Conditions, for every trained group g and alpha:
  mask_g     g's masked neurons
  mix_g_i    random neurons from all trained groups' masks, same count (draw i)
  unm_g_i    random neurons outside every mask, same count; matched per layer where the layer has enough (Neuron, Hybrid)
  web_g      Hybrid only: the web-only neurons of g's three layers (same count, same layers)
  layers_g   Hybrid only: every neuron of g's three layers
and `none`. The random controls (mix, unm; 20 draws each) are read on every 4th prompt of each person and field
(`--ctrl-every`), the other conditions on every prompt; the report compares a control with the mask reset on the same
prompts. fp32, TF32 off. Saved per condition and prompt: mean answer negative log-probability, and whether every answer
token is the model's top token (exact match under teacher forcing).
"""
import argparse
import json
import time

import numpy as np
import torch

import common as C

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def conditions(run, cls, alphas, draws):
    trained = C.TRAINED[run]
    anymask = np.isin(cls, trained)
    free = ~anymask
    conds = [("none", 0.0, None)]
    for g in trained:
        own = cls == g
        sets = [(f"mask_{g}", own)]
        for i in range(draws):
            rng = np.random.default_rng(1000 * g + i)
            m = np.zeros(cls.size, bool)
            m[rng.choice(np.flatnonzero(anymask.ravel()), int(own.sum()), replace=False)] = True
            sets.append((f"mix_{g}_{i}", m.reshape(cls.shape)))
            u = np.zeros_like(own)
            left = 0
            for l in range(cls.shape[0]):                     # per layer where possible
                n, pool = int(own[l].sum()), np.flatnonzero(free[l])
                k = min(n, len(pool))
                u[l, rng.choice(pool, k, replace=False)] = True
                left += n - k
            if left:                                          # the rest anywhere outside the masks
                pool = np.flatnonzero((free & ~u).ravel())
                u.ravel()[rng.choice(pool, left, replace=False)] = True
            sets.append((f"unm_{g}_{i}", u))
        if run == "hybrid":
            layers = own.any(1)
            sets.append((f"web_{g}", (cls == C.WEB) & layers[:, None]))
            sets.append((f"layers_{g}", np.repeat(layers[:, None], cls.shape[1], 1)))
        for a in alphas:
            conds += [(f"{n}@{a}", a, m) for n, m in sets]
    # order: no reset, then the mask / web / layers resets, then the random controls draw by draw, so that a run stopped
    # early has whole draws for every group and alpha
    key = lambda c: (0, 0) if c[0] == "none" else (1, 0) if not c[0].startswith(("mix_", "unm_")) else (2, int(c[0].split("@")[0].split("_")[2]))
    return sorted(conds, key=key)


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    items, dropped = C.prep_items(tok, C.load_set(args.set, args.run), args.bos)
    if args.limit:
        items = items[::max(1, len(items) // args.limit)]
    order = np.argsort([len(it["ids"]) for it in items])
    seen, sub = {}, np.zeros(len(items), bool)                # every `ctrl_every`-th prompt of each person and field
    for i, it in enumerate(items):
        k = (str(it["id"]), it["field"])
        sub[i] = seen.get(k, 0) % args.ctrl_every == 0
        seen[k] = seen.get(k, 0) + 1
    order_sub = np.array([i for i in order if sub[i]])
    cls = C.load_units(args.run)
    conds = conditions(args.run, cls, args.alphas, args.draws)
    cfg = C.write_config(out, run=args.run, set=args.set, bos=args.bos, limit=args.limit, dtype="float32", alphas=args.alphas, draws=args.draws, ctrl_every=args.ctrl_every,
                         n_items=len(items), dropped=dropped, conditions=[c[0] for c in conds], seeds="np.random.default_rng(1000 * group + draw)")
    model, base = C.load_model(args.run, "full"), C.load_model(args.run, "base")
    mats = []
    for lf, lb in zip(model.model.layers, base.model.layers):
        for name, axis in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
            w = getattr(lf.mlp, name).weight
            mats.append((w, w.detach().clone(), w.detach() - getattr(lb.mlp, name).weight, axis))
    del base
    nll = np.full((len(conds), len(items)), np.nan, np.float32)
    exact = np.zeros((len(conds), len(items)), bool)
    done = np.zeros(len(conds), bool)
    rows_now = np.array([it["row"] for it in items])
    if (out / "resets.npz").exists() and not args.fresh:      # resume: conditions already read are kept
        old = np.load(out / "resets.npz")
        if len(old["row"]) == len(rows_now) and (old["row"] == rows_now).all():
            od = old["done"] if "done" in old else np.ones(len(old["cond"]), bool)
            at = {c: i for i, c in enumerate(old["cond"]) if od[i]}
            for ci, c in enumerate(conds):
                if c[0] in at:
                    nll[ci], exact[ci], done[ci] = old["nll"][at[c[0]]], old["exact"][at[c[0]]], True
            print(f"resumed: {int(done.sum())} of {len(conds)} conditions already read", flush=True)
    t0 = time.time()
    for ci, (name, alpha, sel) in enumerate(conds):
        if done[ci]:
            continue
        if sel is not None:
            s = torch.tensor(sel, device=dev, dtype=torch.float32)
            for i, (w, full, delta, axis) in enumerate(mats):
                u = s[i // 3]
                w.copy_(full - alpha * delta * (u[:, None] if axis == 0 else u[None, :]))
        with torch.no_grad():
            od = order_sub if name.startswith(("mix_", "unm_")) else order
            for b0 in range(0, len(od), args.batch):
                idx = od[b0:b0 + args.batch]
                ids, att, ans = C.batchify([items[i] for i in idx], dev)
                n_, acc, _ = C.answer_stats(model(input_ids=ids, attention_mask=att).logits, ids, ans)
                nll[ci, idx] = n_.cpu().numpy()
                exact[ci, idx] = (acc == 1).cpu().numpy()
        if sel is not None:
            for w, full, _, _ in mats:
                w.copy_(full)
        print(f"{args.run} {ci + 1}/{len(conds)} {name}: neurons {0 if sel is None else int(sel.sum())}, mean loss {np.nanmean(nll[ci]):.4f}, exact {exact[ci][~np.isnan(nll[ci])].mean():.3f}, {time.time() - t0:.0f}s", flush=True)
        done[ci] = True
        if ci % 10 == 9 or ci == len(conds) - 1:
            np.savez_compressed(out / "resets.tmp.npz", nll=nll, exact=exact, done=done, cond=np.array([c[0] for c in conds]),
                                group=np.array([it["group"] for it in items]), person=np.array([str(it["id"]) for it in items]),
                                field=np.array([it["field"] for it in items]), row=rows_now)
            (out / "resets.tmp.npz").replace(out / "resets.npz")
    json.dump(dict(cfg, seconds=time.time() - t0), open(out / "config.json", "w"), indent=1, default=str)
    print(f"RESETS_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


def report(args):
    """Per condition: change in answer loss and exact match of the target group, the other trained groups, the untrained
    groups, and M4. The person is the unit: 95% bootstrap over the target group's people for the own-group change."""
    out = C.RES / args.test / "out" / args.run
    z = np.load(out / "resets.npz")
    dn = z["done"] if "done" in z else np.ones(len(z["cond"]), bool)
    cond, grp, person = [str(c) for c in z["cond"]], z["group"], z["person"]
    trained = C.TRAINED[args.run]
    untrained = [g for g in range(6) if g not in trained]
    base_nll, base_ex = z["nll"][cond.index("none")], z["exact"][cond.index("none")]
    rng = np.random.default_rng(0)
    rows = []
    for ci, c in enumerate(cond):
        if c == "none" or not dn[ci]:
            continue
        kind, alpha = c.split("@")
        g = int(kind.split("_")[1])
        d, e = z["nll"][ci] - base_nll, z["exact"][ci].astype(float) - base_ex
        v = ~np.isnan(z["nll"][ci])                                  # prompts this condition was read on
        own = (grp == g) & v
        oth = np.isin(grp, [h for h in trained if h != g]) & v
        unt = np.isin(grp, untrained) & v
        ms = cond.index(f"mask_{g}@{alpha}")
        if not dn[ms]:
            continue                         # the mask reset on the same prompts
        dm = z["nll"][ms] - base_nll
        ppl, inv = np.unique(person[own], return_inverse=True)
        per = np.bincount(inv, d[own]) / np.bincount(inv)
        boot = per[rng.integers(0, len(per), (10000, len(per)))].mean(1)
        rows.append(dict(cond=kind.split("_")[0], group=g, draw=kind.split("_")[2] if kind.count("_") == 2 else "", alpha=float(alpha),
                         d_own=float(d[own].mean()), own_lo=float(np.percentile(boot, 2.5)), own_hi=float(np.percentile(boot, 97.5)),
                         d_other=float(d[oth].mean()) if oth.any() else None, d_untrained=float(d[unt].mean()) if unt.any() else None,
                         M4=float(d[own].mean() - d[oth].mean()) if oth.any() else None, n_prompts=int(v.sum()),
                         mask_d_own_same_prompts=float(dm[own].mean()), mask_M4_same_prompts=float(dm[own].mean() - dm[oth].mean()) if oth.any() else None,
                         exact_own=float(z["exact"][ci][own].mean()), exact_own_before=float(base_ex[own].mean()), d_exact_other=float(e[oth].mean()) if oth.any() else None))
    json.dump(dict(run=args.run, baseline={str(g): dict(loss=float(base_nll[grp == g].mean()), exact=float(base_ex[grp == g].mean())) for g in range(6)}, rows=rows),
              open(out / "report.json", "w"), indent=1)
    f = lambda x: "" if x is None else f"{x:+.3f}"
    lines = [f"# Resets, {C.NAMES[args.run]}", "", "Change in answer loss (nats) against no reset. Random controls: mean over draws (range).", "",
             "| Reset | α | Group | Own group (95% over people) | Other trained | Untrained | M4 | Own exact match, before → after |", "|---|---|---|---|---|---|---|---|"]
    for alpha in sorted({r["alpha"] for r in rows}):
        for g in trained:
            for kind in ("mask", "web", "layers", "mix", "unm"):
                rs = [r for r in rows if r["cond"] == kind and r["group"] == g and r["alpha"] == alpha]
                if not rs:
                    continue
                if len(rs) == 1 and not rs[0]["draw"]:
                    r = rs[0]
                    lines.append(f"| {kind} | {alpha} | {g} | {r['d_own']:+.3f} ({r['own_lo']:+.3f} to {r['own_hi']:+.3f}) | {f(r['d_other'])} | {f(r['d_untrained'])} | {f(r['M4'])} | {r['exact_own_before']:.3f} → {r['exact_own']:.3f} |")
                else:
                    v = [r["d_own"] for r in rs]
                    m = lambda k: f(np.mean([r[k] for r in rs])) if rs[0][k] is not None else ""
                    lines.append(f"| {kind}, {len(rs)} draws (mask on the same prompts: {rs[0]['mask_d_own_same_prompts']:+.3f}) | {alpha} | {g} | {np.mean(v):+.3f} ({min(v):+.3f} to {max(v):+.3f}) | {m('d_other')} | {m('d_untrained')} | {m('M4')} | {rs[0]['exact_own_before']:.3f} → {np.mean([r['exact_own'] for r in rs]):.3f} |")
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--alphas", type=float, nargs="*", default=[0.05, 0.25])
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--ctrl-every", type=int, default=4)
    ap.add_argument("--set", default="q_all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--test", default="03_resets")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
