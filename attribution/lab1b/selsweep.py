"""34_selection_resets, addendum of 2026-12-16 (LOG.md, 21:45): reset strength swept independently of the size, a first-order
score from held-out people, and per-group tables with intervals. Reads what selreset.py wrote; writes beside it.

    python selsweep.py foho RUN                 first-order score from half of the people -> scores_foho.npz, sweep_sel.npz
    python selsweep.py run RUN [--dev mps]      the sweep -> sweep_losses.npz (resumes)
    python selsweep.py report RUN               sweep.md, sweep.json, sweep_curves.png, sweep_spec.png, per_group.png

Sweep: alpha in M_GRID at k = M and K1_GRID at k = 1%, for own, wrong_a (k = M only), raw, fo, circuit and ekfac if there is
one; qnorm and actc at k = M, alpha 0.5 and 1 only. The cells selreset.py ran (its calibrated alpha per size, and own at
k = M, alpha 0.05 from K2) are read from losses.npz and not run again. At 1% the true mask is its draw 0. No twins.
foho: people of every trained group split in two (seed 34). The score is 02_scores' `firstorder` (minus the sum of mean
gradient x (W - W_base), all Q-all prompts) from the scoring half only. Its top k is reset at selreset.py's two cells and
over M_GRID, and read on the other half of the people, beside `fo` on the same people.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import common as C
from scores import mlp_w, per_neuron
from selrank import out_dir, query_grad
from selreset import B, LABEL, Harness, cname, load_arms

M_GRID = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
K1_GRID = [0.05, 0.1, 0.25, 0.5, 1.0]
M_EXTRA = dict(hybrid=[0.005, 0.01])          # LOG.md 2026-12-17 18:20: Hybrid's mask reaches the bar at 0.02, so the grid goes lower there


def m_grid(run):
    return sorted(M_EXTRA.get(run, []) + M_GRID)
MAIN = ["own", "fo", "raw", "ekfac", "circuit", "wrong_a"]
MINOR = ["qnorm", "actc"]
SPLIT_SEED = 34
LAB = dict(LABEL, wrong_a="Wrong mask", foho="First-order, held-out people")
COL = dict(own="#c0392b", wrong_a="#7f8c8d", ekfac="#8e44ad", raw="#2980b9", qnorm="#16a085", actc="#f39c12", fo="#2c3e50", circuit="#d35400", foho="#2c3e50")


def split_people(run):
    """{person id: 0 (scoring half) or 1 (evaluation half)} for the people of the trained groups."""
    by = {}
    for r in C.load_set("q_eval", run):
        if r["group"] in C.TRAINED[run]:
            by.setdefault(r["group"], set()).add(str(r["id"]))
    half = {}
    for g in sorted(by):
        ppl = sorted(by[g])
        for i, j in enumerate(np.random.default_rng(SPLIT_SEED + g).permutation(len(ppl))):
            half[ppl[j]] = i % 2
    return half


def sname(arm, g, k, alpha):
    return f"{arm}|{g}|{k}|reset|a{alpha:g}"


# ---------------------------------------------------------------- held-out first-order score
def foho(a):
    run, out = a.run, out_dir(a.run)
    torch.set_num_threads(a.threads)
    dev = C.device()
    tok = C.load_tok()
    half = split_people(run)
    items, dropped = C.prep_items(tok, C.load_set("q_all", run), True)
    trained = C.TRAINED[run]
    model, base = C.load_model(run, "full"), C.load_model(run, "base")
    W = mlp_w(model)
    delta = [[w.detach() - x.detach() for w, x in zip(ws, bs)] for (_, ws), (_, bs) in zip(W, mlp_w(base))]
    del base
    flat = [w for _, ws in W for w in ws]
    for w in flat:
        w.requires_grad_(True)
    L, ff = len(W), W[0][1][0].shape[0]
    S = np.full((6, L, ff), np.nan, np.float32)
    info, t0 = {}, time.time()
    for g in trained:
        its = [it for it in items if it["group"] == g and half.get(str(it["id"])) == 0]
        if a.limit:
            its = its[:a.limit]
        G, loss = query_grad(model, flat, its, dev, a.batch)
        for l in range(L):
            S[g, l] = (-per_neuron(*[x * d for x, d in zip(G[3 * l:3 * l + 3], delta[l])])).cpu().numpy()
        info[g] = dict(prompts=len(its), people=len({str(it["id"]) for it in its}), loss=loss)
        print(f"{run} group {g}: {len(its)} prompts of {info[g]['people']} people, loss {loss:.3f}, {time.time() - t0:.0f}s", flush=True)
        del G
    sel, meta = load_arms(run)
    fo = np.load(out / "scores.npz")["fo"]
    sels, agree = {}, {}
    for g in trained:
        for k in (meta["M"], meta["k1"]):
            top = np.sort(np.argsort(-S[g].ravel(), kind="stable")[:k]).astype(np.int32)
            sels[cname("foho", g, k, "sel")] = top
            agree[f"{g}|{k}"] = float(np.isin(top, sel[cname("fo", g, k, "sel")]).mean())
        agree[f"{g}|pearson"] = float(np.corrcoef(S[g].ravel(), fo[g].ravel())[0, 1])
    np.savez_compressed(out / "scores_foho.npz", foho=S)
    json.dump(dict(run=run, seed=SPLIT_SEED, device=dev, dropped=dropped, limit=a.limit, groups=info, top_k_shared_with_fo=agree,
                   people={str(h): sum(v == h for v in half.values()) for h in (0, 1)}, seconds=time.time() - t0), open(out / "foho.json", "w"), indent=1)
    np.savez_compressed(out / "sweep_sel.tmp.npz", **sels)
    (out / "sweep_sel.tmp.npz").replace(out / "sweep_sel.npz")
    print("share of the held-out score's top k that is in fo's top k, and Pearson r over all neurons:", json.dumps(agree))
    print(f"FOHO_DONE {run} {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- the sweep
def cells(run, meta, cal, ranks):
    """[(name, selection name, alpha)] in the order they are run: the mask-size cells nearest the calibrated alpha first."""
    M, k1 = meta["M"], meta["k1"]
    done = {(M, cal["sizes"][str(M)]["alpha"]), (k1, cal["sizes"][str(k1)]["alpha"])}
    out = []
    order = [(M, al) for al in sorted(m_grid(run), key=lambda x: abs(np.log(x / cal["sizes"][str(M)]["alpha"])))] + \
            [(k1, al) for al in sorted(K1_GRID, key=lambda x: -x)]
    for k, al in order:
        if (k, al) in done:
            continue
        for arm in MAIN + (MINOR if k == M and al >= 0.5 else []):
            if arm not in ranks + ["own", "wrong_a"] or (arm == "wrong_a" and k != M) or (arm == "own" and k == M and al == 0.05 and run not in C.TOYS):
                continue
            out += [(sname(arm, g, k, al), cname(arm, g, k, "sel"), al) for g in C.TRAINED[run]]
    for k, al in [(M, cal["sizes"][str(M)]["alpha"]), (k1, cal["sizes"][str(k1)]["alpha"])] + [(M, al) for al in m_grid(run) if al != cal["sizes"][str(M)]["alpha"]]:
        out += [(sname("foho", g, k, al), cname("foho", g, k, "sel"), al) for g in C.TRAINED[run]]
    return out


def run(a):
    run_, out = a.run, out_dir(a.run)
    sel, meta = load_arms(run_)
    cal = json.load(open(out / "calib.json"))
    conds = [("none", None, None)] + cells(run_, meta, cal, meta["ranks"])
    if a.limit:
        conds = conds[:a.limit]
    h = Harness(run_, a.threads, a.batch)
    names = [c[0] for c in conds]
    nll = np.full((len(conds), len(h.items)), np.nan, np.float32)
    ex = np.zeros((len(conds), len(h.items)), bool)
    done = np.zeros(len(conds), bool)
    f = out / "sweep_losses.npz"
    if f.exists() and not a.fresh:
        old = np.load(f)
        at = {c: i for i, c in enumerate(old["cond"]) if old["done"][i]}
        for i, c in enumerate(names):
            if c in at and c != "none":
                nll[i], ex[i], done[i] = old["nll"][at[c]], old["exact"][at[c]], True
        print(f"resumed: {int(done.sum())} of {len(conds)}", flush=True)

    def save():
        np.savez_compressed(out / "sweep_losses.tmp.npz", nll=nll, exact=ex, done=done, cond=np.array(names), group=h.group, person=h.person)
        (out / "sweep_losses.tmp.npz").replace(f)

    t0 = time.time()
    nll[0], ex[0] = h.evaluate()
    done[0] = True
    first = np.load(out / "losses.npz")
    k1_ = float(np.abs(nll[0] - first["nll"][0]).max())                # the unmodified model against selreset.py's run
    print(f"unmodified model against losses.npz: largest per-prompt difference {k1_:.1e}", flush=True)
    assert (first["person"] == h.person).all() and k1_ < 1e-3, "the evaluation set or the model differs from selreset.py's run"
    extra = None
    for i, (name, sel_name, alpha) in enumerate(conds):
        if done[i]:
            continue
        if sel_name.startswith("foho"):
            while not (out / "sweep_sel.npz").exists():               # the held-out score is made beside this run
                time.sleep(60)
            extra = extra if extra is not None else np.load(out / "sweep_sel.npz")
        h.apply((extra if sel_name.startswith("foho") else sel)[sel_name], "reset", alpha)
        nll[i], ex[i] = h.evaluate()
        h.undo()
        if C.device() == "mps":
            torch.mps.empty_cache()                                   # the allocator's cache had grown to 48 GB by condition 21
        done[i] = True
        if i % 10 == 0 or i == len(conds) - 1:
            print(f"{run_} {i + 1}/{len(conds)} {name}: mean loss {nll[i].mean():.4f} (none {nll[0].mean():.4f}), {time.time() - t0:.0f}s", flush=True)
            save()
    again, _ = h.evaluate()
    rep = float(np.abs(again - nll[0]).max())
    save()
    json.dump(C.write_config(out, "config_sweep.json", run=run_, bos=True, dtype="float32", device_used=C.device(), n_conditions=len(conds), M_grid=m_grid(run_), K1_grid=K1_GRID,
                             none_against_first_run=k1_, K1_none_repeat=rep, seconds=time.time() - t0), open(out / "config_sweep.json", "w"), indent=1, default=str)
    assert rep < 1e-5, "K1"
    print(f"SELSWEEP_DONE {run_} {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- report
class Data:
    """per-person change in answer loss for every (arm, target group, size, alpha) that was run, from both files."""

    def __init__(self, run):
        out = out_dir(run)
        self.run, self.trained = run, C.TRAINED[run]
        self.sel, self.meta = load_arms(run)
        self.cal = json.load(open(out / "calib.json"))
        self.M, self.k1 = self.meta["M"], self.meta["k1"]
        self.alpha0 = {k: self.cal["sizes"][str(k)]["alpha"] for k in (self.M, self.k1)}
        z = np.load(out / "losses.npz")
        self.ppl, self.inv = np.unique(z["person"], return_inverse=True)
        self.cnt = np.bincount(self.inv)
        self.pg = np.zeros(len(self.ppl), int)
        self.pg[self.inv] = z["group"]
        self.v = {}                                                    # (arm, g, k, alpha) -> [draws] of per-person vectors
        base = z["nll"][0]
        for i, c in enumerate(z["cond"]):
            c = str(c)
            if c == "none" or not z["done"][i]:
                continue
            arm, g, k, interv, d = c.split("|")
            if interv != "reset":
                continue
            key = ("own", int(g), int(k), 0.05) if arm == "k2" else (arm, int(g), int(k), self.alpha0[int(k)])
            if arm == "own" and int(k) == self.k1 and d != "0":        # the sweep uses draw 0 of the true mask at 1%
                key = ("own_d" + d,) + key[1:]
            self.v.setdefault(key, []).append(self.pm(z["nll"][i] - base))
        self.n_sweep = 0
        if (out / "sweep_losses.npz").exists():
            s = np.load(out / "sweep_losses.npz")
            assert (s["person"] == z["person"]).all()
            for i, c in enumerate(s["cond"]):
                c = str(c)
                if c == "none" or not s["done"][i]:
                    continue
                arm, g, k, _, al = c.split("|")
                self.v.setdefault((arm, int(g), int(k), float(al[1:])), []).append(self.pm(s["nll"][i] - s["nll"][0]))
                self.n_sweep += 1
        self.v = {k: np.mean(x, 0) for k, x in self.v.items()}
        half = split_people(run)
        self.ev = np.array([half.get(p, -1) == 1 for p in self.ppl])
        rng = np.random.default_rng(0)
        self.members = {q: np.flatnonzero(self.pg == q) for q in self.trained}
        self.boot = {q: m[rng.integers(0, len(m), (B, len(m)))] for q, m in self.members.items()}
        m2 = {q: np.flatnonzero((self.pg == q) & self.ev) for q in self.trained}
        self.members_ev, self.boot_ev = m2, {q: m[rng.integers(0, len(m), (B, len(m)))] for q, m in m2.items()}

    def pm(self, x):
        return np.bincount(self.inv, x) / self.cnt

    def one(self, key, ev=False):
        """target group's rise, other trained groups' rise: point values and bootstrap draws [B]. None if not run."""
        if key not in self.v:
            return None
        v, g = self.v[key], key[1]
        mem, bt = (self.members_ev, self.boot_ev) if ev else (self.members, self.boot)
        oth = [q for q in self.trained if q != g]
        return (v[mem[g]].mean(), np.mean([v[mem[q]].mean() for q in oth]), v[bt[g]].mean(1), np.mean([v[bt[q]].mean(1) for q in oth], 0))

    def model(self, arm, k, alpha, ev=False):
        """mean over target groups. None unless every trained group was run."""
        r = [self.one((arm, g, k, alpha), ev) for g in self.trained]
        if any(x is None for x in r):
            return None
        return tuple(np.mean([x[i] for x in r], 0) for i in range(4))

    def alphas(self, arm, k):
        return sorted({key[3] for key in self.v if key[0] == arm and key[2] == k and self.model(arm, k, key[3]) is not None})


def ci(b):
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def fmt(x, lo_hi=None):
    return f"{x:+.2f}" + (f" ({lo_hi[0]:+.2f} to {lo_hi[1]:+.2f})" if lo_hi else "")


def at_level(x, y, level):
    """y where x first reaches level along the curve (points in order of alpha, starting at 0, 0). x, y: [..., n]. NaN if never."""
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    x = np.concatenate([np.zeros((len(x), 1)), x], 1)
    y = np.concatenate([np.zeros((len(y), 1)), y], 1)
    hit = x >= level
    j = hit.argmax(1)
    ok = hit.any(1) & (j > 0)
    j = np.where(ok, j, 1)
    r = np.arange(len(x))
    x0, x1, y0, y1 = x[r, j - 1], x[r, j], y[r, j - 1], y[r, j]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = y0 + (level - x0) / (x1 - x0) * (y1 - y0)
    return np.where(ok, out, np.nan)


def report(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run_, out = a.run, out_dir(a.run)
    D = Data(run_)
    M, k1, trained = D.M, D.k1, D.trained
    name = dict(run6="Neuron", runC="Layer-3", hybrid="Hybrid").get(run_, run_)
    size = {M: "mask size", k1: "1%"}
    arms_all = [r for r in ["own", "wrong_a", "wrong_b", "ekfac", "raw", "qnorm", "actc", "circuit", "fo"] if any(k[0] == r for k in D.v)]
    res = dict(run=run_, M=M, k1=k1, alpha0={str(k): v for k, v in D.alpha0.items()}, people={int(q): int(len(m)) for q, m in D.members.items()},
               sweep_conditions=D.n_sweep, per_group={}, sweep={}, matched={}, heldout={})
    md = [f"# Selection resets on {name}: per group, swept strength, matched collateral", "",
          f"Addendum to `report.md` (LOG.md, 2026-12-16 21:45). Rise in answer loss in nats, people as the unit ({', '.join(f'group {q}: {len(m)}' for q, m in D.members.items())}), "
          f"brackets: 95% intervals from {B:,} resamples of people within groups. Reset specificity: the target group's rise minus the mean rise of the other trained groups. "
          "The intervals cover the sampling of people only: there is one trained model, and three trained groups, so nothing here measures variation between groups or between training runs.", ""]

    # ---- 1. per group, at the calibrated strength
    md += ["## 1. Per target group, at the strength of `report.md`", "",
           "At 1% the true mask is its first random draw (`report.md` averages two draws); twins are the mean of their draws.", ""]
    for k in (M, k1):
        al = D.alpha0[k]
        md += [f"### {size[k].capitalize()} ({k:,} neurons), alpha = {al:g}", "",
               "| Selection | " + " | ".join(f"Group {g}: target / others | specificity" for g in trained) + " | Groups with interval above 0 |", "|---|" + "---|---|" * len(trained) + "---|"]
        for arm in arms_all + ["twin_" + r for r in arms_all if any(key[0] == "twin_" + r for key in D.v)]:
            row, pos = [], 0
            for g in trained:
                r = D.one((arm, g, k, al))
                if r is None:
                    row += ["", ""]
                    continue
                c = ci(r[2] - r[3])
                pos += c[0] > 0
                row += [f"{r[0]:+.2f} / {r[1]:+.2f}", fmt(r[0] - r[1], c)]
                res["per_group"][f"{arm}|{g}|{k}"] = dict(d_g=float(r[0]), d_other=float(r[1]), spec=float(r[0] - r[1]), spec_ci=c)
            lab = ("Twins of " + LAB[arm[5:]].lower()) if arm.startswith("twin_") else LAB.get(arm, arm) + (" (other)" if arm == "wrong_b" else "")
            md.append(f"| {lab} | " + " | ".join(row) + f" | {pos} of {len(trained)} |")
        md.append("")
        tw = [r for r in arms_all if (("twin_" + r), trained[0], k, al) in D.v]
        if tw:
            md += ["Specificity of the ranking minus that of its twins, per group (the same people, paired):", "", "| Selection | " + " | ".join(f"Group {g}" for g in trained) + " |", "|---|" + "---|" * len(trained)]
            for arm in tw:
                row = []
                for g in trained:
                    x, t = D.one((arm, g, k, al)), D.one(("twin_" + arm, g, k, al))
                    d = (x[2] - x[3]) - (t[2] - t[3])
                    row.append(fmt((x[0] - x[1]) - (t[0] - t[1]), ci(d)))
                    res["per_group"][f"{arm}-twin|{g}|{k}"] = dict(diff=float((x[0] - x[1]) - (t[0] - t[1])), ci=ci(d))
                md.append(f"| {LAB[arm]} | " + " | ".join(row) + " |")
            md.append("")

    # ---- 2. the sweep
    sw_arms = [r for r in arms_all if len(D.alphas(r, M)) > 1 or len(D.alphas(r, k1)) > 1]
    if sw_arms:
        md += ["## 2. Reset strength swept at both sizes", "",
               "Mean over the three target groups: target / others, then specificity. Empty: not run. At 1% the true mask is one random draw of 1% of it.", ""]
        for k in (M, k1):
            als = sorted({x for r in sw_arms for x in D.alphas(r, k)})
            md += [f"### {size[k].capitalize()} ({k:,} neurons)", "", "| Selection | " + " | ".join(f"alpha {x:g}" for x in als) + " |", "|---|" + "---|" * len(als)]
            for arm in sw_arms:
                row = []
                for al in als:
                    r = D.model(arm, k, al)
                    if r is None:
                        row.append("")
                        continue
                    c = ci(r[2] - r[3])
                    row.append(f"{r[0]:+.2f} / {r[1]:+.2f}; {fmt(r[0] - r[1], c)}")
                    res["sweep"][f"{arm}|{k}|{al:g}"] = dict(d_g=float(r[0]), d_other=float(r[1]), spec=float(r[0] - r[1]), spec_ci=c,
                                                             by_group={int(g): [float(x) for x in D.one((arm, g, k, al))[:2]] for g in trained})
                md.append(f"| {LAB[arm]} | " + " | ".join(row) + " |")
            md.append("")
        both = sorted(set(D.alphas("own", M)) & set(D.alphas("own", k1)))
        if both:
            md += ["### The two sizes at the same strength", "", "Reset specificity; and in brackets the share of the selection's whole damage to trained groups that falls on the target "
                   "(target / (target + 2 x others); one third: no selectivity).", "",
                   "| Selection | Size | " + " | ".join(f"alpha {x:g}" for x in both) + " |", "|---|---|" + "---|" * len(both)]
            for arm in sw_arms:
                for k in (M, k1):
                    row = []
                    for al in both:
                        r = D.model(arm, k, al)
                        row.append("" if r is None else f"{r[0] - r[1]:+.2f} [{r[0] / (r[0] + 2 * r[1]):.2f}]" if r[0] + 2 * r[1] > 0.05 else f"{r[0] - r[1]:+.2f} [-]")
                    if any(row):
                        md.append(f"| {LAB[arm]} | {size[k]} | " + " | ".join(row) + " |")
            md.append("")

        # ---- 3. matched collateral
        md += ["## 3. At matched collateral damage", "",
               "Along each selection's curve over alpha (straight lines between the strengths run, from zero): the target group's rise where the other trained groups' mean rise "
               "first reaches the level, and the reverse. `not reached`: the curve stays below the level at every strength run. Mean over target groups; intervals resample people "
               "and redo the interpolation.", ""]
        for what, levels in (("others", [0.1, 0.25, 0.5, 1.0]), ("target", [0.25, 0.5, 1.0, 2.0])):
            md += [f"Target group's rise at a fixed rise of the others:" if what == "others" else "Others' rise at a fixed rise of the target group:", "",
                   "| Selection | Size | " + " | ".join(f"{'others' if what == 'others' else 'target'} +{x:g}" for x in levels) + " |", "|---|---|" + "---|" * len(levels)]
            for arm in sw_arms:
                for k in (M, k1):
                    als = D.alphas(arm, k)
                    if len(als) < 2:
                        continue
                    r = [D.model(arm, k, al) for al in als]
                    tg, ot = np.array([x[0] for x in r]), np.array([x[1] for x in r])
                    tgb, otb = np.stack([x[2] for x in r], 1), np.stack([x[3] for x in r], 1)
                    row = []
                    for lv in levels:
                        p = at_level(ot, tg, lv)[0] if what == "others" else at_level(tg, ot, lv)[0]
                        bt = at_level(otb, tgb, lv) if what == "others" else at_level(tgb, otb, lv)
                        if np.isnan(p) or np.isnan(bt).mean() > 0.025:
                            row.append("not reached" if np.isnan(p) else f"{p:+.2f} (at the edge of the range)")
                        else:
                            row.append(fmt(p, ci(bt[~np.isnan(bt)])))
                        res["matched"][f"{arm}|{k}|{what}|{lv:g}"] = None if np.isnan(p) else float(p)
                    md.append(f"| {LAB[arm]} | {size[k]} | " + " | ".join(row) + " |")
            md.append("")

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
        for ax, k in zip(axes, (M, k1)):
            for arm in sw_arms:
                als = D.alphas(arm, k)
                if len(als) < 2:
                    continue
                r = [D.model(arm, k, al) for al in als]
                x, y = [0] + [v[1] for v in r], [0] + [v[0] for v in r]
                ax.plot(x, y, "-o", color=COL[arm], ms=4, lw=1.6, label=LAB[arm])
                for al, xx, yy in zip(als, x[1:], y[1:]):
                    ax.annotate(f"{al:g}", (xx, yy), fontsize=6.5, color=COL[arm], xytext=(3, 3), textcoords="offset points")
            lim = a.zoom
            ax.plot([0, lim], [0, lim], color="0.6", lw=0.8, ls="--")
            ax.set_xlim(-0.05, lim)
            ax.set_ylim(-0.1, lim * 1.6)
            ax.set_xlabel("Rise in answer loss of the other trained groups (nats)")
            ax.set_ylabel("Rise in answer loss of the target group (nats)")
            ax.set_title(f"{size[k].capitalize()}: {k:,} neurons", fontsize=10)
            ax.grid(alpha=0.25)
        axes[0].legend(fontsize=8, frameon=False, loc="upper left")
        fig.suptitle(f"{name}: target group's loss against the other groups' as the reset gets stronger\n(points: reset strength alpha; dashed: equal damage; above it the reset is "
                     f"selective; axes cut at {a.zoom:g} nats on the others; mean over 3 target groups; one training run)", fontsize=9.5)
        fig.tight_layout()
        fig.savefig(out / "sweep_curves.png", dpi=160)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
        for ax, k in zip(axes, (M, k1)):
            for arm in sw_arms:
                als = D.alphas(arm, k)
                if len(als) < 2:
                    continue
                r = [D.model(arm, k, al) for al in als]
                sp = np.array([v[0] - v[1] for v in r])
                c = np.array([ci(v[2] - v[3]) for v in r])
                ax.plot(als, sp, "-o", color=COL[arm], ms=4, lw=1.6, label=LAB[arm])
                ax.fill_between(als, c[:, 0], c[:, 1], color=COL[arm], alpha=0.15, lw=0)
            ax.axhline(0, color="0.5", lw=0.8)
            ax.set_xscale("log")
            ax.set_yscale("symlog", linthresh=0.5)
            ax.set_xlabel("Reset strength alpha")
            ax.set_title(f"{size[k].capitalize()}: {k:,} neurons", fontsize=10)
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Reset specificity (nats; linear below 0.5)")
        axes[0].legend(fontsize=8, frameon=False, loc="upper left")
        fig.suptitle(f"{name}: reset specificity against reset strength, at both sizes (bands: 95% over people; mean over 3 target groups; one training run)", fontsize=9.5)
        fig.tight_layout()
        fig.savefig(out / "sweep_spec.png", dpi=160)
        plt.close(fig)

    # ---- 4. held-out people
    if (out / "foho.json").exists():
        fj = json.load(open(out / "foho.json"))
        md += ["## 4. First-order score from held-out people", "",
               f"People of each trained group split in two (seed {SPLIT_SEED}). `held-out`: the score from the scoring half's Q-all prompts only "
               f"({', '.join(str(v['prompts']) + ' prompts of ' + str(v['people']) + ' people' for v in fj['groups'].values())}). Both rows are read on the evaluation half only "
               f"({', '.join(f'group {q}: {len(m)}' for q, m in D.members_ev.items())} people). The first-order score of `report.md` used every person's Q-all prompts; "
               "no Q-all prompt is among the evaluation prompts, but the people and their facts are the same.", "",
               "Share of the held-out score's top k also in the old score's top k: " +
               "; ".join(f"group {g}: {fj['top_k_shared_with_fo'][f'{g}|{M}']:.0%} at mask size, {fj['top_k_shared_with_fo'][f'{g}|{k1}']:.0%} at 1%" for g in trained) + ".", "",
               "| Selection | Size | alpha | Target / others | Specificity |", "|---|---|---|---|---|"]
        for k in (M, k1):
            for al in sorted({key[3] for key in D.v if key[0] == "foho" and key[2] == k}):
                for arm in ("own", "fo", "foho"):
                    r = D.model(arm, k, al, ev=True)
                    if r is None:
                        continue
                    c = ci(r[2] - r[3])
                    md.append(f"| {LAB[arm]} | {size[k]} | {al:g} | {r[0]:+.2f} / {r[1]:+.2f} | {fmt(r[0] - r[1], c)} |")
                    res["heldout"][f"{arm}|{k}|{al:g}"] = dict(d_g=float(r[0]), d_other=float(r[1]), spec=float(r[0] - r[1]), spec_ci=c)
        md.append("")

    # ---- per-group plot at the calibrated strength
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=False)
    for ax, k in zip(axes, (M, k1)):
        al, xs = D.alpha0[k], []
        show = [r for r in arms_all if r != "wrong_b"]
        for i, arm in enumerate(show):
            for j, g in enumerate(trained):
                r = D.one((arm, g, k, al))
                if r is None:
                    continue
                c = ci(r[2] - r[3])
                x = i + (j - 1) * 0.22
                ax.errorbar(x, r[0] - r[1], yerr=[[r[0] - r[1] - c[0]], [c[1] - (r[0] - r[1])]], fmt="osD"[j], color=COL.get(arm, "0.3"), ms=5, capsize=2, lw=1)
                t = D.one(("twin_" + arm, g, k, al))
                if t is not None:
                    ax.plot(x, t[0] - t[1], "_", color="0.35", ms=11, mew=1.6)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xticks(range(len(show)))
        ax.set_xticklabels([LAB[r].replace(" ", "\n", 1) for r in show], fontsize=7.5)
        ax.set_title(f"{size[k].capitalize()}: {k:,} neurons, alpha = {al:g}", fontsize=10)
        ax.grid(alpha=0.25, axis="y")
    axes[0].set_ylabel("Reset specificity (nats)")
    fig.suptitle(f"{name}: reset specificity per target group (markers left to right: groups {', '.join(map(str, trained))}; bars: 95% over people; grey dashes: the ranking's "
                 "random twins; one training run)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out / "per_group.png", dpi=160)
    plt.close(fig)

    json.dump(res, open(out / "sweep.json", "w"), indent=1)
    open(out / "sweep.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["foho", "run", "report"])
    ap.add_argument("run")
    ap.add_argument("--dev", default=None, help="mps: only after selreset.py k6 passed for this run")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--zoom", type=float, default=2.5)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    if a.dev:
        os.environ["LAB1B_DEVICE"] = a.dev
    dict(foho=foho, run=run, report=report)[a.part](a)
