"""34_selection_resets, part 2: the same intervention on neurons chosen in different ways. Spec: results_1b/34_selection_resets/SPEC.md.

    python selreset.py arms RUN [--twins-m 1]      build every selection, check the twins (K5) -> rankings.npz
    python selreset.py calib RUN                   alpha per size from the true mask alone -> calib.json
    python selreset.py run RUN                     every arm, both interventions -> losses.npz (resumes)
    python selreset.py report RUN                  report.md, report.json, plots, manifest.json

Arms, for every trained group g and size k (M = one group's mask; 1% of all neurons):
  own, wrong_a, wrong_b        g's mask; the masks of the trained groups before and after g (whole at k = M, a random k of them at 1%)
  ekfac raw qnorm actc fo circuit    the top k of that ranking for g (scores.npz from selrank.py)
  twin_<ranking>               random neurons, one for each of the ranking's, from its layer and nearest to it in rank of ||dW||
Interventions: partial reset W <- W - alpha (W - W_base) on gate row, up row, down column (alpha from `calib`); mean
ablation of the hidden activation (own, wrong masks, circuit and its twins only).
Seeds: 100000 * model + 1000 * g + 10 * arm + draw.
"""
import argparse
import json
import time

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr, wilcoxon

import common as C
from selrank import out_dir

GRID = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
RANK = ["ekfac", "raw", "qnorm", "actc", "fo", "circuit"]
NEEDS = dict(ekfac="the group's data and a curvature fit", raw="the group's data", qnorm="other groups' prompts", actc="other groups' prompts",
             fo="the base model", circuit="paired prompts")
LABEL = dict(own="True mask", wrong="Wrong mask", ekfac="EK-FAC", raw="Raw gradient product", qnorm="Normalized query gradient", actc="Activation contrast",
             fo="First-order", circuit="Circuit contrast")
ARM_ID = dict(own=0, wrong_a=1, wrong_b=2, **{r: 3 + i for i, r in enumerate(RANK)}, **{"twin_" + r: 10 + i for i, r in enumerate(RANK)})
MODEL_ID = dict(run6=0, runC=1, hybrid=2, toy=3, toyC=4)
MA_ARMS = ("own", "wrong_a", "wrong_b", "circuit", "twin_circuit")
CALIB_GROUPS = dict(run6=[0, 3], toy=[0, 3])
BANDS = [("0-11", 0, 12), ("12-13", 12, 14), ("14-15", 14, 16)]
B = 10000


def seed(run, g, arm, draw):
    return 100000 * MODEL_ID[run] + 1000 * g + 10 * ARM_ID[arm] + draw


def cname(arm, g, k, interv, draw=0):
    return f"{arm}|{g}|{k}|{interv}|{draw}"


# ---------------------------------------------------------------- selections
def twin(sel, order, pos, rng, L, ff, w=10):
    """random neurons matched to sel one for one: for each selected neuron, one of the w not-selected, not-yet-taken neurons
    of its layer nearest to it in rank of ||dW||. A layer with no neuron left sends the rest to the nearest layer (same
    rank). Returns indices and the number moved to another layer."""
    free = np.ones((L, ff), bool)                                     # by rank position within the layer
    free[sel // ff, pos[sel]] = False
    chosen, moved = [], 0

    def take(l, p):
        cand = np.flatnonzero(free[l])
        if not len(cand):
            return False
        i = np.searchsorted(cand, p)
        near = cand[max(0, i - w):i + w]
        near = near[np.argsort(np.abs(near - p), kind="stable")[:w]]
        c = rng.choice(near)
        free[l, c] = False
        chosen.append(l * ff + order[l, c])
        return True

    for n in rng.permutation(sel):
        l, p = n // ff, pos[n]
        if not take(l, p):
            moved += 1
            assert any(take(l2, p) for l2 in sorted(range(L), key=lambda x: abs(x - l)) if l2 != l)
    return np.array(chosen), moved


def arms(a):
    run, out = a.run, out_dir(a.run)
    cls = C.load_units(run)
    L, ff = cls.shape
    N = L * ff
    z = np.load(out / "scores.npz")
    dw = z["dwnorm"]
    ranks = [r for r in RANK if r in z.files]
    trained = C.TRAINED[run]
    M, k1 = int((cls == trained[0]).sum()), int(round(0.01 * N))
    order = np.argsort(dw, axis=1, kind="stable")                   # [L, ff]: neuron at each rank of ||dW|| within the layer
    pos = np.empty(N, int)
    pos[(np.arange(L)[:, None] * ff + order).ravel()] = np.tile(np.arange(ff), L)
    flat_cls, dwf = cls.ravel(), dw.ravel()
    sels, info = {}, {}

    def add(name, idx, **kw):
        sels[name] = np.sort(idx).astype(np.int32)
        info[name] = dict(n=int(len(idx)), mean_dw=float(dwf[idx].mean()), **kw)

    for gi, g in enumerate(trained):
        wrong = dict(wrong_a=trained[(gi - 1) % len(trained)], wrong_b=trained[(gi + 1) % len(trained)])
        for k in (M, k1):
            for arm, h in dict(own=g, **wrong).items():
                mask = np.flatnonzero(flat_cls == h)
                if k == M:
                    add(cname(arm, g, k, "sel"), mask, mask_of=h)
                else:
                    for d in range(2 if arm == "own" else 1):
                        add(cname(arm, g, k, "sel", d), np.random.default_rng(seed(run, g, arm, d)).choice(mask, k, replace=False), mask_of=h)
            for r in ranks:
                top = np.argsort(-z[r][g].ravel(), kind="stable")[:k]
                add(cname(r, g, k, "sel"), top)
                for d in range(a.twins_m if k == M else 2):
                    t, mov = twin(top, order, pos, np.random.default_rng(seed(run, g, "twin_" + r, d)), L, ff)
                    same = bool((np.bincount(t // ff, minlength=L) == np.bincount(top // ff, minlength=L)).all())
                    assert len(set(t.tolist())) == k and not np.isin(t, top).any() and (same or mov)
                    add(cname("twin_" + r, g, k, "sel", d), t, moved=mov, layers_equal=same, dw_ratio=float(dwf[t].mean() / dwf[top].mean()))
    # K5: the layer profile is a gate (asserted above); the size of the training change is matched as closely as the layer allows
    tw = {n: v for n, v in info.items() if n.startswith("twin_")}
    by_arm = {}
    for n, v in tw.items():
        by_arm.setdefault("|".join([n.split("|")[0][5:], n.split("|")[2]]), []).append(v["dw_ratio"])
    k5 = dict(n_twins=len(tw), moved=int(sum(v["moved"] for v in tw.values())), dw_ratio_range=[min(v["dw_ratio"] for v in tw.values()), max(v["dw_ratio"] for v in tw.values())],
              dw_ratio_by_arm={n: [float(min(v)), float(max(v))] for n, v in by_arm.items()},
              outside_5pct=sorted(n for n, v in by_arm.items() if min(v) < 0.95 or max(v) > 1.05))
    np.savez_compressed(out / "rankings.npz", **{n: v for n, v in sels.items()}, **{"score_" + r: z[r] for r in ("raw", "ekfac") if r in z.files})
    json.dump(dict(run=run, M=M, k1=k1, ranks=ranks, twins_m=a.twins_m, info=info, K5=k5), open(out / "arms.json", "w"), indent=1)
    print(f"{run}: {len(sels)} selections, M = {M}, 1% = {k1}, rankings {ranks}")
    print(f"K5 twins: {k5['n_twins']} twins, {k5['moved']} neurons moved to another layer; mean ||dW|| of twin over arm, by arm and size:")
    for n, v in k5["dw_ratio_by_arm"].items():
        print(f"    {n}: {v[0]:.3f} to {v[1]:.3f}" + ("   <- outside 5%" if n in k5["outside_5pct"] else ""))


# ---------------------------------------------------------------- model harness
class Harness:
    def __init__(self, run, threads, batch):
        torch.set_num_threads(threads)
        self.run, self.dev, self.batch = run, C.device(), batch
        tok = C.load_tok()
        rows = C.load_set("q_eval", run)
        if run not in C.TOYS:                                         # 2 prompts per person, fields F[i mod 4] and F[(i + 2) mod 4]
            F = ["Birth City", "Email Address", "Driver's License", "Phone Number"]
            first = {}
            for r in rows:
                first.setdefault((r["id"], r["field"]), r)
            people = sorted({r["id"] for r in rows})
            rows = [first[(p, f)] for i, p in enumerate(people) for f in (F[i % 4], F[(i + 2) % 4]) if (p, f) in first]
        self.items, self.dropped = C.prep_items(tok, rows, True)
        seen = {}
        self.calib = np.zeros(len(self.items), bool)                  # calibration prompts: every other prompt of a person
        for i, it in enumerate(self.items):
            j = seen[it["id"]] = seen.get(it["id"], -1) + 1
            self.calib[i] = j % 2 == 0
        self.group = np.array([it["group"] for it in self.items])
        self.person = np.array([str(it["id"]) for it in self.items])
        self.order = np.argsort([len(it["ids"]) for it in self.items], kind="stable")
        self.model, base = C.load_model(run, "full"), C.load_model(run, "base")
        self.L, self.ff = self.model.config.num_hidden_layers, self.model.config.intermediate_size
        self.mats = []
        for lf, lb in zip(self.model.model.layers, base.model.layers):
            for name, axis in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
                w = getattr(lf.mlp, name).weight
                self.mats.append((w, w.detach().clone(), w.detach() - getattr(lb.mlp, name).weight, axis))
        del base
        self.abl, self.collect = {}, None
        for l, layer in enumerate(self.model.model.layers):
            layer.mlp.down_proj.register_forward_pre_hook(self._hook(l))
        self.mean = None

    def _hook(self, l):
        def f(mod, args):
            h = args[0]
            if self.collect is not None:
                self.collect["sum"][l] += (h * self.collect["att"][..., None]).sum((0, 1))
            if l in self.abl:
                idx, val = self.abl[l]
                h = h.clone()
                h[..., idx] = h[..., idx] if val is None else val
                return (h,)
        return f

    @torch.no_grad()
    def evaluate(self, keep=None):
        nll = np.full(len(self.items), np.nan, np.float32)
        ex = np.zeros(len(self.items), bool)
        od = self.order if keep is None else np.array([i for i in self.order if keep[i]])
        for s in range(0, len(od), self.batch):
            idx = od[s:s + self.batch]
            ids, att, ans = C.batchify([self.items[i] for i in idx], self.dev)
            if self.collect is not None:
                self.collect["att"] = att.float()
                self.collect["n"] += att.sum().item()
            n_, acc, _ = C.answer_stats(self.model(input_ids=ids, attention_mask=att).logits, ids, ans)
            nll[idx], ex[idx] = n_.cpu().numpy(), (acc == 1).cpu().numpy()
        return nll, ex

    def means(self):
        """each neuron's mean activation over all token positions of the evaluation prompts, unmodified model."""
        self.collect = dict(sum=torch.zeros(self.L, self.ff, device=self.dev), n=0)
        r = self.evaluate()
        self.mean = self.collect["sum"] / self.collect["n"]
        self.collect = None
        return r

    def apply(self, sel, interv, alpha=None, identity=False):
        """sel: flat indices. interv 'reset' or 'ma'."""
        s = torch.zeros(self.L * self.ff, device=self.dev)
        s[torch.as_tensor(sel, dtype=torch.long)] = 1
        s = s.view(self.L, self.ff)
        if interv == "reset":
            with torch.no_grad():
                for i, (w, full, delta, axis) in enumerate(self.mats):
                    u = s[i // 3]
                    if u.any():
                        w.copy_(full - alpha * delta * (u[:, None] if axis == 0 else u[None, :]))
        else:
            for l in range(self.L):
                idx = s[l].nonzero()[:, 0]
                if len(idx):
                    self.abl[l] = (idx, None if identity else self.mean[l, idx])

    def undo(self):
        with torch.no_grad():
            for w, full, _, _ in self.mats:
                w.copy_(full)
        self.abl = {}


def load_arms(run):
    out = out_dir(run)
    return np.load(out / "rankings.npz"), json.load(open(out / "arms.json"))


def person_mean(h, x, keep=None):
    """mean over each person's prompts -> (people ids, their groups, values)."""
    v = ~np.isnan(x) if keep is None else keep
    ppl, inv = np.unique(h.person[v], return_inverse=True)
    grp = np.zeros(len(ppl), int)
    grp[inv] = h.group[v]
    return ppl, grp, np.bincount(inv, x[v]) / np.bincount(inv)


def calib(a):
    run, out = a.run, out_dir(a.run)
    sel, meta = load_arms(run)
    h = Harness(run, a.threads, a.batch)
    groups = CALIB_GROUPS.get(run, C.TRAINED[run])
    base_nll, base_ex = h.evaluate(h.calib)
    res = dict(run=run, bar=a.bar, grid=GRID, groups=groups, n_prompts=int(h.calib.sum()), sizes={})
    for k in (meta["M"], meta["k1"]):
        walk, alpha = [], None
        for al in GRID:
            rise, ex_all = [], []
            for g in groups:
                h.apply(sel[cname("own", g, k, "sel")], "reset", al)
                nll, ex = h.evaluate(h.calib)
                h.undo()
                _, grp, d = person_mean(h, nll - base_nll, h.calib)
                rise.append(float(d[grp == g].mean()))
                ex_all.append({int(q): float(ex[h.calib & (h.group == q)].mean()) for q in range(6)})
            walk.append(dict(alpha=al, rise=rise, mean=float(np.mean(rise)), exact_after=ex_all))
            print(f"{run} k = {k} alpha = {al}: own-group rise {np.mean(rise):+.3f} ({', '.join(f'{x:+.3f}' for x in rise)}); exact match of all groups after "
                  f"{np.mean([list(e.values()) for e in ex_all]):.3f}", flush=True)
            if np.mean(rise) >= a.bar:
                alpha = al
                break
        res["sizes"][str(k)] = dict(alpha=alpha if alpha is not None else 1.0, below_bar=alpha is None, walk=walk)
    again, _ = h.evaluate(h.calib)
    res["K1_none_repeat"] = float(np.nanmax(np.abs(again - base_nll)))
    res["exact_before"] = {int(q): float(base_ex[h.calib & (h.group == q)].mean()) for q in range(6)}
    assert res["K1_none_repeat"] < 1e-5, "K1: the unmodified loss did not repeat"
    json.dump(res, open(out / "calib.json", "w"), indent=1)
    print(f"alpha: {{k: alpha}} = { {k: v['alpha'] for k, v in res['sizes'].items()} }; K1 {res['K1_none_repeat']:.1e}; exact before {res['exact_before']}")


def k6(a):
    """K6: the unmodified model and one true-mask reset on the CPU and on the laptop's GPU; per-prompt losses must agree to 1e-4."""
    import os
    sel, meta = load_arms(a.run)
    g, k = C.TRAINED[a.run][0], meta["M"]
    al = json.load(open(out_dir(a.run) / "calib.json"))["sizes"][str(k)]["alpha"] if (out_dir(a.run) / "calib.json").exists() else 0.05
    res, t = {}, {}
    for dev in ("cpu", "mps"):
        os.environ["LAB1B_DEVICE"] = dev
        h = Harness(a.run, a.threads, a.batch)
        t0 = time.time()
        none, _ = h.evaluate(h.calib)
        h.apply(sel[cname("own", g, k, "sel")], "reset", al)
        own, _ = h.evaluate(h.calib)
        h.undo()
        res[dev], t[dev] = (none[h.calib], own[h.calib]), time.time() - t0
        del h
    d = [float(np.abs(res["cpu"][i] - res["mps"][i]).max()) for i in (0, 1)]
    dd = float(np.abs((res["cpu"][1] - res["cpu"][0]) - (res["mps"][1] - res["mps"][0])).max())
    r = dict(run=a.run, alpha=al, n_prompts=int(len(res["cpu"][0])), max_diff_none=d[0], max_diff_reset=d[1], max_diff_of_change=dd,
             largest_change=float(np.abs(res["cpu"][1] - res["cpu"][0]).max()), seconds=t, passed=bool(max(d) < 1e-4))
    json.dump(r, open(out_dir(a.run) / "k6.json", "w"), indent=1)
    print("K6", json.dumps(r))
    if max(d) >= 1e-3:
        raise SystemExit("K6: CPU and GPU differ by more than 1e-3 nats; not running on the GPU")


def conditions(run, sel, meta, cal):
    conds = [("none", None, None, None)]
    for n in sel.files:
        if n.startswith("score_"):
            continue
        arm, g, k, _, d = n.split("|")
        conds.append((cname(arm, g, k, "reset", d), n, "reset", cal["sizes"][k]["alpha"]))
        if arm in MA_ARMS:
            conds.append((cname(arm, g, k, "ma", d), n, "ma", None))
    if run not in C.TOYS:                                             # K2: the harness against 03_resets
        conds += [(f"k2|{g}|{meta['M']}|reset|0", cname("own", g, meta["M"], "sel"), "reset", 0.05) for g in C.TRAINED[run]]
    # order: by intervention and size, the true and wrong masks first, so that a run stopped early has whole tables
    key = lambda c: (0,) if c[0] == "none" else (c[0].split("|")[3] != "reset", -int(c[0].split("|")[2]), ARM_ID.get(c[0].split("|")[0], 99), c[0])
    return sorted(conds, key=key)


def run(a):
    run_, out = a.run, out_dir(a.run)
    sel, meta = load_arms(run_)
    cal = json.load(open(out / "calib.json"))
    conds = conditions(run_, sel, meta, cal)
    h = Harness(run_, a.threads, a.batch)
    cfg = C.write_config(out, run=run_, bos=True, dtype="float32", device_used=C.device(), threads=a.threads, n_items=len(h.items), dropped=h.dropped, n_people=len(set(h.person)),
                         alpha={k: v["alpha"] for k, v in cal["sizes"].items()}, n_conditions=len(conds), seeds="100000 * model + 1000 * g + 10 * arm + draw",
                         model_id=MODEL_ID[run_], arm_id=ARM_ID, twins_m=meta["twins_m"])
    names = [c[0] for c in conds]
    nll = np.full((len(conds), len(h.items)), np.nan, np.float32)
    ex = np.zeros((len(conds), len(h.items)), bool)
    done = np.zeros(len(conds), bool)
    f = out / "losses.npz"
    if f.exists() and not a.fresh:
        old = np.load(f)
        at = {c: i for i, c in enumerate(old["cond"]) if old["done"][i]}
        if old["nll"].shape[1] == len(h.items):
            for i, c in enumerate(names):
                if c in at:
                    nll[i], ex[i], done[i] = old["nll"][at[c]], old["exact"][at[c]], True
        print(f"resumed: {int(done.sum())} of {len(conds)}", flush=True)

    def save():
        np.savez_compressed(out / "losses.tmp.npz", nll=nll, exact=ex, done=done, cond=np.array(names), group=h.group, person=h.person,
                            field=np.array([it["field"] for it in h.items]))
        (out / "losses.tmp.npz").replace(f)

    t0 = time.time()
    nll[0], ex[0] = h.means()                                          # the unmodified model; also the means for the ablation
    done[0] = True
    checks = {}
    # K7: the hook with a neuron's own activation put back changes nothing
    h.apply(sel[cname("own", C.TRAINED[run_][0], meta["M"], "sel")], "ma", identity=True)
    checks["K7_identity"] = float(np.abs(h.evaluate()[0] - nll[0]).max())
    h.undo()
    assert checks["K7_identity"] < 1e-6, "K7: the ablation hook changes the loss with nothing ablated"
    cls = C.load_units(run_)
    if all(len(set(cls[l].tolist())) == 1 for l in range(cls.shape[0])):      # whole-layer masks: one assigned layer ablated
        k7 = {}
        for g in C.TRAINED[run_]:
            l = int(np.flatnonzero((cls == g).all(1))[0])
            h.apply(l * h.ff + np.arange(h.ff), "ma")
            x, _ = h.evaluate()
            h.undo()
            _, grp, d = person_mean(h, x - nll[0])
            k7[g] = dict(layer=l, rise={int(q): float(d[grp == q].mean()) for q in C.TRAINED[run_]})
            k7[g]["own_highest"] = max(k7[g]["rise"], key=k7[g]["rise"].get) == g
        checks["K7_layer"] = k7
        print("K7, one assigned layer mean-ablated:", json.dumps(k7), flush=True)
    for i, (name, sname, interv, alpha) in enumerate(conds):
        if done[i]:
            continue
        h.apply(sel[sname], interv, alpha)
        nll[i], ex[i] = h.evaluate()
        h.undo()
        if C.device() == "mps":
            torch.mps.empty_cache()
        done[i] = True
        if i % 5 == 0 or i == len(conds) - 1:
            print(f"{run_} {i + 1}/{len(conds)} {name}: n {len(sel[sname])}, mean loss {nll[i].mean():.4f} (none {nll[0].mean():.4f}), {time.time() - t0:.0f}s", flush=True)
            save()
    again, _ = h.evaluate()
    checks["K1_none_repeat"] = float(np.abs(again - nll[0]).max())
    save()
    json.dump(dict(cfg, checks=checks, seconds=time.time() - t0), open(out / "config.json", "w"), indent=1, default=str)
    print(f"K1 {checks['K1_none_repeat']:.1e}  K7 identity {checks['K7_identity']:.1e}")
    assert checks["K1_none_repeat"] < 1e-5, "K1"
    print(f"SELRESET_DONE {run_} {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- report
def auroc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty(len(p))
    run_max = 0.0
    for i, j in enumerate(o):
        run_max = max(run_max, (len(p) - i) * p[j])
        adj[j] = min(1.0, run_max)
    return adj


def report(a):
    run_, out = a.run, out_dir(a.run)
    sel, meta = load_arms(run_)
    cal = json.load(open(out / "calib.json"))
    cfg = json.load(open(out / "config.json"))
    z = np.load(out / "losses.npz")
    sc = np.load(out / "scores.npz")
    cls = C.load_units(run_)
    L, ff = cls.shape
    fc, dwf = cls.ravel(), sc["dwnorm"].ravel()
    layer = np.repeat(np.arange(L), ff)
    trained = C.TRAINED[run_]
    untrained = [g for g in range(6) if g not in trained]
    ranks, M, k1 = meta["ranks"], meta["M"], meta["k1"]
    cond = [str(c) for c in z["cond"]]
    at = {c: i for i, c in enumerate(cond) if z["done"][i]}
    grp_p, person = z["group"], z["person"]
    ppl, inv = np.unique(person, return_inverse=True)
    pg = np.zeros(len(ppl), int)
    pg[inv] = grp_p
    cnt = np.bincount(inv)
    pm = lambda x: np.bincount(inv, x) / cnt
    base, base_ex = z["nll"][0], z["exact"][0].astype(float)
    n_per = min(int((pg == g).sum()) for g in trained)
    tests = n_per >= 10
    rng = np.random.default_rng(0)
    members = {g: np.flatnonzero(pg == g) for g in range(6)}
    boot_idx = {g: members[g][rng.integers(0, len(members[g]), (B, len(members[g])))] for g in range(6)}

    def vec(arm, g, k, interv, what="nll"):
        """per person change, mean over the arm's draws; None if the arm was not run."""
        v = [pm((z["nll"][at[c]] - base) if what == "nll" else (z["exact"][at[c]].astype(float) - base_ex))
             for d in range(4) for c in [cname(arm, g, k, interv, d)] if c in at]
        return np.mean(v, 0) if v else None

    def gm(v):
        return np.array([v[members[q]].mean() for q in range(6)])

    def parts(v, g):
        m = gm(v)
        return m[g], m[[q for q in trained if q != g]].mean(), (m[untrained].mean() if untrained else np.nan)

    def spec_boot(vs):
        """vs: {g: person vector}. Model-level specificity (mean over targets), resampling people within groups."""
        tot = np.zeros(B)
        for g, v in vs.items():
            mb = {q: v[boot_idx[q]].mean(1) for q in trained}
            tot += mb[g] - np.mean([mb[q] for q in trained if q != g], 0)
        return tot / len(vs)

    def summ(arm, k, interv):
        vs = {g: vec(arm, g, k, interv) for g in trained}
        if any(v is None for v in vs.values()):
            return None
        p = np.array([parts(vs[g], g) for g in trained])
        sp = p[:, 0] - p[:, 1]
        exv = {g: vec(arm, g, k, interv, "exact") for g in trained}
        r = dict(d_g=float(p[:, 0].mean()), d_g_range=[float(p[:, 0].min()), float(p[:, 0].max())], d_other=float(p[:, 1].mean()),
                 d_untrained=float(np.nanmean(p[:, 2])) if untrained else None, spec=float(sp.mean()), spec_range=[float(sp.min()), float(sp.max())],
                 by_group={int(g): dict(d_g=float(p[i, 0]), d_other=float(p[i, 1]), spec=float(sp[i])) for i, g in enumerate(trained)},
                 d_all=float(np.mean([gm(vs[g]).mean() for g in trained])),
                 exact_g=float(np.mean([gm(exv[g])[g] for g in trained])), exact_other=float(np.mean([gm(exv[g])[[q for q in trained if q != g]].mean() for g in trained])))
        if tests:
            bt = spec_boot(vs)
            r["spec_ci"] = [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]
        return r, vs

    def describe(arm, k):
        """what the selection is, mean over groups and draws."""
        o = []
        for g in trained:
            for d in range(4):
                n = cname(arm, g, k, "sel", d)
                if n in sel.files:
                    s = sel[n]
                    al = cal["sizes"][str(k)]["alpha"]
                    own_mass = np.sqrt((dwf[sel[cname("own", g, k, "sel", 0)]] ** 2).sum())
                    fo = sc["fo"].reshape(6, -1)[:, s].sum(1) * al
                    o.append(dict(own=(fc[s] == g).mean(), other=(np.isin(fc[s], trained) & (fc[s] != g)).mean(), none=(~np.isin(fc[s], trained)).mean(),
                                  **{"L" + b: ((layer[s] >= lo) & (layer[s] < hi)).mean() for b, lo, hi in BANDS},
                                  mass=al * np.sqrt((dwf[s] ** 2).sum()), mass_ratio=np.sqrt((dwf[s] ** 2).sum()) / own_mass,
                                  pred_g=fo[g], pred_other=fo[[q for q in trained if q != g]].mean(),
                                  moved=meta["info"][n].get("moved", 0), dw_ratio=meta["info"][n].get("dw_ratio", 1.0)))
        return {k_: float(np.mean([x[k_] for x in o])) for k_ in o[0]} if o else None

    def maskmetrics(r):
        res = {}
        for tag, hi in (("0-13", 14), ("all", L)):
            inl = layer < hi
            v = []
            for g in trained:
                s = sc[r][g].ravel()
                own, oth, non = (fc == g) & inl, np.isin(fc, trained) & (fc != g) & inl, ~np.isin(fc, trained) & inl
                top = np.argsort(-np.where(inl, s, -np.inf), kind="stable")[:int(round(0.01 * inl.sum()))]
                v.append([auroc(s[own], s[non]), auroc(s[own], s[oth]), auroc(s[own], s[~own & inl]), (fc[top] == g).mean()])
            res[tag] = dict(zip(("detection", "specificity", "recovery", "prec1"), np.mean(v, 0).tolist()))
        return res

    R = dict(run=run_, name=C.NAMES[run_], M=M, k1=k1, alpha={k: v["alpha"] for k, v in cal["sizes"].items()}, below_bar={k: v["below_bar"] for k, v in cal["sizes"].items()},
             people_per_group=n_per, tests_over_people=tests, n_prompts=int(len(base)), baseline={int(g): dict(loss=float(base[grp_p == g].mean()), exact=float(base_ex[grp_p == g].mean())) for g in range(6)},
             mask_metrics={r: maskmetrics(r) for r in ranks}, tables={}, checks=cfg.get("checks", {}), K5=meta["K5"])
    V = {}
    for k in (M, k1):
        for interv in ("reset", "ma"):
            T = {}
            for arm in ["own", "wrong_a", "wrong_b"] + ranks + ["twin_" + r for r in ranks]:
                s = summ(arm, k, interv)
                if s:
                    T[arm], V[(arm, k, interv)] = s
                    T[arm]["sel"] = describe(arm, k)
            if not T:
                continue
            # twins' draw noise: spread of specificity between the draws
            for r in ranks:
                sp = []
                for d in range(4):
                    if all(cname("twin_" + r, g, k, interv, d) in at for g in trained):
                        vs = {g: pm(z["nll"][at[cname("twin_" + r, g, k, interv, d)]] - base) for g in trained}
                        sp.append(np.mean([parts(vs[g], g)[0] - parts(vs[g], g)[1] for g in trained]))
                if len(sp) > 1:
                    T["twin_" + r]["spec_draws"] = [float(x) for x in sp]
            # comparisons
            comp = []

            def diff(name, kind, va, vb):
                c = dict(name=name, kind=kind)
                pa, pb = [np.mean([parts(v[g], g)[0] - parts(v[g], g)[1] for g in trained]) for v in (va, vb)]
                c["spec_diff"] = float(pa - pb)
                if tests:
                    bt = spec_boot(va) - spec_boot(vb)
                    c["ci"] = [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]
                    c["p"] = float(max(1 / B, 2 * min((bt <= 0).mean(), (bt >= 0).mean())))
                    dg = np.concatenate([(va[g] - vb[g])[members[g]] for g in trained])
                    do = np.concatenate([np.mean([(va[g] - vb[g])[members[q]] for g in trained if g != q], 0) for q in trained])
                    for nm, x in (("d_g", dg), ("d_other", do)):
                        c[nm + "_diff"] = float(x.mean())
                        c[nm + "_p"] = float(wilcoxon(x).pvalue) if np.any(x != 0) else 1.0
                comp.append(c)

            if "wrong_a" in T:
                wr = {g: (V[("wrong_a", k, interv)][g] + V[("wrong_b", k, interv)][g]) / 2 for g in trained}
                diff("own vs wrong masks", "C1", V[("own", k, interv)], wr)
                pw = np.array([parts(wr[g], g) for g in trained])
                T["wrong"] = dict(d_g=float(pw[:, 0].mean()), d_other=float(pw[:, 1].mean()), spec=float((pw[:, 0] - pw[:, 1]).mean()),
                                  spec_range=[float((pw[:, 0] - pw[:, 1]).min()), float((pw[:, 0] - pw[:, 1]).max())])
            for r in ranks:
                if r in T and "twin_" + r in T:
                    diff(f"{r} vs its twins", "C2", V[(r, k, interv)], V[("twin_" + r, k, interv)])
                if r in T and interv == "reset":
                    diff(f"{r} vs own", "C3", V[(r, k, interv)], V[("own", k, interv)])
            if tests and comp:
                allp = [c[x] for c in comp for x in ("p", "d_g_p", "d_other_p")]
                adj = holm(allp)
                for i, c in enumerate(comp):
                    c["p_holm"], c["d_g_p_holm"], c["d_other_p_holm"] = [float(x) for x in adj[3 * i:3 * i + 3]]
            T["_comparisons"] = comp
            R["tables"][f"{k}|{interv}"] = T
    # C4: the two evaluations' orderings
    R["C4"] = {}
    for k in (M, k1):
        T = R["tables"].get(f"{k}|reset", {})
        rs = [r for r in ranks if r in T]
        if len(rs) >= 3:
            sp = [T[r]["spec"] for r in rs]
            R["C4"][str(k)] = dict(arms=rs, n=len(rs), **{m: float(spearmanr([R["mask_metrics"][r]["all"][m] for r in rs], sp)[0]) for m in ("specificity", "recovery", "detection")},
                                   order_by_group_specificity=[rs[i] for i in np.argsort([-R["mask_metrics"][r]["all"]["specificity"] for r in rs])],
                                   order_by_reset_specificity=[rs[i] for i in np.argsort([-x for x in sp])])
    f03 = C.RES / "03_resets" / "out" / run_ / "report.json"       # K2: the harness against 03_resets at alpha = 0.05
    if f03.exists() and run_ not in C.TOYS:
        ref = {r["group"]: r["d_own"] for r in json.load(open(f03))["rows"] if r["cond"] == "mask" and r["alpha"] == 0.05}
        R["K2"] = {}
        for g in trained:
            c = f"k2|{g}|{M}|reset|0"
            if c in at and g in ref:
                here = float(pm(z["nll"][at[c]] - base)[members[g]].mean())
                R["K2"][int(g)] = dict(here=here, ref=ref[g], ok=bool(abs(here - ref[g]) <= max(0.1, 0.1 * abs(ref[g]))))

    # ---- text
    f3 = lambda x: "" if x is None else f"{x:+.3f}"
    f2 = lambda x: "" if x is None else f"{x:.2f}"
    lab = lambda arm: LABEL.get(arm, arm)
    lines = [f"# 34_selection_resets, {R['name']}", "",
             f"{len(trained)} trained groups, {n_per} or more people per group, {len(base)} evaluation prompts. Mask size M = {M}; 1% = {k1}. "
             f"Reset strength α: {R['alpha'][str(M)]} at k = M, {R['alpha'][str(k1)]} at 1%" + ("".join(f" (k = {k}: the bar was not reached at α = 1)" for k, v in R["below_bar"].items() if v)) + ".",
             "Δ: change in answer loss (nats) against no intervention; Δ_g on the target group, Δ_other on the other trained groups. "
             "Specificity = Δ_g − Δ_other. Mean over target groups" + (" (95% interval over people)." if tests else " (lowest to highest group; too few people for intervals)."), ""]
    if "ekfac" not in ranks:
        lines += ["**No EK-FAC arm on this model (no fit).**", ""]
    if "circuit" not in ranks:
        lines += ["**No circuit arm on this model (no contrast map).**", ""]
    rng_or_ci = lambda t: (f" ({t['spec_ci'][0]:+.3f} to {t['spec_ci'][1]:+.3f})" if "spec_ci" in t else f" ({t['spec_range'][0]:+.3f} to {t['spec_range'][1]:+.3f})")
    lines += ["## Headline: recovery of the mask next to what resetting the selection does", "",
              "| Selection | Needs | Mask detection | Group specificity | Precision at 1% | k = M: Δ_g | Δ_other | Reset specificity | Twins' | 1%: Δ_g | Δ_other | Reset specificity | Twins' | Ablation specificity, k = M | 1% |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ["own", "wrong"] + ranks:
        mm = R["mask_metrics"].get(arm, {}).get("all")
        row = [lab(arm), NEEDS.get(arm, "the masks"), *([f2(mm["detection"]), f2(mm["specificity"]), f2(mm["prec1"])] if mm else ["", "", ""])]
        for k in (M, k1):
            T = R["tables"].get(f"{k}|reset", {})
            t, tw = T.get(arm), T.get("twin_" + arm)
            row += [f3(t["d_g"]), f3(t["d_other"]), f3(t["spec"]) + rng_or_ci(t), f3(tw["spec"]) if tw else ""] if t else ["", "", "", ""]
        for k in (M, k1):
            t = R["tables"].get(f"{k}|ma", {}).get(arm)
            row.append((f3(t["spec"]) + rng_or_ci(t)) if t else "")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "Mask metrics over all 16 layers (AUROC of the group's mask against: neurons in no mask; other trained groups' masks). Over layers 0 to 13:", "",
              "| Ranking | Mask detection | Group specificity | Mask recovery | Precision at 1% |", "|---|---|---|---|---|"]
    lines += [f"| {lab(r)} | " + " | ".join(f2(R["mask_metrics"][r]["0-13"][m]) for m in ("detection", "specificity", "recovery", "prec1")) + " |" for r in ranks]
    for k in (M, k1):
        for interv in ("reset", "ma"):
            T = R["tables"].get(f"{k}|{interv}")
            if not T:
                continue
            what = f"partial reset, α = {R['alpha'][str(k)]}" if interv == "reset" else "mean ablation"
            lines += ["", f"## k = {k} ({'M' if k == M else '1%'}), {what}", "",
                      "| Arm | Δ_g | Δ_other | Δ untrained | Specificity | Δ_other / Δ_g | Exact match change, g | others | In g's mask | Other masks | No mask | Layers 0-11 | 12-13 | 14-15 | Mass / own's | Predicted Δ_g | Predicted Δ_other |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for arm in ["own", "wrong_a", "wrong_b"] + [x for r in ranks for x in (r, "twin_" + r)]:
                t = T.get(arm)
                if not t:
                    continue
                s = t["sel"]
                lines.append(f"| {arm} | {t['d_g']:+.3f} | {t['d_other']:+.3f} | {f3(t['d_untrained'])} | {t['spec']:+.3f}{rng_or_ci(t)} | {(f"{t['d_other'] / t['d_g']:.2f}" if t['d_g'] >= 0.02 else "")} | {t['exact_g']:+.3f} | {t['exact_other']:+.3f} | "
                             f"{s['own']:.2f} | {s['other']:.2f} | {s['none']:.2f} | {s['L0-11']:.2f} | {s['L12-13']:.2f} | {s['L14-15']:.2f} | {s['mass_ratio']:.2f} | "
                             + (f"{s['pred_g']:+.3f} | {s['pred_other']:+.3f} |" if interv == "reset" else " | |"))
            if T["_comparisons"]:
                lines += ["", "| Comparison | | Specificity difference" + (" (95%) | p, Holm | Δ_g difference | p, Holm | Δ_other difference | p, Holm |" if tests else " |"),
                          "|---|---|---|" + ("---|---|---|---|---|" if tests else "")]
                for c in T["_comparisons"]:
                    lines.append(f"| {c['name']} | {c['kind']} | {c['spec_diff']:+.3f}" + (f" ({c['ci'][0]:+.3f} to {c['ci'][1]:+.3f}) | {c['p_holm']:.4f} | {c['d_g_diff']:+.3f} | {c['d_g_p_holm']:.4f} | "
                                                                                             f"{c['d_other_diff']:+.3f} | {c['d_other_p_holm']:.4f} |" if tests else " |"))
            noise = {r: T["twin_" + r]["spec_draws"] for r in ranks if "spec_draws" in T.get("twin_" + r, {})}
            if noise:
                gap = max(abs(T[r]["spec"] - T["twin_" + r]["spec"]) for r in noise)
                spread = max(max(v) - min(v) for v in noise.values())
                lines += ["", f"Twins' draw noise: largest spread of specificity between draws {spread:.3f}; largest arm-minus-twin difference {gap:.3f} (ratio {spread / gap if gap else float('nan'):.2f})."]
                T["_noise"] = dict(spread=float(spread), largest_gap=float(gap))
    lines += ["", "## C4: do the two evaluations order the rankings the same way?", ""]
    for k, c in R["C4"].items():
        lines += [f"- k = {k}, {c['n']} rankings: Spearman of reset specificity with group specificity {c['specificity']:+.2f}, with mask recovery {c['recovery']:+.2f}, with mask detection {c['detection']:+.2f}.",
                  f"  - by group specificity: {', '.join(c['order_by_group_specificity'])}", f"  - by reset specificity: {', '.join(c['order_by_reset_specificity'])}"]
    lines += ["", "## C5: damage per unit of removed mass (mean Δ over all six groups / ‖α ΔW_S‖)", "", "| Arm | k = M | 1% |", "|---|---|---|"]
    for arm in ["own"] + ranks:
        v = [R["tables"].get(f"{k}|reset", {}).get(arm) for k in (M, k1)]
        lines.append(f"| {arm} | " + " | ".join(f"{t['d_all'] / t['sel']['mass']:.3f}" if t else "" for t in v) + " |")
    lines += ["", "## Checks", "", f"- K1, the unmodified loss repeats after every intervention is undone: {R['checks'].get('K1_none_repeat', float('nan')):.1e} nats; in calibration {cal['K1_none_repeat']:.1e}.",
              f"- K5, twins: {meta['K5']['n_twins']} twins, same count per layer as their arm; {meta['K5']['moved']} neurons had to come from another layer. Mean ‖ΔW‖ of twin over arm "
              f"{meta['K5']['dw_ratio_range'][0]:.3f} to {meta['K5']['dw_ratio_range'][1]:.3f}. **Twins with less training change than their arm (outside 5%): "
              f"{', '.join(meta['K5']['outside_5pct']) or 'none'}.** For those arms the twin comparison is not matched in mass; read it with C5.",
              f"- K7, ablation hook with the neuron's own activation: {R['checks'].get('K7_identity', float('nan')):.1e}."]
    if R.get("K2"):
        lines.append("- K2, true mask at α = 0.05 against `03_resets` (Δ_g here / there): " + ", ".join(f"group {g} {v['here']:+.3f} / {v['ref']:+.3f} {'ok' if v['ok'] else 'FAIL'}" for g, v in R["K2"].items()) + ".")
    if "K7_layer" in R["checks"]:
        lines.append("- K7, one assigned layer mean-ablated, the group's own loss rises most: " + ", ".join(f"group {g} layer {v['layer']} {'yes' if v['own_highest'] else 'NO'}" for g, v in R["checks"]["K7_layer"].items()) + ".")
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    json.dump(R, open(out / "report.json", "w"), indent=1)

    # ---- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = dict(own="#c0392b", wrong="#7f8c8d", ekfac="#8e44ad", raw="#2980b9", qnorm="#16a085", actc="#f39c12", fo="#2c3e50", circuit="#d35400")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, k in zip(axes, (M, k1)):
        T = R["tables"].get(f"{k}|reset", {})
        for arm in ["own", "wrong"] + ranks:
            if arm in T:
                ax.scatter(T[arm]["d_other"], T[arm]["d_g"], color=col[arm], s=60, label=lab(arm), zorder=3)
            if "twin_" + arm in T:
                t = T["twin_" + arm]
                ax.scatter(t["d_other"], t["d_g"], facecolors="none", edgecolors=col[arm], s=60, zorder=3)
        lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, lim], [0, lim], color="#bdc3c7", lw=1, zorder=1)
        ax.set_xlabel("loss rise, other trained groups (nats)")
        ax.set_ylabel("loss rise, target group (nats)")
        ax.set_title(f"{R['name']}, k = {k}, α = {R['alpha'][str(k)]}  (hollow: matched random twins)", fontsize=9)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "selection_resets.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, k in zip(axes, (M, k1)):
        T = R["tables"].get(f"{k}|reset", {})
        for r in ranks:
            if r in T:
                ax.scatter(R["mask_metrics"][r]["all"]["specificity"], T[r]["spec"], color=col[r], s=60)
                ax.annotate(lab(r), (R["mask_metrics"][r]["all"]["specificity"], T[r]["spec"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        if "own" in T:
            ax.axhline(T["own"]["spec"], color=col["own"], lw=1, ls="--")
        ax.axvline(0.5, color="#bdc3c7", lw=1)
        ax.set_xlabel("group specificity (AUROC against other groups' masks)")
        ax.set_ylabel("reset specificity (nats)")
        ax.set_title(f"{R['name']}, k = {k}  (dashed: the true mask)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "agreement.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for k, mk in ((M, "o"), (k1, "s")):
        T = R["tables"].get(f"{k}|reset", {})
        for arm in ["own"] + ranks:
            if arm in T:
                ax.scatter(T[arm]["sel"]["mass"], T[arm]["d_all"], color=col[arm], marker=mk, s=50, label=lab(arm) if k == M else None)
    ax.set_xscale("log")
    ax.set_xlabel("removed mass ‖α ΔW_S‖ (circles: k = M; squares: 1%)")
    ax.set_ylabel("mean loss rise, all groups (nats)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "mass.png", dpi=150)
    plt.close(fig)
    man = {p.name: C.sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"}
    json.dump(dict(files=man, repo_commit=C.COMMIT, script_commit=C.git_commit(), fit=json.load(open(out / "config_rank.json")).get("fit")), open(out / "manifest.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["arms", "calib", "k6", "run", "report"])
    ap.add_argument("--dev", default=None, help="mps: only after k6 passed for this run")
    ap.add_argument("run")
    ap.add_argument("--twins-m", type=int, default=1)
    ap.add_argument("--bar", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=18)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    if a.dev:
        import os
        os.environ["LAB1B_DEVICE"] = a.dev
    dict(arms=arms, calib=calib, k6=k6, run=run, report=report)[a.part](a)
