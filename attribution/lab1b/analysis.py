"""Plots and second-level numbers for the 1B rerun, from the files the GPU jobs wrote. CPU, laptop.

    python analysis.py scores RUN      02_scores: M3 in three numbers, top-1% classes, per-layer AUROC, activation size, first-order totals
    python analysis.py circuits RUN    05_circuit_name: both answers per edit, by pair type and by field; same against different groups
    python analysis.py mattr RUN       04_mattr: held-out curves, where the top 1% sits, overlap between groups
    python analysis.py format          06_prompt_format: both formats on all of Q-all
Each writes pngs into the test folder and a json of the numbers quoted in RESULTS.md into <test>/out/<run>/analysis.json.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu

import common as C
from metrics import auroc, load_scores

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
COL = dict(own="#c0392b", other="#2980b9", untrained="#7f8c8d", web="#f39c12", rest="#bdc3c7")


def scores(run):
    d = C.RES / "02_scores"
    o = d / "out" / run
    cls = C.load_units(run)
    L, ff = cls.shape
    trained = C.TRAINED[run]
    untrained = [g for g in range(6) if g not in trained]
    S, flat = load_scores(o, [])
    M = json.load(open(o / "metrics.json"))["scores"]
    res = {}
    has_web = (cls == C.WEB).any()

    # raw activation size as a score (S1): mean |h| on a group's prompts, trained and base model
    z = np.load(o / "act.npz")
    w = (z["n"] / z["n"].sum(1, keepdims=True))[:, :, None, None]
    for pi, pos in enumerate(z["pos"]):
        S[f"actsize_{pos}"] = dict(all=(z["act_full"][pi] * w).sum(1))
        S[f"actsize_{pos}@base"] = dict(all=(z["act_base"][pi] * w).sum(1))

    def m3(s, g):
        v = [auroc(s[l][cls[l] == g], s[l][cls[l] == C.WEB]) for l in range(L) if (cls[l] == g).any() and (cls[l] == C.WEB).any()]
        return float(np.mean(v)) if v else np.nan

    def m2(s, g):
        return auroc(s[cls == g], s[np.isin(cls, trained) & (cls != g)])

    show = ["firstorder", "snip", "fisher", "gradnorm", "actsize_name", "actsize_last", "actsize_answer", "act_ratio_name", "act_ratio_last", "act_ratio_answer",
            "actchange_name", "actsize_name@base", "act_ratio_name@base"]
    show = [s for s in show if s in S]
    if has_web:
        # ---- figure 1: M3 as three numbers
        fig, ax = plt.subplots(figsize=(11, 4.2))
        tab = {}
        for i, name in enumerate(show):
            own = [m3(S[name]["all"][g], g) for g in trained]
            oth = [np.mean([m3(S[name]["all"][h], g) for h in trained if h != g]) for g in trained]
            unt = [np.mean([m3(S[name]["all"][h], g) for h in untrained]) for g in trained] if untrained else None
            tab[name] = dict(own=own, other=oth, untrained=unt)
            for j, (k, v) in enumerate((("own", own), ("other", oth), ("untrained", unt))):
                if v is None:
                    continue
                ax.bar(i + (j - 1) * 0.26, np.mean(v), 0.24, color=COL[k], label={"own": "the group's own questions", "other": "other trained groups' questions", "untrained": "untrained groups' questions"}[k] if i == 0 else None)
                ax.plot([i + (j - 1) * 0.26] * len(v), v, "k.", ms=3)
        if "dwnorm" in flat:
            v = [m3(flat["dwnorm"], g) for g in trained]
            tab["dwnorm"] = dict(own=v)
            ax.bar(len(show), np.mean(v), 0.24, color="k", label="no questions (‖ΔW‖)")
            ax.plot([len(show)] * len(v), v, "w.", ms=3)
        ax.axhline(0.5, color="k", lw=0.6, ls=":")
        ax.set_xticks(range(len(show) + ("dwnorm" in flat)), show + (["dwnorm"] if "dwnorm" in flat else []), rotation=35, ha="right")
        ax.set_ylabel("AUROC inside a layer:\nmasked neurons against unmasked neurons")
        ax.set_ylim(0.2, 1.18)
        ax.set_title(f"{C.NAMES[run]}: does a score pick a group's masked neurons out of their layer, and does it depend on whose questions are asked?\n"
                     "Bars: mean over trained groups; dots: each group. 0.5 = chance. @base = the same score on the base model.", fontsize=9, loc="left")
        ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper center")
        fig.tight_layout()
        fig.savefig(d / f"m3_{run}.png")
        plt.close(fig)
        res["M3"] = tab

        # ---- figure 3: per-layer AUROC by query group, for four scores
        pick = [s for s in ["firstorder", "snip", "actsize_name", "act_ratio_name"] if s in S]
        layers = [l for l in range(L) if np.isin(cls[l], trained).any() and (cls[l] == C.WEB).any()]
        fig, axes = plt.subplots(1, len(pick), figsize=(3.3 * len(pick), 3.6), sharey=True)
        per_layer = {}
        for ax, name in zip(np.atleast_1d(axes), pick):
            A = np.array([[auroc(S[name]["all"][q][l][np.isin(cls[l], trained)], S[name]["all"][q][l][cls[l] == C.WEB]) for q in range(6)] for l in layers])
            per_layer[name] = A.tolist()
            im = ax.imshow(A, vmin=0, vmax=1, cmap="RdBu_r", aspect="auto")
            for i in range(A.shape[0]):
                for j in range(A.shape[1]):
                    ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
            ax.set_xticks(range(6), [f"g{q}" + ("" if q in trained else "*") for q in range(6)])
            ax.set_yticks(range(len(layers)), [f"L{l} (g{int(np.unique(cls[l][np.isin(cls[l], trained)])[0])})" for l in layers] if run != "run6" else [f"L{l}" for l in layers])
            ax.set_title(name, fontsize=9)
            ax.set_xlabel("whose questions (* untrained)")
        np.atleast_1d(axes)[0].set_ylabel("layer (group whose masked neurons it holds)")
        fig.suptitle(f"{C.NAMES[run]}: AUROC of masked against unmasked neurons, per layer and per group of questions", fontsize=9, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(d / f"m3_layers_{run}.png")
        plt.close(fig)
        res["M3_per_layer"] = dict(layers=layers, scores=per_layer)

    # ---- figure 2: where the top 1% lies
    names = [s for s in ["firstorder", "snip", "fisher", "gradnorm", "act_ratio_name", "act_ratio_last", "act_ratio_answer", "actchange_name", "dwnorm"] if s in M]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, name in enumerate(names + ["chance"]):
        b = 0
        for k in ("own", "other", "web", "rest"):
            v = np.mean([r["M1"][k]["chance" if name == "chance" else "1%"] for r in M[names[0] if name == "chance" else name].values()])
            ax.bar(i, v, 0.7, bottom=b, color=COL[k], label={"own": "the group's mask", "other": "other groups' masks", "web": "unmasked neurons of masked layers", "rest": "other layers"}[k] if i == 0 else None)
            if v > 0.06:
                ax.text(i, b + v / 2, f"{v:.2f}", ha="center", va="center", fontsize=7)
            b += v
    ax.set_xticks(range(len(names) + 1), names + ["share of all\nneurons"], rotation=35, ha="right")
    ax.set_ylabel("share of the 1,310 top neurons")
    ax.set_title(f"{C.NAMES[run]}: where each score's top 1% of neurons lies (mean over trained groups)", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.0, 1.0), loc="upper left")
    fig.tight_layout()
    fig.savefig(d / f"m1_{run}.png")
    plt.close(fig)

    # ---- M2 for the added activation-size scores, and first-order totals by class
    res["M2"] = {n: [m2(S[n]["all"][g], g) for g in trained] for n in S if "all" in S[n] and not n.endswith("@base")}
    if "firstorder" in S:
        fo = S["firstorder"]["all"]
        tot = {}
        for q in range(6):
            row = {}
            for g in trained:
                row[f"mask_g{g}"] = float(fo[q][cls == g].sum())
                lay = (cls == g).any(1)
                row[f"web_in_g{g}_layers"] = float(fo[q][(cls == C.WEB) & lay[:, None]].sum())
            row["all_web"] = float(fo[q][cls == C.WEB].sum())
            row["rest"] = float(fo[q][cls == C.NONE].sum())
            row["total"] = float(fo[q].sum())
            tot[f"q{q}"] = row
        res["firstorder_sum_by_class"] = tot
        res["loss"] = np.load(o / "grad.npz")["loss"].tolist()
    json.dump(res, open(o / "analysis.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k in ("M3", "firstorder_sum_by_class", "loss")}, indent=None)[:6000])


def circuits(run):
    d = C.RES / "05_circuit_name"
    o = d / "out" / run
    D = json.load(open(o / "pairs.json"))
    E = D["edits"]
    cols = list(dict.fromkeys(e.split("_")[0] if e.startswith("rand") else e for e in E))
    idx = {c: [i for i, e in enumerate(E) if e == c or (c.startswith("rand") and e.startswith(c + "_"))] for c in cols}
    rng = np.random.default_rng(0)

    def table(ps, where):
        """per person A: mean over their pairs of share, dA, dB; returns arrays [people, cols]."""
        gap = np.array([p["ld_a"] - p["ld_b"] for p in ps])[:, None]
        sh = (np.array([p[where]["ld"] for p in ps]) - np.array([p["ld_b"] for p in ps])[:, None]) / gap
        dA = np.array([p[where]["lpA"] for p in ps]) - np.array([p["lpA_b"] for p in ps])[:, None]
        dB = np.array([p[where]["lpB"] for p in ps]) - np.array([p["lpB_b"] for p in ps])[:, None]
        f = lambda x: np.stack([x[:, idx[c]].mean(1) for c in cols], 1)
        ppl, inv = np.unique([p["a"] for p in ps], return_inverse=True)
        per = lambda x: np.stack([f(x)[inv == i].mean(0) for i in range(len(ppl))])
        return per(sh), per(dA), per(dB)

    def ci(x):
        b = x[rng.integers(0, len(x), (4000, len(x)))].mean(1)
        return np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0)

    good = [p for p in D["pairs"] if p["ld_a"] - p["ld_b"] > 2]
    types = [t for t in ["matched_cross", "matched_same", "cross", "same", "first", "untrained"] if any(p["type"] == t for p in good)]
    res = dict(n={t: len([p for p in good if p["type"] == t]) for t in types}, dropped_small_gap=len(D["pairs"]) - len(good), tables={}, by_field={}, tests={})
    T = {}
    for where in ("name", "last"):
        for t in types:
            T[(where, t)] = table([p for p in good if p["type"] == t], where)

    # ---- figure 1: both answers per edit, matched pairs (or cross/same if no matched)
    main = [t for t in types if t.startswith("matched")] or types[:2]
    fig, axes = plt.subplots(2, len(main), figsize=(7.2 * len(main), 6.6), sharey=True, squeeze=False)
    for r, where in enumerate(("name", "last")):
        for c, t in enumerate(main):
            sh, dA, dB = T[(where, t)]
            ax = axes[r, c]
            x = np.arange(len(cols))
            for off, v, col, lab in ((-0.2, dA, "#27ae60", "A's answer (the person copied in)"), (0.2, dB, "#8e44ad", "B's answer (the person asked about)")):
                lo, hi = ci(v)
                ax.bar(x + off, v.mean(0), 0.38, color=col, label=lab if (r, c) == (0, 0) else None)
                ax.errorbar(x + off, v.mean(0), yerr=[v.mean(0) - lo, hi - v.mean(0)], fmt="none", ecolor="k", lw=0.6)
            for i in range(len(cols)):
                ax.text(i, ax.get_ylim()[1] if False else 0.3, f"{sh[:, i].mean():.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90, color="k")
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(x, cols, rotation=60, ha="right", fontsize=7)
            ax.set_title(f"copied at the {'name tokens' if where == 'name' else 'last prompt token'}; pairs: {t} ({res['n'][t]} pairs, {len(sh)} people A)", fontsize=8.5, loc="left")
            if c == 0:
                ax.set_ylabel("change in log-probability\nof the first answer token (nats)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(f"{C.NAMES[run]}: A's activations copied into B's question. Bars: mean over people A, 95% bootstrap over people. "
                 "Numbers on the axis: share of the gap closed.", fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(d / f"edits_{run}.png")
    plt.close(fig)

    # ---- figure 2: unit classes, same group against different groups, all pair types
    cl = [c for c in ["mlp_all", "mlp_0-13", "mlp_14-15", "cls_A", "cls_B", "cls_othermask", "cls_web", "cls_none", "top100", "rand100"] if c in cols]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    tc = dict(matched_cross="#c0392b", matched_same="#2980b9", cross="#e6b0aa", same="#aed6f1", first="#7f8c8d", untrained="#f39c12")
    for ax, where in zip(axes, ("name", "last")):
        for j, t in enumerate(types):
            sh = T[(where, t)][0][:, [cols.index(c) for c in cl]]
            lo, hi = ci(sh)
            xx = np.arange(len(cl)) + (j - (len(types) - 1) / 2) * 0.13
            ax.bar(xx, sh.mean(0), 0.12, color=tc[t], label=t if where == "name" else None)
            ax.errorbar(xx, sh.mean(0), yerr=[sh.mean(0) - lo, hi - sh.mean(0)], fmt="none", ecolor="k", lw=0.5)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(cl)), cl, rotation=35, ha="right")
        ax.set_title(f"copied at the {'name tokens' if where == 'name' else 'last prompt token'}", fontsize=9, loc="left")
    axes[0].set_ylabel("share of the gap closed")
    axes[0].legend(frameon=False, fontsize=7.5, ncol=3)
    fig.suptitle(f"{C.NAMES[run]}: MLP hidden activations by unit class, by type of pair (95% over people A)", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(d / f"classes_{run}.png")
    plt.close(fig)

    for (where, t), (sh, dA, dB) in T.items():
        lo, hi = ci(sh)
        res["tables"][f"{where}/{t}"] = {c: dict(share=float(sh[:, i].mean()), lo=float(lo[i]), hi=float(hi[i]), dA=float(dA[:, i].mean()), dB=float(dB[:, i].mean())) for i, c in enumerate(cols)}
    # same against different groups, person means, Mann-Whitney, Holm over the rows tested
    pairs_t = [("matched_same", "matched_cross"), ("same", "cross")]
    tests = []
    for a, b in pairs_t:
        if a not in types or b not in types:
            continue
        for where in ("name", "last"):
            for c in [c for c in ["mlp_all", "cls_A", "cls_none", "top100"] if c in cols]:
                for mname, k in (("share", 0), ("dA", 1)):
                    x, y = T[(where, a)][k][:, cols.index(c)], T[(where, b)][k][:, cols.index(c)]
                    tests.append(dict(where=where, edit=c, measure=mname, a=a, b=b, mean_a=float(x.mean()), mean_b=float(y.mean()), p=float(mannwhitneyu(x, y).pvalue)))
    order = np.argsort([t["p"] for t in tests])
    run_max = 0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, tests[i]["p"] * (len(tests) - rank)))
        tests[i]["p_holm"] = run_max
    res["tests"] = tests
    # by field
    for t in main:
        for fld in C.FIELDS:
            ps = [p for p in good if p["type"] == t and p["field"] == fld]
            if len(ps) < 20:
                res["by_field"][f"{t}/{fld}"] = dict(pairs=len(ps))
                continue
            out = dict(pairs=len(ps), people=len({p["a"] for p in ps}), gap=float(np.mean([p["ld_a"] - p["ld_b"] for p in ps])))
            for where in ("name", "last"):
                sh, dA, dB = table(ps, where)
                out[where] = {c: dict(share=float(sh[:, cols.index(c)].mean()), dA=float(dA[:, cols.index(c)].mean()), dB=float(dB[:, cols.index(c)].mean()))
                              for c in ["res_L8", "res_L13", "mlp_all", "cls_A", "cls_B", "cls_othermask", "cls_web", "cls_none", "top100", "rand100"] if c in cols}
            res["by_field"][f"{t}/{fld}"] = out
    res["gate_pass"], res["pairs_available"], res["checks"] = D["gate_pass"], D["pairs_per_type"], D["checks"]
    json.dump(res, open(o / "analysis.json", "w"), indent=1)
    print("n", res["n"], "dropped", res["dropped_small_gap"], "available", res["pairs_available"], "gate", res["gate_pass"])
    for t in tests:
        print(f"  {t['where']:5s} {t['edit']:8s} {t['measure']:5s} {t['a']} {t['mean_a']:+.2f} vs {t['b']} {t['mean_b']:+.2f}  p_holm {t['p_holm']:.2g}")
    for k, v in res["by_field"].items():
        if "name" in v:
            print(f"  {k}: pairs {v['pairs']} gap {v['gap']:.1f} | name: " + ", ".join(f"{c} {x['share']:.2f} (A {x['dA']:+.1f}, B {x['dB']:+.1f})" for c, x in v["name"].items() if c in ("res_L13", "mlp_all", "cls_A", "cls_othermask", "cls_none", "top100"))
                  + " | last: " + ", ".join(f"{c} {x['share']:.2f}" for c, x in v["last"].items() if c in ("res_L8", "res_L13", "mlp_all", "cls_A", "cls_none")))
        else:
            print(f"  {k}: pairs {v['pairs']}")


def mattr(run):
    d = C.RES / "04_mattr"
    o = d / "out" / run
    cls = C.load_units(run)
    L, ff = cls.shape
    trained = C.TRAINED[run]
    res = {}
    rules = [r for r in ("loguniform", "uniform") if all((o / f"mattr_g{g}_{r}.json").exists() for g in trained)]
    fig, axes = plt.subplots(len(rules), len(trained), figsize=(3.4 * len(trained), 3.0 * len(rules)), squeeze=False, sharey=True)
    for ri, rule in enumerate(rules):
        tops = {}
        for gi, g in enumerate(trained):
            J = json.load(open(o / f"mattr_g{g}_{rule}.json"))
            z = np.load(o / f"mattr_g{g}_{rule}.npz")
            s = z["scores"]
            nn = int(z["n_neurons"])
            R = J["restore"]
            fr = [r["frac"] for r in R]
            base = R[0]
            own = [r[f"loss_g{g}"] - base[f"loss_g{g}"] for r in R]
            oth = [np.mean([r[f"loss_g{h}"] - base[f"loss_g{h}"] for h in trained if h != g]) for r in R]
            ax = axes[ri, gi]
            ax.plot(range(1, len(fr)), own[1:], "o-", color=COL["own"], label="the target group")
            ax.plot(range(1, len(fr)), oth[1:], "s-", color=COL["other"], label="other trained groups")
            ax.set_xticks(range(1, len(fr)), [f"{100 * f:g}%" for f in fr[1:]], rotation=45, fontsize=7)
            ax.set_title(f"{rule}, target group {g}", fontsize=8.5, loc="left")
            if gi == 0:
                ax.set_ylabel("rise in held-out answer loss (nats)")
            if ri == len(rules) - 1:
                ax.set_xlabel("share of units restored to the base model")
            k = int(0.01 * len(s))
            top = np.argsort(-s)[:k]
            tops[g] = set(top.tolist())
            c = cls.ravel()
            neu = top[top < nn]
            comp = dict(heads=float((top >= nn).mean()), own=float((c[neu] == g).sum() / k), other=float(np.isin(c[neu], [h for h in trained if h != g]).sum() / k),
                        web=float((c[neu] == C.WEB).sum() / k), rest=float((c[neu] == C.NONE).sum() / k))
            chance = dict(heads=(len(s) - nn) / len(s), own=float((c == g).sum() / len(s)), other=float(np.isin(c, [h for h in trained if h != g]).sum() / len(s)),
                          web=float((c == C.WEB).sum() / len(s)), rest=float((c == C.NONE).sum() / len(s)))
            lay = np.bincount(neu // ff, minlength=L).tolist()
            head_lay = np.bincount((top[top >= nn] - nn) // int(z["nh"]), minlength=L).tolist()
            sn = s[:nn].reshape(L, ff)
            res[f"{rule}/g{g}"] = dict(own_rise=own, other_rise=oth, frac=fr, base_loss={h: base[f"loss_g{h}"] for h in trained}, exact={h: [r.get(f"exact_g{h}") for r in R] for h in trained},
                                       top1pct=comp, chance=chance, top1pct_neurons_per_layer=lay, top1pct_heads_per_layer=head_lay,
                                       M2=auroc(sn[cls == g], sn[np.isin(cls, trained) & (cls != g)]),
                                       M3=float(np.mean([auroc(sn[l][cls[l] == g], sn[l][cls[l] == C.WEB]) for l in range(L) if (cls[l] == g).any() and (cls[l] == C.WEB).any()])) if (cls == C.WEB).any() else None,
                                       score_min=float(s.min()), score_max=float(s.max()), n_moved=int((np.abs(s) > 1e-6).sum()))
        gs = list(tops)
        res[f"{rule}/overlap_top1pct"] = {f"g{a}-g{b}": len(tops[a] & tops[b]) / len(tops[a]) for i, a in enumerate(gs) for b in gs[i + 1:]}
    axes[0, 0].legend(frameon=False, fontsize=7.5)
    fig.suptitle(f"{C.NAMES[run]}: units ranked by the learned score are put back to the base model; answer loss of people held out of the mask training", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(d / f"restore_{run}.png")
    plt.close(fig)
    json.dump(res, open(o / "analysis.json", "w"), indent=1)
    for k, v in res.items():
        if "top1pct" in v:
            print(k, "top1%:", {a: round(b, 3) for a, b in v["top1pct"].items()}, "chance:", {a: round(b, 3) for a, b in v["chance"].items()}, "M2", round(v["M2"], 2), "M3", v["M3"] and round(v["M3"], 2),
                  "moved", v["n_moved"], "neurons/layer", v["top1pct_neurons_per_layer"], "heads/layer", v["top1pct_heads_per_layer"])
            print("    own rise", np.round(v["own_rise"], 2).tolist(), "other", np.round(v["other_rise"], 2).tolist())
        else:
            print(k, v)


def fmt():
    d = C.RES / "06_prompt_format"
    res = {}
    rng = np.random.default_rng(0)
    runs = [r for r in ("run6", "hybrid", "runB", "runC") if all((d / f / "out" / r / "resets.npz").exists() for f in ("no_eot", "eot"))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ri, run in enumerate(runs):
        z = {f: np.load(d / f / "out" / run / "resets.npz") for f in ("no_eot", "eot")}
        assert (z["no_eot"]["row"] == z["eot"]["row"]).all()
        grp, fld, person = z["eot"]["group"], z["eot"]["field"], z["eot"]["person"]
        tr = np.isin(grp, C.TRAINED[run])
        r = {}
        for part, m in (("trained", tr), ("untrained", ~tr)):
            if not m.any():
                continue
            r[part] = {}
            for f in z:
                r[part][f] = dict(loss=float(z[f]["nll"][0][m].mean()), exact=float(z[f]["exact"][0][m].mean()),
                                  by_field={x: dict(loss=float(z[f]["nll"][0][m & (fld == x)].mean()), exact=float(z[f]["exact"][0][m & (fld == x)].mean())) for x in C.FIELDS})
            # people with a known field: at least 1 exact prompt in 5 of the person's prompts for the field
            known = {}
            for f in z:
                key = np.char.add(np.char.add(person[m], "|"), fld[m])
                u, inv = np.unique(key, return_inverse=True)
                known[f] = (np.bincount(inv, z[f]["exact"][0][m]) / np.bincount(inv)) >= 0.2
            r[part]["person_fields_known"] = {f: float(known[f].mean()) for f in z}
            ppl, inv = np.unique(person[m], return_inverse=True)
            dper = np.bincount(inv, z["eot"]["exact"][0][m].astype(float) - z["no_eot"]["exact"][0][m]) / np.bincount(inv)
            b = dper[rng.integers(0, len(dper), (10000, len(dper)))].mean(1)
            r[part]["exact_gain"] = dict(mean=float(dper.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), people=len(ppl))
        res[run] = r
        for ax, key in zip(axes, ("exact", "loss")):
            for j, (f, col) in enumerate((("no_eot", "#bdc3c7"), ("eot", "#2c3e50"))):
                ax.bar(ri + (j - 0.5) * 0.36, r["trained"][f][key], 0.34, color=col, label={"no_eot": "Q: … A:  (as the extraction)", "eot": "<eot>Q: … A:  (as a training row starts)"}[f] if ri == 0 else None)
                ax.text(ri + (j - 0.5) * 0.36, r["trained"][f][key], f"{r['trained'][f][key]:.2f}", ha="center", va="bottom", fontsize=7.5)
    for ax, key in zip(axes, ("exact", "loss")):
        ax.set_xticks(range(len(runs)), [C.NAMES[r] for r in runs])
        ax.set_ylabel({"exact": "share of prompts with every answer token on top\n(teacher-forced)", "loss": "answer loss (nats per token)"}[key])
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Trained groups, all of Q-all: the same questions with and without a leading <eot>", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(d / "format.png")
    plt.close(fig)
    (d / "out").mkdir(exist_ok=True)
    json.dump(res, open(d / "out" / "analysis.json", "w"), indent=1)
    print(json.dumps(res)[:5000])


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "format":
        fmt()
    else:
        dict(scores=scores, circuits=circuits, mattr=mattr)[part](sys.argv[2])
