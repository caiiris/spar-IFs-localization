"""Do scores and patching pick the same neurons for a person? CPU, saved files only (28_person_scores, 21_fact_token/people720).

Lists per person: the top 100 neurons of each score of `tops.npz` (raw, and divided by the median over people), and the person's
top neurons by swap attribution at the name and at the read position (all pairs, and two halves of the pairs).
Writes overlap.md / overlap.json / overlap.png into 28_person_scores.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C

RUNS = ["run6", "runC", "hybrid"]
K = 100
MAIN = ["gradnorm_ce", "snip_ce", "fisher_ce", "firstorder_ce", "act_name", "act_last", "actdiff_name", "actdiff_last"]
LAB = dict(gradnorm_ce="grad norm", snip_ce="SNIP", fisher_ce="Fisher", firstorder_ce="first order", act_name="act, name", act_last="act, last",
           actdiff_name="act - base, name", actdiff_last="act - base, last", swap_name="swap, name", swap_last="swap, read pos.")
BANDS = [(0, 4), (5, 8), (9, 11), (12, 13), (14, 15)]
rng = np.random.default_rng(0)


def boot(x, n=2000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return [float("nan")] * 3
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def f(t, ci=True):
    return "" if t is None else (f"{t[0]:.2f} ({t[1]:.2f}-{t[2]:.2f})" if ci else f"{t[0]:.2f}")


def member(idx, n):
    """idx [people, k] -> bool [people, n]"""
    M = np.zeros((len(idx), n), bool)
    r = np.repeat(np.arange(len(idx)), idx.shape[1])
    v = idx.reshape(-1)
    ok = v >= 0
    M[r[ok], v[ok]] = True
    return M


def one(run):
    U = C.load_units(run).astype(int)
    nl, ff = U.shape
    cls = U.reshape(-1)
    lay = np.arange(nl * ff) // ff
    t = np.load(C.RES / "28_person_scores" / "out" / run / "tops.npz")
    pm = np.load(C.RES / "28_person_scores" / "out" / run / "person_metrics.npz")
    assert (t["person"] == pm["person"]).all()
    z = np.load(C.RES / "21_fact_token" / "people720" / "out" / run / "top_neurons.npz")
    pk, pt = z["person_key"], z["person_top"]
    sw = {w: {p: pt[i] for i, p in enumerate(pk[:, 0]) if pk[i, 1] == w} for w in ("name", "last")}
    keep = np.array([p in sw["name"] and p in sw["last"] for p in t["person"]])
    people, grp = t["person"][keep], pm["group"][keep].astype(int)
    n = len(people)
    # a group-mate for every person (a shift inside the group), and a person of another group
    mate, other = np.full(n, -1), np.full(n, -1)
    for g in set(grp.tolist()):
        i = np.flatnonzero(grp == g)
        mate[i] = np.roll(i, 1)
        o = np.flatnonzero(grp != g)
        other[i] = rng.choice(o, len(i))
    L = {}                                                               # name -> idx [people, K]
    for s in MAIN:
        for v in ("raw", "med"):
            L[f"{s}|{v}"] = t[f"{s}|{v}"][keep][:, :K]
    S1000, half = {}, {}
    for w in ("name", "last"):
        T = np.stack([sw[w][p] for p in people])                         # [people, 3, 1000]
        L[f"swap_{w}"] = T[:, 0, :K]
        S1000[w] = member(T[:, 0], nl * ff)
        half[w] = T[:, 1:]
    names = list(L)
    M = {k: member(v, nl * ff) for k, v in L.items()}
    H = {k: np.stack([(M[k] & (lay == l)).sum(1) for l in range(nl)], 1) for k in names}       # [people, layers]
    res = dict(run=run, people=int(n), lists={}, pairs={})
    own = cls[None, :] == grp[:, None]
    trained = np.isin(cls, C.TRAINED[run])
    for k in names:
        m = M[k]
        r = dict(own_mask=boot((m & own).sum(1) / K), other_masks=boot((m & trained[None] & ~own).sum(1) / K),
                 no_mask=boot((m & ~trained[None]).sum(1) / K),
                 mate=boot((m & m[mate]).sum(1) / K), other_group=boot((m & m[other]).sum(1) / K),
                 bands={f"{a}-{b}": float(H[k][:, a:b + 1].sum(1).mean() / K) for a, b in BANDS})
        for w in ("name", "last"):
            r[f"in_swap1000_{w}"] = boot((m & S1000[w]).sum(1) / K)
            r[f"in_mate_swap1000_{w}"] = boot((m & S1000[w][mate]).sum(1) / K)
        res["lists"][k] = r
    for w in ("name", "last"):                                           # how well the swap list repeats: half 0 against half 1
        ok = (half[w][:, 0, 0] >= 0) & (half[w][:, 1, 0] >= 0)
        a, b = member(half[w][ok, 0, :K], nl * ff), half[w][ok, 1]
        res["lists"][f"swap_{w}"]["split_half_top100"] = boot((a & member(b[:, :K], nl * ff)).sum(1) / K)
        res["lists"][f"swap_{w}"]["split_half_in1000"] = boot((a & member(b, nl * ff)).sum(1) / K)
        res["lists"][f"swap_{w}"]["split_half_people"] = int(ok.sum())
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ha, hb = H[a].astype(float), H[b].astype(float)
            res["pairs"][f"{a}~{b}"] = dict(overlap=boot((M[a] & M[b]).sum(1) / K),
                                            chance_layer=float(((ha * hb).sum(1) / ff).mean() / K),
                                            max_layer=float(np.minimum(ha, hb).sum(1).mean() / K))
    return res


def table(res, names, key, ci):
    lab = lambda k: LAB[k.split("|")[0]]
    out = ["| | " + " | ".join(lab(b) for b in names[1:]) + " |", "|---|" + "---|" * (len(names) - 1)]
    for i, a in enumerate(names[:-1]):
        row = []
        for j, b in enumerate(names[1:], 1):
            if j <= i:
                row.append("")
                continue
            p = res["pairs"].get(f"{a}~{b}") or res["pairs"][f"{b}~{a}"]
            row.append(f(p["overlap"], ci) if key == "overlap" else f"{p[key]:.2f}")
        out.append(f"| {lab(a)} | " + " | ".join(row) + " |")
    return out


def main():
    out = C.RES / "28_person_scores"
    R = {run: one(run) for run in RUNS}
    json.dump(R, open(out / "overlap.json", "w"), indent=1)
    sw = ["swap_name", "swap_last"]
    Lm = ["# 28_person_scores: do scores and the swap pick the same neurons for a person? (written by `lab1b/overlap.py`, CPU, saved files)", "",
          f"Per person, top {K} MLP neurons of all 16 layers. Scores: `tops.npz` (all prompts of the person); `raw`, and `contrasted` = divided by the median over people.",
          "Swap: the person's mean first-order attribution over pairs in `21_fact_token/people720`, at the name and at the read position (fact token).",
          "Means over people, 95% bootstrap over people. Chance for two random lists of 100 is 0.0008.", ""]
    for run in RUNS:
        r = R[run]
        Lm += [f"## {C.NAMES[run]} ({r['people']} people)", ""]
        for v, vl in (("med", "contrasted"), ("raw", "raw")):
            names = [f"{s}|{v}" for s in MAIN] + sw
            Lm += [f"### Overlap of top {K}, {vl} scores", ""] + table(r, names, "overlap", True) + [""]
            Lm += [f"Chance given depth (neurons drawn at random inside each layer, same layer profile), {vl}:", ""] + table(r, names, "chance_layer", False) + [""]
            Lm += [f"Largest overlap the two layer profiles allow, {vl}:", ""] + table(r, names, "max_layer", False) + [""]
        Lm += ["### Each list: masks, the swap, other people, layers", "",
               "`in swap` = share of the list's top 100 inside the same person's swap top 1,000; `mate's swap` = inside a group-mate's swap top 1,000.",
               "`a mate` / `other group` = overlap of the list's top 100 with the same list of a group-mate / of a person of another group.", "",
               "| list | group's mask | other masks | no mask | in swap, name | mate's swap, name | in swap, read | mate's swap, read | a mate | other group | " + " | ".join(f"L{a}-{b}" for a, b in BANDS) + " |",
               "|---|" + "---|" * (9 + len(BANDS))]
        for k in [f"{s}|med" for s in MAIN] + [f"{s}|raw" for s in MAIN] + sw:
            x = r["lists"][k]
            nm = LAB[k.split("|")[0]] + ("" if "|" not in k else (", contrasted" if k.endswith("med") else ", raw"))
            Lm.append(f"| {nm} | {f(x['own_mask'])} | {f(x['other_masks'])} | {f(x['no_mask'])} | {f(x['in_swap1000_name'])} | {f(x['in_mate_swap1000_name'])} | "
                      f"{f(x['in_swap1000_last'])} | {f(x['in_mate_swap1000_last'])} | {f(x['mate'])} | {f(x['other_group'])} | " + " | ".join(f"{x['bands'][f'{a}-{b}']:.2f}" for a, b in BANDS) + " |")
        Lm += ["", "The swap list against itself, two halves of the person's pairs: " +
               "; ".join(f"{LAB[k]}: top 100 in top 100 {f(r['lists'][k]['split_half_top100'])}, top 100 in top 1,000 {f(r['lists'][k]['split_half_in1000'])} ({r['lists'][k]['split_half_people']} people)" for k in sw) + ".", ""]
    open(out / "overlap.md", "w").write("\n".join(Lm) + "\n")
    fig, ax = plt.subplots(1, 3, figsize=(19, 6), gridspec_kw=dict(wspace=.38))
    for a, run in zip(ax, RUNS):
        names = [f"{s}|med" for s in MAIN] + sw
        n = len(names)
        A = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(n):
                if i != j:
                    p = R[run]["pairs"].get(f"{names[i]}~{names[j]}") or R[run]["pairs"][f"{names[j]}~{names[i]}"]
                    A[i, j] = p["overlap"][0]
        for i, k in enumerate(names):
            if k in sw:
                A[i, i] = R[run]["lists"][k]["split_half_top100"][0]
        im = a.imshow(A, vmin=0, vmax=1, cmap="viridis")
        for i in range(n):
            for j in range(n):
                if not np.isnan(A[i, j]):
                    a.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w" if A[i, j] < .6 else "k")
        lab = [LAB[k.split("|")[0]] for k in names]
        a.set_xticks(range(n), lab, rotation=60, ha="right", fontsize=8)
        a.set_yticks(range(n), lab, fontsize=8)
        a.set_title(f"{C.NAMES[run]} ({R[run]['people']} people)", fontsize=10)
    fig.suptitle(f"Share of a person's top {K} neurons that two lists have in common (scores contrasted across people; swap diagonal = two halves of the pairs)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=.015)
    fig.savefig(out / "overlap.png", dpi=160, bbox_inches="tight")
    fig.savefig(out / "overlap.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
