"""Pooled swap neurons of two groups: what they share, what only one has, and where each part lies. CPU, saved files.

    python pairpool.py     ->  results_1b/35_score_circuit_align/out/pair_pool.{md,json,png,pdf}

U_g = neurons in the swap top 100 of at least one person of group g (21_fact_token/people720, all pairs of the person).
For every ordered pair of trained groups (g, h): all of U_g, shared (U_g & U_h), g only (U_g - U_h), h only (U_h - U_g),
each split into g's mask, h's mask, other trained groups' masks, unmasked neurons of masked layers, unmasked layers.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C

RUNS = ["run6", "runC", "hybrid"]
WHERE = [("name", "At the name"), ("last", "At the read position")]
CLASSES = ["g's mask", "h's mask", "Other groups' masks", "Unmasked, in masked layers", "Unmasked layers"]
COLORS = ["#4477AA", "#EE7733", "#CCBB44", "#66CCEE", "#AA3377"]
SETS = ["All of g's", "Shared by g and h", "g only (g's after removing h's)", "h only"]
OUT = C.RES / "35_score_circuit_align" / "out"
K = 100


def classes(cls, tr, g, h):
    """[5, N] bool: the five location classes for the pair (g, h)."""
    masked_layer = np.repeat(np.isin(cls.reshape(16, -1), tr + [C.WEB]).any(1), cls.size // 16)
    own, his = cls == g, cls == h
    other = np.isin(cls, tr) & ~own & ~his
    free = ~np.isin(cls, tr)
    return np.stack([own, his, other, free & masked_layer, free & ~masked_layer])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    lines = ["# Pooled swap neurons of two groups: shared, g only, h only, and where they lie", "",
             f"U_g = every MLP neuron in the swap top {K} of at least one person of group g (`21_fact_token/people720`). "
             "For every ordered pair of trained groups (g, h). Cells: mean over pairs; the share in g's mask also has its range over pairs. "
             "Descriptive, no tests. Lists are first-order attributions in a swap between two people, not ablations.", ""]
    for run in RUNS:
        cls = np.asarray(C.load_units(run)).reshape(-1)
        tr = list(C.TRAINED[run])
        z = np.load(C.RES / "21_fact_token" / "people720" / "out" / run / "top_neurons.npz")
        pk, pt = z["person_key"], z["person_top"]
        pairs = [(g, h) for g in tr for h in tr if g != h]
        res[run] = {}
        lines += [f"## {C.NAMES[run]} ({len(tr)} trained groups, {len(pairs)} ordered pairs)", ""]
        for w, wn in WHERE:
            m = pk[:, 1] == w
            grp, idx = pk[m, 2].astype(int), pt[m][:, 0, :K]
            U = {g: np.unique(idx[grp == g]) for g in tr}
            n_people = float(np.mean([(grp == g).sum() for g in tr]))
            cnt = np.zeros((len(pairs), len(SETS), len(CLASSES)))
            base = np.zeros((len(pairs), len(CLASSES)))
            for pi, (g, h) in enumerate(pairs):
                cl = classes(cls, tr, g, h)
                base[pi] = cl.mean(1)
                for si, s in enumerate((U[g], np.intersect1d(U[g], U[h]), np.setdiff1d(U[g], U[h]), np.setdiff1d(U[h], U[g]))):
                    cnt[pi, si] = cl[:, s].sum(1)
            tot = cnt.sum(2)                                              # [pairs, sets]
            share = cnt / tot[:, :, None]
            r = dict(people_per_group=n_people, count=cnt.mean(0).tolist(), total=tot.mean(0).tolist(), share=share.mean(0).tolist(),
                     share_min=share.min(0).tolist(), share_max=share.max(0).tolist(), base=base.mean(0).tolist())
            res[run][w] = r
            lines += [f"### {wn} (about {n_people:.0f} people per group)", "",
                      "| Set | Neurons | " + " | ".join(CLASSES) + " |", "|---|---|" + "---|" * len(CLASSES)]
            lines.append("| *all 131,072 MLP neurons* | | " + " | ".join(f"*{b:.2f}*" for b in r["base"]) + " |")
            for si, s in enumerate(SETS):
                cells = [f"{r['count'][si][ci]:,.0f} ({r['share'][si][ci]:.2f}" + (f"; {r['share_min'][si][ci]:.2f}-{r['share_max'][si][ci]:.2f})" if ci == 0 else ")")
                         for ci in range(len(CLASSES))]
                lines.append(f"| {s} | {r['total'][si]:,.0f} | " + " | ".join(cells) + " |")
            sh, go = r["total"][1], r["total"][2]
            lines += ["", f"Of g's {r['total'][0]:,.0f} neurons, {sh / r['total'][0]:.0%} are shared with h. "
                          f"Shared: {r['count'][1][0]:,.0f} inside g's mask, {sh - r['count'][1][0]:,.0f} outside. "
                          f"g only: {r['count'][2][0]:,.0f} inside g's mask, {go - r['count'][2][0]:,.0f} outside.", ""]
    json.dump(dict(k=K, classes=CLASSES, sets=SETS, runs=res), open(OUT / "pair_pool.json", "w"), indent=1)
    open(OUT / "pair_pool.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.4), sharex=True)
    rows = ["All MLP neurons"] + SETS
    ylab = ["All MLP neurons\n(reference)", "All of g's", "Shared by\ng and h", "g only\n(after removing h's)", "h only"]
    for ci_, run in enumerate(RUNS):
        for ri, (w, wn) in enumerate(WHERE):
            ax, r = axes[ri, ci_], res[run][w]
            data = [r["base"]] + r["share"]
            for yi, d in enumerate(data):
                left = 0.0
                for k_, v in enumerate(d):
                    ax.barh(yi, v, left=left, color=COLORS[k_], edgecolor="white", linewidth=0.6, height=0.72)
                    if v >= 0.085:
                        ax.text(left + v / 2, yi, f"{v:.2f}", ha="center", va="center", color="white" if k_ in (0, 4) else "black", fontsize=7)
                    left += v
                if yi > 0:
                    ax.text(1.015, yi, f"{r['total'][yi - 1]:,.0f}", ha="left", va="center", color="black", fontsize=7)
            ax.axhline(0.5, color="black", linewidth=0.6)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels(ylab if ci_ == 0 else [""] * len(rows))
            ax.tick_params(axis="y", length=0)
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
            ax.set_title(f"{C.NAMES[run]}: {wn.lower()}", fontsize=8.5, loc="left", color="black")
            if ri == 1:
                ax.set_xlabel("Share of the set's neurons")
            if ri == 0:
                ax.text(1.015, -0.75, "neurons", ha="left", va="center", fontsize=7, color="black")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS], CLASSES, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Where the pooled swap neurons of two groups lie (top {K} per person, mean over pairs of groups g, h)", fontsize=9.5, x=0.01, ha="left", color="black")
    fig.tight_layout(rect=(0, 0.06, 0.985, 0.95))
    fig.savefig(OUT / "pair_pool.png", dpi=200)
    fig.savefig(OUT / "pair_pool.pdf")


if __name__ == "__main__":
    main()
