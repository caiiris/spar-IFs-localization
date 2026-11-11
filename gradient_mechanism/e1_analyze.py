"""Read E1's factor files and check predictions P1-P5 (RESULTS.md, Pre-registered predictions).

For each source s (web text -1, groups 0-5), layer L and neuron n, with N rows:
  act  = mean over tokens of a_n^2 (the down_proj input)
  M    = mean over rows of |g_row|^2           (per-row gradient size)
  S    = |mean over rows of g_row|^2            (what attribution sees; biased)
  U    = unbiased |E g|^2 = (|sum g|^2 - sum |g|^2) / (N (N-1))
  rho2 = U / M                                  (coherence across rows)
Pooled over a cell's neurons as sum(U) / sum(M), never a mean of ratios.

Usage: python e1_analyze.py --design run6=e1_run6.npz runB=e1_runB.npz runC=e1_runC.npz --base e1_base.npz
"""
import argparse

import numpy as np

FACTORS = ["act", "M", "U", "S", "rho2", "cosweb"]


def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def per_source(z, comp):
    N = z["nrows"][:, None, None]
    rowsq, sumsq = z[f"rowsq_{comp}"], z[f"sumsq_{comp}"]
    return dict(
        act=z["act_sq"] / z["ntok"][:, None, None],
        M=rowsq / N,
        S=sumsq / N ** 2,
        U=(sumsq - rowsq) / (N * (N - 1)),
        sumsq=sumsq,
        dotweb=z[f"dotweb_{comp}"],
    )


def pooled(f, s, sel, web):
    """Each factor for source s pooled over neurons sel (a [layers, neurons] bool)."""
    out = {k: f[k][s][sel].mean() for k in ["act", "M", "U", "S"]}
    out["rho2"] = f["U"][s][sel].sum() / f["M"][s][sel].sum()
    out["cosweb"] = f["dotweb"][s][sel].sum() / np.sqrt(f["sumsq"][s][sel].sum() * f["sumsq"][web][sel].sum())
    return out


def auroc(score, pos):
    from scipy.stats import rankdata
    r = rankdata(score)
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def report(name, z, owner, comp="down"):
    srcs = [str(s) for s in z["sources"]]
    col = {s: i for i, s in enumerate(srcs)}
    web = col["-1"]
    f = per_source(z, comp)
    trained = [g for g in range(6) if (owner == g).any()]
    untrained = [g for g in range(6) if g not in trained]
    print(f"\n=== {name} ({comp}) trained {trained} untrained {untrained}")
    print("loss per row:", {s: round(z["loss"][i] / z["nrows"][i], 3) for s, i in col.items()})

    # Source contrast: fixed neurons (the owner's), owner's data vs other groups' data.
    # One cell per (group, owned layer); run 6 owns scattered neurons, so one cell per group.
    layered = all(((owner[L] == g).all() or not (owner[L] == g).any()) for g in trained for L in range(owner.shape[0]))
    cells = []
    for g in trained:
        Ls = [L for L in range(owner.shape[0]) if (owner[L] == g).any()]
        cells += [(g, [L]) for L in Ls] if layered else [(g, Ls)]
    print(f"{'cell':>12} " + " ".join(f"{k:>18}" for k in FACTORS)
          + "   (log2 owner / mean other trained; [untrained]; rank among trained, 1 = highest)")
    tally = {k: [] for k in FACTORS}
    for g, Ls in cells:
        sel = np.zeros_like(owner, dtype=bool)
        for L in Ls:
            sel[L] = owner[L] == g
        vals = {h: pooled(f, col[str(h)], sel, web) for h in range(6)}
        row = []
        for k in FACTORS:
            o = vals[g][k]
            oth = np.mean([vals[h][k] for h in trained if h != g])
            un = np.mean([vals[h][k] for h in untrained]) if untrained else np.nan
            rank = 1 + sum(vals[h][k] > o for h in trained if h != g)
            tally[k].append(rank)
            if k == "cosweb":
                row.append(f"{o:+.2f} vs {oth:+.2f} r{rank}")
            else:
                row.append(f"{np.log2(o / oth):+.2f} [{np.log2(o / un):+.2f}] r{rank}"
                           if untrained else f"{np.log2(o / oth):+.2f} r{rank}")
        print(f"g{g} L{','.join(map(str, Ls)) if len(Ls) < 4 else 'all':>8} " + " ".join(f"{c:>18}" for c in row))
    print("owner highest in cells:", {k: f"{sum(r == 1 for r in v)}/{len(v)}" for k, v in tally.items()},
          " lowest:", {k: f"{sum(r == len(trained) for r in v)}/{len(v)}" for k, v in tally.items()})

    # Per-neuron: in how many of the owner's neurons is the owner's value the highest of the trained groups?
    for k in ["act", "M", "U"]:
        fr = []
        for g in trained:
            sel = owner == g
            stack = np.stack([f[k][col[str(h)]][sel] for h in trained])
            fr.append((stack.argmax(0) == trained.index(g)).mean())
        print(f"  neurons where owner's {k} is highest (chance {1 / len(trained):.2f}):", np.round(fr, 2))

    # Location contrast, as in Abhinav's AUROC: own neurons vs all other neurons in layers 0-13.
    print("  location AUROC (own vs rest of layers 0-13), per trained group:")
    print("    (owner's own data | web text's data at the same neurons | owner's data, other groups' neurons as the negatives)")
    for k in ["act", "M", "U", "S"]:
        a = [auroc(f[k][col[str(g)]][:14].ravel(), (owner[:14] == g).ravel()) for g in trained]
        w = [auroc(f[k][web][:14].ravel(), (owner[:14] == g).ravel()) for g in trained]
        oth = []
        for g in trained:
            sel = (owner[:14] >= 0)
            oth.append(auroc(f[k][col[str(g)]][:14][sel], (owner[:14] == g)[sel]))
        print(f"    {k:>4}: {np.round(a, 3)} | {np.round(w, 3)} | {np.round(oth, 3)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--design", nargs="+", required=True, help="name=path with an owner array")
    p.add_argument("--base", default="")
    p.add_argument("--comp", default="down")
    args = p.parse_args()
    base = load(args.base) if args.base else None
    for item in args.design:
        name, path = item.split("=")
        z = load(path)
        report(name, z, z["owner"], args.comp)
        if base is not None:
            report(f"base model with {name}'s mask", base, z["owner"], args.comp)


if __name__ == "__main__":
    main()
