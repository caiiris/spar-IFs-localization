"""Numbers for questions 1-6 and 9 (RESULTS.md, The planned questions) from the E1 files, and run 6 over
training checkpoints. Also writes figs/e1_run6_checkpoints.png.

Per trained group g and cell (run 6: all of g's neurons; B/C: one owned layer),
log2 of the owner's value over the other trained groups' mean, for activation,
M, U, S and rho2 (pooled over the cell, sum U / sum M), per matrix; and the
cosine between the group's summed gradient and web text's over the cell.

    python e1_questions.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FACT = ["act", "M", "U", "S", "rho2"]


def cells(z):
    own = z["owner"]
    trained = [g for g in range(6) if (own == g).any()]
    layered = all(((own[L] == g).all() or not (own[L] == g).any()) for g in trained for L in range(own.shape[0]))
    out = []
    for g in trained:
        Ls = [L for L in range(own.shape[0]) if (own[L] == g).any()]
        for grp in ([[L] for L in Ls] if layered else [Ls]):
            sel = np.zeros_like(own, dtype=bool)
            for L in grp:
                sel[L] = own[L] == g
            out.append((g, grp, sel))
    return trained, out


def factors(z, comp, s, sel):
    N = z["nrows"][s]
    rs, ss = z[f"rowsq_{comp}"][s][sel], z[f"sumsq_{comp}"][s][sel]
    act = (z["act_sq"][s] / z["ntok"][s])[sel]
    U = (ss - rs) / (N * (N - 1))
    return dict(act=act.mean(), M=(rs / N).mean(), U=U.mean(), S=(ss / N ** 2).mean(), rho2=U.sum() / (rs / N).sum())


def contrast(z, comp="down"):
    col = {str(s): i for i, s in enumerate(z["sources"])}
    trained, cs = cells(z)
    res = {k: [] for k in FACT}
    cos = []
    for g, Ls, sel in cs:
        v = {h: factors(z, comp, col[str(h)], sel) for h in trained}
        for k in FACT:
            res[k].append(np.log2(v[g][k] / np.mean([v[h][k] for h in trained if h != g])))
        dw, ss, sw = (z[f"dotweb_{comp}"][col[str(g)]][sel].sum(), z[f"sumsq_{comp}"][col[str(g)]][sel].sum(),
                      z[f"sumsq_{comp}"][col["-1"]][sel].sum())
        oth = [z[f"dotweb_{comp}"][col[str(h)]][sel].sum() / np.sqrt(z[f"sumsq_{comp}"][col[str(h)]][sel].sum() * sw)
               for h in trained if h != g]
        cos.append((dw / np.sqrt(ss * sw), np.mean(oth)))
    return {k: np.array(v) for k, v in res.items()}, np.array(cos)


def fmt(a):
    return f"{a.min():+.2f}..{a.max():+.2f} (mean {a.mean():+.2f}, {np.sum(a < 0)}/{len(a)} below)"


def main():
    for name in ["run6", "runB", "runC"]:
        z = np.load(f"e1_{name}.npz")
        print(f"\n== {name}")
        for comp in ["gate", "up", "down"]:
            r, cos = contrast(z, comp)
            print(f"  {comp:4s} " + " | ".join(f"{k} {fmt(r[k])}" for k in FACT))
        r, cos = contrast(z, "down")
        print(f"  cosine(group's summed gradient, web text's), owner at own cells: {np.round(cos[:, 0], 3)}")
        print(f"                                  other trained groups at the same cells: {np.round(cos[:, 1], 3)}")
        zb = np.load("e1_base.npz")
        zb = dict(zb)
        zb["owner"] = z["owner"]
        rb, cosb = contrast(zb, "down")
        print("  base model, same cells: " + " | ".join(f"{k} {fmt(rb[k])}" for k in FACT))

    steps = [500, 1000, 2000, 4000, 8000, 12000, 14000]
    paths = [f"e1_run6_step{s:05d}.npz" for s in steps] + ["e1_run6.npz"]
    xs = steps + [14432]
    print("\n== run 6 over training (down_proj; per group log2 owner / mean of the other five at the owner's neurons)")
    curves = {k: [] for k in FACT}
    loss = []
    for s, p in zip(xs, paths):
        if not os.path.exists(p):
            print("missing", p)
            continue
        z = dict(np.load(p))
        if "owner" not in z:
            z["owner"] = np.load("e1_run6.npz")["owner"]
        r, cos = contrast(z)
        for k in FACT:
            curves[k].append(r[k])
        col = {str(q): i for i, q in enumerate(z["sources"])}
        loss.append(np.mean([z["loss"][col[str(g)]] / z["nrows"][col[str(g)]] for g in range(6)]))
        print(f"  step {s:5d} group loss {loss[-1]:.3f} | " + " | ".join(f"{k} {r[k].mean():+.2f} [{r[k].min():+.2f},{r[k].max():+.2f}]" for k in FACT)
              + f" | cos web {cos[:, 0].mean():+.3f} vs others {cos[:, 1].mean():+.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for k, c in zip(FACT, ["#7d3c98", "#c0392b", "#2471a3", "#117a65", "#e67e22"]):
        a = np.array(curves[k])
        ax[0].plot(xs[: len(a)], a.mean(1), "-o", color=c, label=k)
        ax[0].fill_between(xs[: len(a)], a.min(1), a.max(1), color=c, alpha=0.12)
    ax[0].axhline(0, color="k", lw=0.7)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("training step")
    ax[0].set_ylabel("log2(owner / other groups) at owner's neurons")
    ax[0].set_title("Run 6 over training: mean over 6 groups (band: range)")
    ax[0].legend(fontsize=8)
    ax[1].plot(xs[: len(loss)], loss, "-o", color="k")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("training step")
    ax[1].set_ylabel("mean training-row loss, groups")
    ax[1].set_title("Run 6 group loss on the E1 rows")
    fig.tight_layout()
    fig.savefig("figs/e1_run6_checkpoints.png", dpi=140)


if __name__ == "__main__":
    main()
