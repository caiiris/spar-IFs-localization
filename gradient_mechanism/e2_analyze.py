"""E2 readout: group 0 against the other measured groups at the routed
location (layer 4) and at layers 3 and 5, per measurement step.
Writes figs/e2_reroute.png.

    python e2_analyze.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STEPS = [0, 5, 20, 50, 100, 200]
RUNS = [("e2a", ["3", "5"], "E2a: run C, group 0 into all of layer 4"),
        ("e2b", ["1", "2", "3", "4", "5"], "E2b: run 6, group 0 into 600 unowned neurons of layer 4")]


def fac(z, s, L, sel, comp):
    N = z["nrows"][s]
    rs, ss = z[f"rowsq_{comp}"][s, L][sel], z[f"sumsq_{comp}"][s, L][sel]
    U = (ss - rs) / (N * (N - 1))
    return dict(act=(z["act_sq"][s, L] / z["ntok"][s])[sel].mean(), M=(rs / N).mean(), U=U.mean(),
                rho2=U.sum() / (rs / N).sum(), loss=z["loss"][s] / N)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, (run, others, title) in zip(axes, RUNS):
        print(f"== {title}; log2 group 0 / mean of {others}")
        series = {}
        for st in STEPS:
            p = f"{run}_step{st}.npz"
            if not os.path.exists(p):
                continue
            z = np.load(p)
            col = {str(s): i for i, s in enumerate(z["sources"])}
            own = z["owner"]
            line = []
            for L, comp in [(4, "down"), (4, "gate"), (3, "down"), (5, "down")]:
                sel = own[4] == 0 if L == 4 else np.ones(own.shape[1], bool)
                o = fac(z, col["0"], L, sel, comp)
                oth = {k: np.mean([fac(z, col[h], L, sel, comp)[k] for h in others]) for k in o}
                d = {k: np.log2(max(o[k], 1e-30) / oth[k]) for k in ["act", "M", "U", "rho2"]}
                for k, v in d.items():
                    series.setdefault((L, comp, k), []).append((st, v))
                line.append(f"L{L} {comp}: act {d['act']:+.2f} M {d['M']:+.2f} U {d['U']:+.2f} rho2 {d['rho2']:+.2f}")
            print(f" step {st:3d} loss g0 {o['loss']:.3f} others {oth['loss']:.3f} | " + " | ".join(line))
        for (L, comp, k), c in [((4, "down", "rho2"), "#e67e22"), ((4, "down", "act"), "#7d3c98"),
                                ((4, "down", "M"), "#c0392b"), ((4, "gate", "rho2"), "#d4ac0d"),
                                ((3, "down", "rho2"), "#85929e"), ((5, "down", "rho2"), "#2e4053")]:
            pts = np.array(series.get((L, comp, k), []))
            if len(pts):
                ax.plot(pts[:, 0] + 1, pts[:, 1], "-o", ms=3, color=c, label=f"layer {L} {comp}: {k}")
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("re-routing step + 1")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("log2(group 0 / other groups)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figs/e2_reroute.png", dpi=140)


if __name__ == "__main__":
    main()
