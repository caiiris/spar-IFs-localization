"""Does the per-weight score pick out the owning group at a fixed location in
runs B and C? The run 6 analogue of "minus the other groups' mean".

In B and C every weight of a mask layer's MLP belongs to one group, so the
location is a layer (or a layer's gate, up or down matrix). For each statistic
from per_weight_factors.py, X[g, L] is summed over the location and taken as a
share of group g's total (log for non-negative statistics). Over the trained
groups and mask layers, the share is double-centered: minus the group's mean
over mask layers (a group's overall level, e.g. one group lower everywhere) and
minus the layer's mean over trained groups. The statistic is the owner's mean
residual over the mask layers. Null: owners redrawn uniformly per mask layer
from the trained groups (20,000 draws); p_low and p_high are one-sided. Also the
number of mask layers whose owner is the lowest / highest trained group after
removing the group offset (chance 1/3 each).

"neuron" aggregates by the mean over a layer's neurons of the log per-neuron
share instead of the log of the summed share, so a few large neurons can't
dominate.

    python per_weight_layer_contrast.py   (reads results/per_weight/<run>/neuron_factors.npz)
"""

from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).parent / "results" / "per_weight"
MASKS = {"runB": {0: [8, 11], 3: [9, 12], 5: [10, 13]}, "runC": {0: [5, 8, 11], 3: [6, 9, 12], 5: [7, 10, 13]}}
STATS = ["abs_r", "signed_r", "d2", "u2", "q2", "dq"]
SIGNED = {"signed_r", "dq"}
KINDS = ["gate", "up", "down"]
N_NULL = 20_000


def level(X, signed):
    """X: groups x locations x ... (summed already). Share of each group's total, log if non-negative."""
    tot = np.abs(X).sum(axis=tuple(range(1, X.ndim)), keepdims=True)
    s = X / tot
    return s if signed else np.log(s)


def test(V, owner, rng):
    """V: trained groups x mask layers; owner: index into rows per column."""
    Rz = V - V.mean(1, keepdims=True)
    Rz = Rz - Rz.mean(0, keepdims=True)
    cols = np.arange(V.shape[1])
    obs = Rz[owner, cols].mean()
    null = Rz[rng.integers(0, V.shape[0], (N_NULL, V.shape[1])), cols].mean(1)
    low = int((Rz.argmin(0) == owner).sum())
    high = int((Rz.argmax(0) == owner).sum())
    sd = Rz.std() if Rz.std() > 0 else 1
    return dict(owner_resid=obs, owner_resid_sd_units=obs / sd, p_low=(1 + (null <= obs).sum()) / (1 + N_NULL),
                p_high=(1 + (null >= obs).sum()) / (1 + N_NULL), owner_lowest=low, owner_highest=high, n_layers=V.shape[1])


def main():
    rng = np.random.default_rng(0)
    rows = []
    for run, masks in MASKS.items():
        z = np.load(R / run / "neuron_factors.npz")
        groups = list(z["groups"])
        tr = [groups.index(g) for g in masks]
        mlayers = sorted(L for ls in masks.values() for L in ls)
        owner = np.array([next(i for i, g in enumerate(masks) if L in masks[g]) for L in mlayers])
        for st in STATS:
            X = z[st].astype(np.float64)  # groups x 16 x 3 x 8192
            sg = st in SIGNED
            grains = {"layer": level(X.sum((2, 3)), sg)}
            for j, k in enumerate(KINDS):
                grains[f"layer {k}"] = level(X[:, :, j].sum(2), sg)
            if not sg:
                Xn = X.sum(2)
                grains["neuron"] = np.log(Xn / Xn.sum((1, 2), keepdims=True)).mean(2)
            for gname, V in grains.items():
                rows.append(dict(run=run, stat=st, grain=gname, **test(V[tr][:, mlayers], owner, rng)))
    df = pd.DataFrame(rows)
    out = R / "layer_contrast.csv"
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 200):
        print(df.round(4).to_string(index=False))
    plot()


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(2, 2, figsize=(12, 5.5))
    for col, (run, masks) in enumerate(MASKS.items()):
        z = np.load(R / run / "neuron_factors.npz")
        mlayers = sorted(L for ls in masks.values() for L in ls)
        for row, (st, title) in enumerate([("d2", "document gradient, sum of squares"), ("abs_r", "per-weight score |r|")]):
            X = z[st].astype(np.float64).sum(2)
            V = np.log(X / X.sum((1, 2), keepdims=True)).mean(2)[list(masks)][:, mlayers]
            Rz = V - V.mean(1, keepdims=True)
            Rz = Rz - Rz.mean(0, keepdims=True)
            ax = axes[row, col]
            v = np.abs(Rz).max()
            im = ax.imshow(Rz, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
            for i, g in enumerate(masks):
                for L in masks[g]:
                    ax.add_patch(Rectangle((mlayers.index(L) - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=2))
                for j in range(len(mlayers)):
                    ax.text(j, i, f"{Rz[i, j]:+.3f}", ha="center", va="center", fontsize=7)
            ax.set_xticks(range(len(mlayers)), [f"L{L}" for L in mlayers], fontsize=8)
            ax.set_yticks(range(len(masks)), [f"g{g}" for g in masks], fontsize=8)
            ax.set_title(f"{run}: {title}", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.03)
    fig.suptitle("Log share at each mask layer, minus the group's mean over mask layers and the layer's mean over "
                 "trained groups (mean over neurons). Boxes: the layer's owner.", fontsize=9)
    fig.tight_layout()
    fig.savefig(R / "layer_contrast.png", dpi=140)


if __name__ == "__main__":
    main()
