"""Figures for RESULTS.md from E1 (e1_*.npz) and E4 (e4_*.csv). Writes figs/*.png.

    python plot_results.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from e1_neighbours import TRAINED, coherence

os.makedirs("figs", exist_ok=True)
GROUP_COLOURS = {0: "#e15759", 1: "tab:gray", 2: "tab:gray", 3: "#59a14f", 4: "tab:gray", 5: "#b07aa1"}  # docs/mask-diagrams


def load(p):
    return dict(np.load(p))


def factors(z, comp="down"):
    N = z["nrows"][:, None, None]
    rs, ss = z[f"rowsq_{comp}"], z[f"sumsq_{comp}"]
    return dict(act=z["act_sq"] / z["ntok"][:, None, None], M=rs / N, U=(ss - rs) / (N * (N - 1)), S=ss / N ** 2)


def cell_ratios(z, owner):
    """log2 owner / mean of the other trained groups, per (group, owned layer), for each factor, pooled over the layer."""
    col = {str(s): i for i, s in enumerate(z["sources"])}
    f = factors(z)
    out = []
    for g in TRAINED:
        for L in range(owner.shape[0]):
            if not (owner[L] == g).all():
                continue
            v = {}
            for h in TRAINED:
                i = col[str(h)]
                v[h] = dict(act=f["act"][i, L].mean(), M=f["M"][i, L].sum(), U=f["U"][i, L].sum(), S=f["S"][i, L].sum())
                v[h]["rho2"] = v[h]["U"] / v[h]["M"]
            r = {k: np.log2(v[g][k] / np.mean([v[h][k] for h in TRAINED if h != g])) for k in v[g]}
            out.append(dict(group=g, layer=L, **r))
    return pd.DataFrame(out)


def fig_factors():
    base = load("e1_base.npz")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    keys = ["act", "M", "U", "S", "rho2"]
    labels = ["activation", "per-row\ngradient size M", "mean gradient\nsize U (unbiased)", "mean gradient\nsize S (biased)", "coherence\nrho2 = U/M"]
    for ax, name in zip(axes, ["runB", "runC"]):
        z = load(f"e1_{name}.npz")
        full, b = cell_ratios(z, z["owner"]), cell_ratios(base, z["owner"])
        for j, k in enumerate(keys):
            for _, r in full.iterrows():
                ax.scatter(j + 0.12, r[k], color=GROUP_COLOURS[r.group], s=28, zorder=3)
            ax.scatter([j - 0.12] * len(b), b[k], color="k", marker="x", s=20, alpha=0.6, zorder=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(keys)), labels, fontsize=8)
        ax.set_title(f"{name[3:]}: owner vs other trained groups at the owner's layers")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("log2 (owner / mean of other trained groups)")
    for g in TRAINED:
        axes[1].scatter([], [], color=GROUP_COLOURS[g], label=f"group {g}, trained model")
    axes[1].scatter([], [], color="k", marker="x", label="base model, same layers")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig("figs/e1_factors_BC.png", dpi=150)


def fig_run6():
    z, base = load("e1_run6.npz"), load("e1_base.npz")
    owner = z["owner"]
    keys = ["act", "M", "U", "S", "rho2"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for which, zz, dx, mk in [("trained", z, 0.12, "o"), ("base", base, -0.12, "x")]:
        col = {str(s): i for i, s in enumerate(zz["sources"])}
        f = factors(zz)
        for g in range(6):
            sel = owner == g
            v = {}
            for h in range(6):
                i = col[str(h)]
                v[h] = dict(act=f["act"][i][sel].mean(), M=f["M"][i][sel].sum(), U=f["U"][i][sel].sum(), S=f["S"][i][sel].sum())
                v[h]["rho2"] = v[h]["U"] / v[h]["M"]
            for j, k in enumerate(keys):
                r = np.log2(v[g][k] / np.mean([v[h][k] for h in range(6) if h != g]))
                ax.scatter(j + dx, r, color="tab:purple" if which == "trained" else "k", marker=mk, s=24, alpha=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(keys)), ["activation", "M", "U (unbiased)", "S (biased)", "coherence"])
    ax.set_ylabel("log2 (owner / mean of other groups)\nat the owner's 9,064 neurons")
    ax.set_title("Run 6: each dot is one group (purple trained, x base)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("figs/e1_factors_run6.png", dpi=150)


def fig_neighbours():
    fig, axes = plt.subplots(2, 2, figsize=(13, 5.2))
    for c, name in enumerate(["runB", "runC"]):
        z = load(f"e1_{name}.npz")
        owner = z["owner"]
        col = {str(s): i for i, s in enumerate(z["sources"])}
        for r, (block, X) in enumerate(coherence(z).items()):
            T = np.log2(np.array([X[col[str(g)]] for g in TRAINED]))
            D = T - T.mean(1, keepdims=True)
            D = D - D.mean(0, keepdims=True)
            ax = axes[r, c]
            im = ax.imshow(D, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
            for i, g in enumerate(TRAINED):
                for L in range(16):
                    if (owner[L] == g).all():
                        ax.add_patch(plt.Rectangle((L - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=2))
            ax.set_yticks(range(3), [f"group {g}" for g in TRAINED])
            ax.set_xticks(range(16))
            ax.set_title(f"{name[3:]}, {block}", fontsize=10)
    fig.suptitle("log2 coherence per group and layer, each group's and each layer's level removed; boxes = the group's own layers", fontsize=10)
    axes[1, 0].set_xlabel("layer")
    axes[1, 1].set_xlabel("layer")
    fig.colorbar(im, ax=axes, shrink=0.8, label="log2 coherence residual")
    fig.savefig("figs/e1_neighbours_BC.png", dpi=150, bbox_inches="tight")


def e4_table(path):
    d = pd.read_csv(path)
    b = d[d.cond == "none"].set_index("eval_group")
    d = d[(d.cond != "none") & (d["mean"] == "pooled")].copy()
    d["dn"] = d.nll - d.eval_group.map(b.nll)
    has_web = "web_loss" in d
    rows = []
    for (c, k, L, sg), x in d.groupby(["cond", "k", "layer", "set_group"]):
        t = x.set_index("eval_group").dn
        rows.append(dict(cond=c, k=k, layer=L, owner=sg,
                         own=t[sg] if sg >= 0 else np.nan,
                         other=np.mean([t[g] for g in TRAINED if g != sg]),
                         trained=np.mean([t[g] for g in TRAINED]),
                         untrained=t[[1, 2, 4]].mean(),
                         web=(x.web_loss.iloc[0] - b.web_loss.iloc[0]) if has_web else np.nan))
    return pd.DataFrame(rows)


def e4_path(name):
    """C's first run (no web text control, two prompts per person and field) until its rerun is done."""
    for p in [f"e4_{name}.csv", f"e4_{name}_v1_nowebcontrol.csv"]:
        if os.path.exists(p) and len(pd.read_csv(p)) > 6:
            return p
    return None


def fig_ablation_layers():
    runs = [(n, e4_path(n)) for n in ["runB", "runC"] if e4_path(n)]
    fig, axes = plt.subplots(1, len(runs), figsize=(6.5 * len(runs), 4), squeeze=False)
    for ax, (name, path) in zip(axes[0], runs):
        t = e4_table(path)
        t = t[t.cond == "layer"].sort_values("layer")
        x = t.layer.values
        ax.plot(x, t.other, "o-", color="tab:gray", label="other trained groups")
        own = t.own.values
        ax.scatter(x[t.owner >= 0], own[t.owner >= 0], c=[GROUP_COLOURS[g] for g in t.owner[t.owner >= 0]], s=60, zorder=3, label="owner (colour = group)")
        ax.plot(x, t.untrained, "s--", color="tab:brown", alpha=0.7, label="untrained groups 1, 2, 4")
        if t.web.notna().any():
            ax.plot(x, t.web, "^:", color="k", label="web text loss")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("mean-ablated MLP layer (whole layer)")
        ax.set_ylabel("change in answer loss (nats per token)")
        ax.set_title(f"{name[3:]}: whole-layer mean ablation")
        ax.set_xticks(range(16))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figs/e4_layers.png", dpi=150)


def fig_ablation_within():
    runs = [n for n in ["runB", "runC"] if e4_path(n)]
    fig, axes = plt.subplots(1, len(runs), figsize=(6.5 * len(runs), 4), squeeze=False)
    for ax, name in zip(axes[0], runs):
        t = e4_table(e4_path(name))
        owned = sorted(t[(t.cond == "layer") & (t.owner >= 0)].layer)
        deepest = {g: max(L for L in owned if t[(t.cond == "layer") & (t.layer == L)].owner.iloc[0] == g) for g in TRAINED}
        for kind, ls in [("layer_top_moved", "-"), ("layer_random", "--")]:
            for which, sel in [("deepest own layer", lambda r: r.layer == deepest.get(r.owner, -9)),
                               ("other own layers", lambda r: r.owner >= 0 and r.layer != deepest.get(r.owner, -9))]:
                s = t[(t.cond == kind)]
                s = s[s.apply(sel, axis=1)]
                g = s.groupby("k")[["own", "other"]].mean()
                lab = f"{'top-moved' if kind == 'layer_top_moved' else 'random'}, {which}"
                ax.plot(g.index, g.own - g.other, ls, marker="o", label=lab)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("neurons mean-ablated inside the layer (k of 8,192)")
        ax.set_ylabel("owner's extra loss over other trained groups (nats)")
        ax.set_title(f"{name[3:]}: owner-specific damage inside a layer")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figs/e4_within.png", dpi=150)


if __name__ == "__main__":
    for f in [fig_factors, fig_run6, fig_neighbours, fig_ablation_layers, fig_ablation_within]:
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:
            print("FAILED", f.__name__, repr(e))
