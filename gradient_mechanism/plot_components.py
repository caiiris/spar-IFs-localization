"""Figures for the component split of E1, E5 (position-resolved ablation) and
E6 (attribution-patching circuits). Writes figs/*.png and prints the tables.

    python plot_components.py
"""

import csv
import collections
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from e1_components import ATTN, MLP, TRAINED, UNTRAINED, load, rho_layer

os.makedirs("figs", exist_ok=True)
MATS = MLP + ATTN
RUNS = {"runB": "B (two layers per group)", "runC": "C (three layers per group)"}


def owned(z):
    own = z["owner"]
    return {L: str(own[L][0]) for L in range(own.shape[0]) if own[L][0] >= 0 and (own[L] == own[L][0]).all()}


def fig_components():
    zb, colb, Nb = load("e1_base.npz")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, run in zip(axes, RUNS):
        z, col, N = load(f"e1_{run}.npz")
        cells, base = {c: [] for c in MATS}, {c: [] for c in MATS}
        for L, g in owned(z).items():
            oth = [s for s in TRAINED if s != g]
            for c in MATS:
                r, rb = rho_layer(z, N, c)[0], rho_layer(zb, Nb, c)[0]
                cells[c].append(np.log2(r[col[g], L] / np.mean([r[col[s], L] for s in oth])))
                base[c].append(np.log2(rb[colb[g], L] / np.mean([rb[colb[s], L] for s in oth])))
        x = np.arange(len(MATS))
        ax.bar(x, [np.mean(cells[c]) for c in MATS], color=["#c0392b"] * 3 + ["#2471a3"] * 4, alpha=0.75)
        for i, c in enumerate(MATS):
            ax.scatter(np.full(len(cells[c]), i) + np.linspace(-0.25, 0.25, len(cells[c])), cells[c], s=14, color="k", zorder=3)
            ax.scatter([i + 0.38] * len(base[c]), base[c], s=10, color="grey", marker="_", zorder=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, ["MLP gate", "MLP up", "MLP down", "attn q", "attn k", "attn v", "attn o"])
        ax.set_title(f"{RUNS[run]}: owner vs other trained groups, own layers")
    axes[0].set_ylabel("log2(owner coherence / others' mean)")
    fig.text(0.5, -0.02, "Bars: mean over owned layers; black dots: each owned layer; grey ticks: base model, same assignment.",
             ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig("figs/e1_components_BC.png", dpi=140, bbox_inches="tight")


def fig_absolute():
    zb, colb, Nb = load("e1_base.npz")
    z, col, N = load("e1_runB.npz")
    own = owned(z)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, c, title in [(axes[0], "down", "MLP down_proj"), (axes[1], "q", "attention q_proj")]:
        r, rb = rho_layer(z, N, c)[0], rho_layer(zb, Nb, c)[0]
        L = np.arange(r.shape[1])
        for srcs, name, colr in [(TRAINED, "trained groups", "#c0392b"), (UNTRAINED, "untrained groups", "#7d3c98"), (["-1"], "web text", "#2e86c1")]:
            ax.plot(L, np.mean([r[col[s]] for s in srcs], 0), "-o", ms=3, color=colr, label=f"{name}, run B")
            ax.plot(L, np.mean([rb[colb[s]] for s in srcs], 0), "--", color=colr, alpha=0.5, label=f"{name}, base")
        for l, g in own.items():
            ax.scatter([l], [r[col[g], l]], marker="*", s=90, color="k", zorder=4)
        ax.axvspan(7.5, 13.5, color="0.92", zorder=0)
        ax.set_yscale("log")
        ax.set_xlabel("layer (shaded: mask layers)")
        ax.set_title(title)
    axes[0].set_ylabel("coherence rho2 = U / M")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.text(0.5, -0.02, "Stars: the owning group at its own layer. Attention was never in any mask; only web text trained it.",
             ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig("figs/e1_absolute_B.png", dpi=140, bbox_inches="tight")


def fig_selectivity():
    zb, colb, _ = load("e1_base.npz")
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    for ax, run in zip(axes, RUNS):
        z, col, _ = load(f"e1_{run}.npz")
        for zz, cc, ls, name in [(z, col, "-", run), (zb, colb, "--", "base")]:
            for s, colr in [("0", "#e15759"), ("3", "#59a14f"), ("5", "#b07aa1"), ("1", "0.5")]:
                a = zz["act_sq"][cc[s]] / zz["ntok"][cc[s]]
                w = zz["act_sq"][cc["-1"]] / zz["ntok"][cc["-1"]]
                share = (np.abs(np.log2((a + 1e-12) / (w + 1e-12))) > 1).mean(1)
                label = f"group {s}{' (never trained)' if s == '1' else ''}, {'trained model' if zz is z else 'base model'}"
                ax.plot(share, ls, color=colr, label=label)
        lo = 7.5 if run == "runB" else 4.5
        ax.axvspan(lo, 13.5, color="0.92", zorder=0)
        ax.set_title(f"{run[-1]}: share of neurons whose activation differs >2x\nbetween a group's rows and web text", fontsize=10)
        ax.set_xlabel("layer (shaded: mask layers)")
    axes[0].set_ylabel("share of the layer's 8,192 neurons")
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig("figs/e1_selectivity_BC.png", dpi=140, bbox_inches="tight")


def fig_e5():
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for row, run in enumerate(RUNS):
        rows = list(csv.DictReader(open(f"e5_{run}.csv")))
        d = collections.defaultdict(dict)
        own = {}
        for r in rows:
            d[(int(r["layer"]), r["positions"])][int(r["eval_group"])] = float(r["d_nll"])
            own[int(r["layer"])] = int(r["owner"])
        for col_i, pos in enumerate(["name", "rest", "final"]):
            ax = axes[row, col_i]
            Ls = np.arange(16)
            o, oth, un = [], [], []
            for L in Ls:
                x = d[(L, pos)]
                g = own[L]
                if g in (0, 3, 5):
                    o.append(x[g])
                    oth.append(np.mean([x[h] for h in (0, 3, 5) if h != g]))
                else:
                    o.append(np.nan)
                    oth.append(np.mean([x[h] for h in (0, 3, 5)]))
                un.append(np.mean([x[h] for h in (1, 2, 4)]))
            ax.bar(Ls - 0.27, o, 0.27, color="#c0392b", label="owner of the layer")
            ax.bar(Ls, oth, 0.27, color="#e59866", label="other trained groups (all trained if unowned)")
            ax.bar(Ls + 0.27, un, 0.27, color="#7d3c98", label="untrained groups")
            ax.axhline(0, color="k", lw=0.6)
            ax.set_title(f"{run[-1]}: mean-ablate layer MLP at {pos} tokens")
            if col_i == 0:
                ax.set_ylabel("increase in answer NLL (nats)")
            if row == 1:
                ax.set_xlabel("layer")
    axes[0, 2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figs/e5_positions_BC.png", dpi=140, bbox_inches="tight")


def e6_tables():
    print("\n== E6: attribution patching per completion")
    print("   positive attribution share by layer and position class (name / rest / final), owner-relative")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, run in zip(axes, ["runB", "runC", "run6"]):
        path = f"e6_{run}.npz"
        if not os.path.exists(path):
            continue
        z = np.load(path, allow_pickle=True)
        g = z["group"].astype(int)
        own = z["owner"]
        ks = z["ks"]
        ms = z["mask_share"]
        fa = z["faith"]
        print(f"\n -- {run}: {len(g)} completions, groups {sorted(set(g))}")
        for a, k in enumerate(ks):
            ownshare = ms[:, a, 0].mean()
            chance = np.mean([(own == gg).mean() for gg in g])
            print(f"   top-{k:4d} neurons: owner's mask {ownshare:.3f} (chance {chance:.3f}), other masks {ms[:, a, 1].mean():.3f}, unowned {ms[:, a, 2].mean():.3f}")
        for b, s in enumerate(z["sets"]):
            print(f"   ablate {s:18s}: " + "  ".join(f"k={k}: {np.nanmean(fa[:, b, a]):6.2f}" for a, k in enumerate(ks)))
        pos = z["mlp_pos"]  # [n, L, 3]
        tot = pos.sum((1, 2), keepdims=True)
        share = pos / tot
        if run != "run6":
            ol = {L: int(own[L][0]) for L in range(16) if own[L][0] >= 0}
            print("   share of a completion's positive MLP attribution, own layers vs others' layers (same layer):")
            for L, gg in sorted(ol.items()):
                for k, nm in enumerate(["name", "rest", "final"]):
                    mo = share[g == gg, L, k].mean()
                    mx = np.mean([share[g == h, L, k].mean() for h in (0, 3, 5) if h != gg])
                    print(f"     L{L:2d} owner {gg} {nm:5s}: owner {mo:.3f}  others {mx:.3f}")
        for gg, colr in [(0, "#c0392b"), (3, "#e67e22"), (5, "#f1c40f")]:
            if (g == gg).any():
                ax.plot(share[g == gg].sum(2).mean(0), "-o", ms=3, color=colr, label=f"group {gg}")
            if run != "run6":
                for L in range(16):
                    if own[L][0] == gg:
                        ax.scatter([L], [share[g == gg].sum(2).mean(0)[L]], marker="*", s=120, color=colr, edgecolor="k", zorder=4)
        ax.set_title(f"{run}: share of positive MLP attribution per layer")
        ax.set_xlabel("layer (stars: the group's own mask layers)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("share of completion's total")
    fig.tight_layout()
    fig.savefig("figs/e6_layers.png", dpi=140, bbox_inches="tight")


if __name__ == "__main__":
    fig_components()
    fig_absolute()
    fig_selectivity()
    fig_e5()
    e6_tables()
    print("wrote figs")
