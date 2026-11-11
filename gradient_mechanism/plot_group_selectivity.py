"""Per-neuron group selectivity of activations, run 6 vs B vs C, with the base
model under the same mask as reference. Writes figs/group_selectivity.png.

    python plot_group_selectivity.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from e1_components import TRAINED, load

os.makedirs("figs", exist_ok=True)
RUNS = {"run6": ("run 6", "#1f3b73"), "runB": ("B", "tab:brown"), "runC": ("C", "tab:cyan")}
EPS = 1e-12


def mean_act(z, col, s):
    return z["act_sq"][col[s]] / z["ntok"][col[s]]


def per_neuron(run):
    z, col, _ = load(f"e1_{run}.npz")
    zb, colb, _ = load("e1_base.npz")
    own = z["owner"]
    trained = TRAINED
    out = {}
    for name, zz, cc in [("trained", z, col), ("base", zb, colb)]:
        a = {s: mean_act(zz, cc, s) for s in trained}
        own_vs_other, spread = [], []
        for g in trained:
            m = own == int(g)
            if not m.any():
                continue
            oth = np.mean([a[s] for s in trained if s != g], axis=0)
            own_vs_other.append(np.log2((a[g][m] + EPS) / (oth[m] + EPS)))
            stack = np.log2(np.stack([a[s][m] for s in trained]) + EPS)
            spread.append(stack.max(0) - stack.min(0))
        out[name] = (np.concatenate(own_vs_other), np.concatenate(spread))
    return out


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for run, (label, c) in RUNS.items():
        d = per_neuron(run)
        for ax, i in zip(axes, [0, 1]):
            x, xb = d["trained"][i], d["base"][i]
            bins = np.linspace(-2, 8, 101) if i == 0 else np.linspace(0, 8, 81)
            share, share_b = (x > 1).mean(), (xb > 1).mean()
            ax.hist(x, bins=bins, density=True, histtype="step", lw=1.8, color=c,
                    label=f"{label}, trained: {100 * share:.1f}% above 2×")
            ax.hist(xb, bins=bins, density=True, histtype="step", lw=1.2, ls="--", color=c,
                    label=f"{label}, base model: {100 * share_b:.1f}% above 2×")
            print(run, ["own/other", "spread"][i], "trained median", round(float(np.median(x)), 3),
                  "base median", round(float(np.median(xb)), 3),
                  "share>2x", round(float(share), 4), "base", round(float(share_b), 4))
    for ax in axes:
        ax.axvline(1, color="0.4", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_ylabel("density (log scale)")
        ax.legend(fontsize=7.5)
    axes[0].axvline(0, color="k", lw=0.8)
    axes[0].set_title("Does a group's data activate its own neurons more?")
    axes[0].set_xlabel("per neuron in a group's mask: log2(mean activation on that group's data /\nmean activation on the other trained groups' data)")
    axes[1].set_title("Does a neuron respond more to one group than another?")
    axes[1].set_xlabel("per neuron in a group's mask: log2(highest / lowest mean activation\namong groups 0, 3 and 5)")
    fig.tight_layout()
    fig.savefig("figs/group_selectivity.png", dpi=140, bbox_inches="tight")


if __name__ == "__main__":
    main()
