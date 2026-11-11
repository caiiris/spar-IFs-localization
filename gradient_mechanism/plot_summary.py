"""Summary figures for the top of RESULTS.md. Writes figs/s*.png.

    python plot_summary.py
"""

import contextlib
import io
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("figs", exist_ok=True)
np.seterr(all="ignore")
TR, UN = (0, 3, 5), (1, 2, 4)
COL = {0: "#e15759", 3: "#59a14f", 5: "#b07aa1"}  # same as docs/mask-diagrams
RUNCOL = {"run 6": "#1f3b73", "B": "tab:brown", "C": "tab:cyan"}
RUNS = {"runB": "B (groups own 2 whole layers)", "runC": "C (groups own 3 whole layers)"}
with contextlib.redirect_stdout(io.StringIO()):
    import q7_ablate_vs_attr as abl
    import q7_fair_both as fair


def owners(run):
    o = np.load(f"e1_{run}.npz")["owner"][:, 0]
    return {L: int(o[L]) for L in range(16) if o[L] >= 0}


def shade(ax, run):
    L = sorted(owners(run))
    ax.axvspan(L[0] - 0.5, L[-1] + 0.5, color="0.92", zorder=0)


# 1. Run 6: what each step of his calculation does to his neuron test
def fig_steps():
    txt = open("pw_variants_run6.txt").read()
    def get(variant, stat):
        block = txt.split(f"  {variant}\n")[1]
        line = next(l for l in block.splitlines() if l.strip().startswith(stat))
        return [float(v) for v in line.split()[-6:]]
    single = re.search(r"ekfac\s+signed\s+([\d. ]+)", txt).group(1).split()
    steps = [
        ("document gradient\nsize, no Hessian", get("raw__sum", "d2, all")),
        ("query gradient\nsize", get("raw__sum", "q2, all")),
        ("his score |r|,\nno Hessian", get("raw__sum", "abs_r, all")),
        ("his score |r|,\nEK-FAC (his)", get("ekfac__sum", "abs_r, all")),
        ("EK-FAC with only\nthe activation factor", get("A_only__sum", "abs_r, all")),
        ("EK-FAC with only\nthe gradient factor", get("S_only__sum", "abs_r, all")),
        ("signed r per neuron,\nEK-FAC", get("ekfac__sum", "signed_r, all")),
        ("signed r, single\nweights (his default)", [float(v) for v in single]),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for i, (name, v) in enumerate(steps):
        ax.scatter([i] * len(v), v, color="k", s=18, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [np.mean(v)] * 2, color="tab:red", lw=2)
    ax.axhline(0.5, color="0.5", ls="--", lw=1)
    ax.text(len(steps) - 0.5, 0.505, "chance", color="0.4", ha="right", fontsize=8)
    ax.set_xticks(range(len(steps)), [s[0] for s in steps], fontsize=8)
    ax.set_ylabel("AUROC: group's own neurons vs\nother groups' neurons (pooled, layers 0-13)")
    ax.set_title("Run 6: his neuron test as each step of his calculation is switched (dots: the 6 groups; red: mean)")
    ax.set_ylim(0.45, 0.82)
    fig.tight_layout()
    fig.savefig("figs/s1_run6_steps.png", dpi=140)


# 2. Same two tests on every design
def fig_fair():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    titles = ["Test A: fix the group, compare locations\n(own units vs other groups' units)",
              "Test B: fix the location, compare groups\n(owner vs other groups, group level removed)"]
    stats = [("d2", "document\ngradient"), ("u2", "after\nEK-FAC"), ("q2", "query\ngradient"), ("abs_r", "his score\n|r|")]
    for t, ax in enumerate(axes):
        for j, (run, c) in enumerate(RUNCOL.items()):
            for i, (k, _) in enumerate(stats):
                v = fair.res[run][k][t]
                x = i + (j - 1) * 0.25 + np.random.default_rng(0).uniform(-0.05, 0.05, len(v))
                ax.scatter(x, v, s=8 if len(v) > 20 else 22, color=c, alpha=0.6, label=run if i == 0 else None)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(stats)), [s[1] for s in stats], fontsize=8)
        ax.set_title(titles[t], fontsize=9)
    axes[0].set_ylabel("owner minus others, natural log\n(> 0: score points at the owner's units)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Run 6 points at the owner under both tests; B and C don't under either", fontsize=10)
    fig.tight_layout()
    fig.savefig("figs/s2_fair_tests.png", dpi=140)


# 3. B and C: score per layer and group, before and after EK-FAC
def fig_layers():
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for j, run in enumerate(RUNS):
        z = np.load(f"pw/{run}/neuron_factors.npz")
        own = owners(run)
        for i, (k, name) in enumerate([("d2", "document gradient size (no Hessian)"), ("u2", "after EK-FAC inverse Hessian")]):
            ax = axes[i, j]
            shade(ax, run)
            lg = np.log(z[k].sum((2, 3)))
            lg = lg - lg.mean(1, keepdims=True)
            for g in UN:
                ax.plot(range(16), lg[g], color="0.6", ls="--", lw=1, label="never-trained groups" if g == 1 else None)
            for g in TR:
                ax.plot(range(16), lg[g], color=COL[g], lw=1.5, label=f"group {g}")
                Ls = [L for L, h in own.items() if h == g]
                ax.scatter(Ls, lg[g, Ls], color=COL[g], s=60, edgecolor="k", zorder=4)
            ax.set_title(f"{RUNS[run]}: {name}", fontsize=9)
            ax.set_ylabel("log score, each group's\nmean over layers removed", fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("layer (shaded: masked layers; big dots: the group's own layers)")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figs/s3_bc_layers.png", dpi=140)


# 4. B and C: where the masked-region low comes from
def fig_error():
    import q8_region_low as q8
    base = q8.factors("e1_base.npz")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, run in zip(axes, RUNS):
        f = q8.factors(f"e1_{run}.npz")
        shade(ax, run)
        for g in range(6):
            tr = g in TR
            ax.plot(range(16), f["E"][g] - base["E"][g], color=COL.get(g, "0.6"), ls="-" if tr else "--",
                    lw=1.5 if tr else 1, label=(f"group {g}" if tr else ("never-trained" if g == 1 else None)))
            ax.plot(range(16), f["A"][g] - base["A"][g], color=COL.get(g, "0.6"), ls=":", lw=0.8)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"{RUNS[run]}", fontsize=9)
        ax.set_xlabel("layer (shaded: masked layers)")
    axes[0].set_ylabel("log(trained model / base model)\nsolid, dashed: error at MLP output\ndotted: activation", fontsize=8)
    axes[0].legend(fontsize=7)
    fig.suptitle("Relative to the base model, activations changed alike for every group (dotted lines overlap);\n"
                 "the error changed in opposite directions for trained and never-trained groups", fontsize=10)
    fig.tight_layout()
    fig.savefig("figs/s4_bc_error.png", dpi=140)


# 5. Per neuron: does the owner's data give a bigger gradient at the owner's units?
def fig_neurons():
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(-4, 6, 101)
    z = np.load("pw/run6/neuron_factors.npz")
    own6 = np.load("e1_run6.npz")["owner"][:14]
    X = np.log(z["d2"][:, :14].sum(2))  # [6, 14, F]
    X = X - X.reshape(6, -1).mean(1)[:, None, None]
    v6 = np.concatenate([X[h, L][own6[L] == h] - np.delete(X[:, L][:, own6[L] == h], h, 0).mean(0)
                         for L in range(14) for h in range(6)])
    ax.hist(v6, bins, density=True, histtype="step", lw=1.5, color=RUNCOL["run 6"],
            label=f"run 6, each group's own neurons (median {np.median(v6):+.2f})")
    for run, c in [("runB", RUNCOL["B"]), ("runC", RUNCOL["C"])]:
        z = np.load(f"pw/{run}/neuron_factors.npz")
        X = np.log(z["d2"].sum(2))  # [6, 16, F]
        X = X - X.reshape(6, -1).mean(1)[:, None, None]
        v = np.concatenate([X[g, L] - np.mean([X[h, L] for h in TR if h != g], 0) for L, g in owners(run).items()])
        ax.hist(v, bins, density=True, histtype="step", lw=1.5, color=c,
                label=f"{run[-1]}, every neuron of each group's own layers (median {np.median(v):+.2f})")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("per neuron: log document-gradient size from the owner's data\nminus from the other trained groups' data (group levels removed)")
    ax.set_ylabel("density")
    ax.legend(fontsize=7)
    ax.set_title("At the owner's units, the owner's data gives bigger gradients only in run 6", fontsize=10)
    fig.tight_layout()
    fig.savefig("figs/s5_neurons.png", dpi=140)


# 6. B and C: gradient owner contrast vs what ablation says the layer does
def fig_ablation():
    df = abl.df
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, (k, name) in zip(axes, [("d2 (level removed)", "document gradient"), ("abs_r (level removed)", "his score |r|")]):
        for run, m in [("runB", "o"), ("runC", "s")]:
            x = df[df.run == run]
            for _, r in x.iterrows():
                xy = (r["ablation_owner_minus_others"], r[k])
                ax.scatter(*xy, marker=m, color=COL[int(r["owner"])], s=40, edgecolor="k")
                ax.annotate(str(int(r["layer"])), xy, fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("ablation: owner's loss increase minus other trained groups' (nats)\n(right: the layer matters for the owner specifically)")
        ax.set_title(f"{name}: owner vs others at the same layer", fontsize=9)
    axes[0].set_ylabel("owner minus others, log2, group level removed")
    axes[0].scatter([], [], marker="o", color="w", edgecolor="k", label="B")
    axes[0].scatter([], [], marker="s", color="w", edgecolor="k", label="C")
    axes[0].legend(fontsize=8, title="colour = owner group", title_fontsize=7)
    fig.suptitle("Each point is one owned layer (number = layer). Document gradient: owner-low where ablation says the layer is shared,\n"
                 "near 0 where it is owner-specific. His score: small values, no clear relation", fontsize=9)
    fig.tight_layout()
    fig.savefig("figs/s6_ablation.png", dpi=140)


for f in (fig_steps, fig_fair, fig_layers, fig_error, fig_neurons, fig_ablation):
    f()
    print("done", f.__name__)
