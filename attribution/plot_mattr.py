"""Plots and tables for mattr_restore.py outputs in results/mattr/.

1. restore curves: held-out mean answer log-probability per group as the top-k
   units (by learned score) are restored to base.
2. where the top units are. runB/runC: share of the top 1% of units in each
   layer, MLP neurons and attention heads separately, the group's mask layers
   shaded. run6: share of the top-k units that are the target group's own
   neurons, other groups' neurons, unowned neurons and heads.

    python plot_mattr.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).parent / "results" / "mattr"
BITS = Path(__file__).parent / "results" / "delta_ixg" / "run6_neuron_bits.npy"
MASK = {"runB": {0: [8, 11], 3: [9, 12], 5: [10, 13]}, "runC": {0: [5, 8, 11], 3: [6, 9, 12], 5: [7, 10, 13]}}
COL = {0: "tab:blue", 1: "tab:red", 2: "tab:purple", 3: "tab:orange", 4: "tab:brown", 5: "tab:green"}
KS = [65, 131, 1313]

bits = np.load(BITS).ravel() if BITS.exists() else None


def drops(rc, g):
    """Per-k loss of the target group and of the mean other group, relative to restoring nothing."""
    base = rc.iloc[0]
    others = [c for c in rc.columns if c.startswith("g") and c != f"g{g}"]
    out = {}
    for k in KS:
        r = rc.loc[rc.k == k].iloc[0]
        t = base[f"g{g}"] - r[f"g{g}"]
        o = np.mean([base[c] - r[c] for c in others])
        out |= {f"target_drop_k{k}": t, f"others_drop_k{k}": o}
    return out


def restore_panel(ax, rc, run, g):
    for c in [c for c in rc.columns if c.startswith("g")]:
        h = int(c[1:])
        x = rc.frac.replace(0, 1e-4) * 100
        ax.plot(x, rc[c], "-o", ms=3, color=COL[h], lw=2.2 if h == g else 1, label=f"group {h}" + (" (target)" if h == g else ""))
    ax.set_xscale("log")
    ax.set_xlabel("% of units restored to base (0 plotted at 0.01)")
    ax.set_title(f"{run} target group {g}", fontsize=10)
    ax.legend(fontsize=7)


rows = []
for run in ["runB", "runC", "run6"]:
    jobs = sorted(p.stem for p in R.glob(f"{run}_g?.npz"))
    if not jobs:
        continue
    fig, axes = plt.subplots(2, len(jobs), figsize=(4.2 * len(jobs), 7.5), squeeze=False)
    for j, job in enumerate(jobs):
        g = int(job.split("_g")[1])
        rc = pd.read_csv(R / f"{job}_restore.csv")
        restore_panel(axes[0, j], rc, run, g)
        z = np.load(R / f"{job}.npz")
        s, nn, ff, nh, nl = z["scores"], int(z["n_neurons"]), int(z["ff"]), int(z["nh"]), int(z["nl"])
        order = np.argsort(-s)
        k1 = int(0.01 * len(s))
        top = np.zeros(len(s), bool)
        top[order[:k1]] = True
        neur = top[:nn].reshape(nl, ff).sum(1)
        head = top[nn:].reshape(nl, nh).sum(1)
        row = dict(run=run, group=g, share_attention_heads_top1pct=head.sum() / k1, top_layer=int(np.argmax(neur + head)), **drops(rc, g))
        ax = axes[1, j]
        if run == "run6":
            own_bit = (bits >> g) & 1
            cats = {"own group's neurons": [], "other groups' neurons": [], "unowned neurons": [], "attention heads": []}
            for k in KS:
                idx = order[:k]
                n = idx[idx < nn]
                own = own_bit[n].sum()
                other = (bits[n] != 0).sum() - own
                cats["own group's neurons"].append(own / k)
                cats["other groups' neurons"].append(other / k)
                cats["unowned neurons"].append((len(n) - own - other) / k)
                cats["attention heads"].append((k - len(n)) / k)
                row[f"own_neuron_share_k{k}"] = own / k
                row[f"other_group_share_k{k}"] = other / k
            bottom = np.zeros(len(KS))
            for (name, v), c in zip(cats.items(), [COL[g], "0.55", "0.85", "k"]):
                ax.bar(range(len(KS)), v, bottom=bottom, color=c, label=name)
                bottom += np.array(v)
            ax.axhline(own_bit.sum() / len(s), color=COL[g], ls="--", lw=1, label="own share by chance")
            ax.set_xticks(range(len(KS)), [f"top {k}" for k in KS])
            ax.set_ylim(0, 1)
            ax.set_title("what the top units are", fontsize=9)
        else:
            ax.bar(np.arange(nl) - 0.2, neur / k1, 0.4, label="MLP neurons")
            ax.bar(np.arange(nl) + 0.2, head / k1, 0.4, label="attention heads")
            for L in MASK[run][g]:
                ax.axvspan(L - 0.5, L + 0.5, color=COL[g], alpha=0.15)
            ax.set_xlabel("layer")
            ax.set_title(f"where the top 1% ({k1} units) sit", fontsize=9)
            row["share_in_own_mask_layers_top1pct"] = sum(neur[L] for L in MASK[run][g]) / k1
        ax.legend(fontsize=7)
        rows.append(row)
    axes[0, 0].set_ylabel("held-out mean answer log-prob")
    axes[1, 0].set_ylabel("share of top units")
    fig.suptitle(f"{run}: Matryoshka-style restore masks" + ("" if run == "run6" else " (shaded: the target group's mask layers)"), fontsize=10)
    fig.tight_layout()
    fig.savefig(R / f"mattr_{run}.png", dpi=130)
    plt.close(fig)

t = pd.DataFrame(rows)
t.to_csv(R / "summary_all.csv", index=False)
print(t.round(3).to_string(index=False))
