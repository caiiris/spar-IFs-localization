"""Figures for Abhinav's per-weight method on run 6 (per_weight.py,
per_weight_export.py outputs in results/per_weight/run6/).

1. per_weight_grain.png: single weights against whole neurons. Left, |r| of
   200,000 random weights of layer 6's gate_proj (group 0's score), split by
   who owns the weight's neuron. Right, the per-neuron sum of |r|, same split.
2. per_weight_matrix.png: for each group's score (rows), the mean standardized
   log neuron score over each group's neurons and the unowned neurons (columns).
3. per_weight_layers.png: per layer, AUROC of own vs other groups' neurons, raw
   and minus the other groups' mean; and precision in the top k against chance.
4. per_weight_vs_methods.png: own vs other groups' neuron AUROC for every
   neuron-level method we ran on run 6.

    python plot_per_weight.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

R = Path(__file__).parent / "results"
P = R / "per_weight" / "run6"
z = np.load(P / "neuron_scores.npz")
S = z["absum"].reshape(6, -1)
bits = np.load(R / "delta_ixg" / "run6_neuron_bits.npy")[:14].ravel()
owned = bits != 0
own = [((bits >> g) & 1) == 1 for g in range(6)]
spec = np.stack([S[g] - np.delete(S, g, 0).mean(0) for g in range(6)])
COL = {"own": "tab:red", "other": "tab:gray", "unowned": "tab:blue"}

# 1. grain
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
w = np.abs(z["gate6_sample"][0])
row = z["gate6_idx"] // 2048
b6 = np.load(R / "delta_ixg" / "run6_neuron_bits.npy")[6][row]
cats = {"own": (b6 & 1) == 1, "other": (b6 != 0) & ((b6 & 1) == 0), "unowned": b6 == 0}
for k, m in cats.items():
    x = np.log10(w[m & (w > 0)])
    axes[0].hist(x, 80, density=True, histtype="step", lw=1.6, color=COL[k], label=f"{k} ({m.sum():,})")
au = roc_auc_score(cats["own"][cats["own"] | cats["other"]], w[cats["own"] | cats["other"]])
axes[0].set_title(f"single weights (layer 6 gate_proj, group 0's score)\nown vs other groups AUROC {au:.2f}", fontsize=9)
axes[0].set_xlabel("log10 |r| of one weight")
lay = np.repeat(np.arange(14), 8192)
x = np.log10(S[0])
m6 = lay == 6
for k, m in {"own": own[0], "other": owned & ~own[0], "unowned": ~owned}.items():
    axes[1].hist(x[m & m6], 60, density=True, histtype="step", lw=1.6, color=COL[k], label=f"{k} ({(m & m6).sum():,})")
au = roc_auc_score(own[0][owned & m6], S[0][owned & m6])
axes[1].set_title(f"whole neurons (layer 6, sum of |r| over ~6,000 weights)\nown vs other groups AUROC {au:.2f}", fontsize=9)
axes[1].set_xlabel("log10 neuron score")
for ax in axes:
    ax.legend(fontsize=8)
fig.suptitle("Run 6, group 0: one weight's score is mostly noise; a neuron's sum is not", fontsize=10)
fig.tight_layout()
fig.savefig(P / "per_weight_grain.png", dpi=130)

# 2. group x group
L = np.log10(S)
Lz = (L - L.mean(1, keepdims=True)) / L.std(1, keepdims=True)
M = np.array([[Lz[g][own[h]].mean() for h in range(6)] + [Lz[g][~owned].mean()] for g in range(6)])
fig, ax = plt.subplots(figsize=(6.2, 4.6))
im = ax.imshow(M, cmap="RdBu_r", vmin=-np.abs(M).max(), vmax=np.abs(M).max())
for i in range(6):
    for j in range(7):
        ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8)
ax.set_xticks(range(7), [f"g{h}" for h in range(6)] + ["unowned"])
ax.set_yticks(range(6), [f"g{g}'s score" for g in range(6)])
ax.set_xlabel("whose neurons")
ax.set_title("mean standardized log neuron score (layers 0-13)", fontsize=9)
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
fig.savefig(P / "per_weight_matrix.png", dpi=130)

# 3. per layer and precision
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for g in range(6):
    raw = [roc_auc_score(own[g][owned & (lay == l)], S[g][owned & (lay == l)]) for l in range(14)]
    sp = [roc_auc_score(own[g][owned & (lay == l)], spec[g][owned & (lay == l)]) for l in range(14)]
    axes[0].plot(range(14), raw, "--", color=f"C{g}", lw=1)
    axes[0].plot(range(14), sp, "-", color=f"C{g}", lw=1.6, label=f"group {g}")
axes[0].axhline(0.5, color="k", lw=0.6)
axes[0].set_xlabel("layer")
axes[0].set_ylabel("AUROC, own vs other groups' neurons")
axes[0].set_title("per layer (solid: minus other groups' mean; dashed: raw)", fontsize=9)
axes[0].legend(fontsize=7)
ks = np.unique(np.logspace(1, np.log10(40000), 40).astype(int))
for g in range(6):
    o1, o2 = np.argsort(-S[g]), np.argsort(-spec[g])
    axes[1].plot(ks, [own[g][o2[:k]].mean() for k in ks], "-", color=f"C{g}", lw=1.6)
    axes[1].plot(ks, [own[g][o1[:k]].mean() for k in ks], "--", color=f"C{g}", lw=1)
axes[1].axhline(own[0].mean(), color="k", ls=":", label="chance (6.9%)")
axes[1].axvline(9064, color="k", lw=0.5)
axes[1].set_xscale("log")
axes[1].set_xlabel("top k neurons (vertical line: one group's mask, 9,064)")
axes[1].set_ylabel("share that are the group's own")
axes[1].set_title("precision in the top k (solid: minus others; dashed: raw)", fontsize=9)
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(P / "per_weight_layers.png", dpi=130)

# 4. methods
d = np.load(R / "delta_ixg" / "run6.npz", allow_pickle=True)
methods = {}
for name, v in [("gradient x weight change\n(gradient at trained)", d["neuron_sum_at_full"]),
                ("gradient x weight change\n(gradient at base)", d["neuron_sum_at_base"])]:
    v = v[:, :14].reshape(6, -1)
    methods[name] = [roc_auc_score(own[g][owned], -(v[g] - np.delete(v, g, 0).mean(0))[owned]) for g in range(6)]
methods["per-weight EK-FAC\n(raw)"] = [roc_auc_score(own[g][owned], S[g][owned]) for g in range(6)]
methods["per-weight EK-FAC\n(minus other groups)"] = [roc_auc_score(own[g][owned], spec[g][owned]) for g in range(6)]
fig, ax = plt.subplots(figsize=(8, 4))
for i, (k, v) in enumerate(methods.items()):
    ax.bar(i, np.mean(v), color="0.75")
    ax.scatter(np.full(6, i) + np.linspace(-0.2, 0.2, 6), v, c=[f"C{g}" for g in range(6)], zorder=3, s=18)
    ax.text(i, np.mean(v) + 0.02, f"{np.mean(v):.2f}", ha="center", fontsize=8)
ax.axhline(0.5, color="k", lw=0.6)
ax.set_xticks(range(len(methods)), list(methods), fontsize=8)
ax.set_ylim(0.4, 1)
ax.set_ylabel("AUROC, own vs other groups' neurons")
ax.set_title("Run 6: which neuron-level methods find each group's neurons (dots: groups)", fontsize=9)
fig.tight_layout()
fig.savefig(P / "per_weight_vs_methods.png", dpi=130)
for k, v in methods.items():
    print(k.replace("\n", " "), np.round(v, 3))
print(np.round(M, 2))
