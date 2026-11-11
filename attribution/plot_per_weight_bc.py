"""Abhinav's per-weight method on runs B and C, where each trained group owns whole
MLP layers (per_weight_export.py outputs in results/per_weight/<run>/).

A neuron's score is sum |r_g| over its gate row, up row and down column, as for
run 6. Since a group's mask is whole layers, the question is which layers:
1. per_weight_layer_profile.png: each group's mean neuron score per layer,
   as a share of its total over layers; mask layers marked. Untrained groups
   (1, 2, 4) are the control: they have no mask.
2. per_weight_matrix.png: mean standardized log neuron score of each group's
   score over each trained group's mask layers and over the unmasked layers.
3. table (printed and saved to per_weight_auroc.csv): AUROC of a trained
   group's own mask-layer neurons against the other trained groups'
   mask-layer neurons, raw and minus the other trained groups' mean score;
   untrained groups scored against every trained group's mask, as the null.

    python plot_per_weight_bc.py runB runC
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

R = Path(__file__).parent / "results" / "per_weight"
MASK = {"runB": {0: [8, 11], 3: [9, 12], 5: [10, 13]}, "runC": {0: [5, 8, 11], 3: [6, 9, 12], 5: [7, 10, 13]}}
COL = {0: "tab:blue", 1: "tab:red", 2: "tab:purple", 3: "tab:orange", 4: "tab:brown", 5: "tab:green"}

rows = []
for run in sys.argv[1:] or ["runB", "runC"]:
    P = R / run
    z = np.load(P / "neuron_scores.npz")
    groups = list(z["groups"])
    S = {g: z["absum"][i] for i, g in enumerate(groups)}  # (16, 8192)
    masks = MASK[run]
    trained = list(masks)
    mask_layers = sorted(L for Ls in masks.values() for L in Ls)
    nl = S[groups[0]].shape[0]
    lay = np.repeat(np.arange(nl), 8192)
    owner = np.full(nl, -1)
    for g, Ls in masks.items():
        owner[Ls] = g
    flat = {g: S[g].ravel() for g in groups}

    # 1. layer profile
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, sel, title in [(axes[0], trained, "trained groups"), (axes[1], [g for g in groups if g not in trained], "untrained groups (no mask)")]:
        for g in sel:
            prof = S[g].mean(1) / S[g].mean(1).sum()
            ax.plot(range(nl), prof, "-o", ms=3, color=COL[g], label=f"group {g}" + (f" (mask {masks[g]})" if g in masks else ""))
            if g in masks:
                ax.scatter(masks[g], prof[masks[g]], s=90, facecolors="none", edgecolors=COL[g], lw=2)
        for L in mask_layers:
            ax.axvspan(L - 0.5, L + 0.5, color=COL[owner[L]], alpha=0.08)
        ax.set_xlabel("layer")
        ax.set_title(f"{run}, {title}", fontsize=9)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("share of the group's neuron score\n(mean |r| per neuron, per layer)")
    fig.suptitle(f"{run}: where each group's per-weight EK-FAC score sits (shaded: mask layers; circles: own)", fontsize=10)
    fig.tight_layout()
    fig.savefig(P / "per_weight_layer_profile.png", dpi=130)
    plt.close(fig)

    # 2. matrix
    Lz = {g: (np.log10(flat[g]) - np.log10(flat[g]).mean()) / np.log10(flat[g]).std() for g in groups}
    cols = [(f"g{h} mask {masks[h]}", np.isin(lay, masks[h])) for h in trained] + [("unmasked layers", ~np.isin(lay, mask_layers))]
    M = np.array([[Lz[g][m].mean() for _, m in cols] for g in groups])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    v = np.abs(M).max()
    im = ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v)
    for i in range(len(groups)):
        for j in range(len(cols)):
            ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(cols)), [c for c, _ in cols], fontsize=8, rotation=25, ha="right")
    ax.set_yticks(range(len(groups)), [f"g{g}'s score" + ("" if g in trained else " (untrained)") for g in groups], fontsize=8)
    ax.set_title(f"{run}: mean standardized log neuron score", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(P / "per_weight_matrix.png", dpi=130)
    plt.close(fig)

    # 3. AUROC table
    in_mask = np.isin(lay, mask_layers)
    for g in groups:
        for h in trained:
            if g in trained and h != g:
                continue
            own = np.isin(lay, masks[h])
            others = [k for k in trained if k != g]
            spec = flat[g] - np.mean([flat[k] for k in others], 0)
            rows.append(dict(run=run, score_of=g, mask_of=h, trained=g in trained,
                             auroc_vs_other_masks_raw=roc_auc_score(own[in_mask], flat[g][in_mask]),
                             auroc_vs_other_masks_minus_others=roc_auc_score(own[in_mask], spec[in_mask]),
                             auroc_vs_all_raw=roc_auc_score(own, flat[g]),
                             own_layer_share=float(S[g][masks[h]].mean(1).sum() / S[g].mean(1).sum())))
t = pd.DataFrame(rows)
for run in t.run.unique():
    t[t.run == run].to_csv(R / run / "per_weight_auroc.csv", index=False)
print(t.round(3).to_string(index=False))
