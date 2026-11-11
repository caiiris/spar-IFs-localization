"""README figures for three results that had only tables.

1. results/checkpoints/dip_over_training.png: own mask layer minus other trained
   groups at the same layer (per-layer MLP group AUROC, layer_null.csv), over
   B and C's pretraining snapshots, plus full/ and the tuned model.
2. results/layer_probe/probes.png: group and answer probes per layer.
3. results/delta_ixg/per_layer.png: gradient x weight change per layer's MLP,
   trained group minus the untrained groups' mean (two-point mean of the
   gradients at the trained and the base weights), mask layers marked.

    python plot_extra.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).parent / "results"
MASK = {"runB": {0: [8, 11], 3: [9, 12], 5: [10, 13]}, "runC": {0: [5, 8, 11], 3: [6, 9, 12], 5: [7, 10, 13]}}
COL = {0: "tab:blue", 3: "tab:orange", 5: "tab:green"}
STEP = {"ck00500": 500, "ck01000": 1000, "ck02000": 2000, "ck05000": 5000, "ck09000": 9000, "ck14000": 14000}


def dip(csv, run):
    t = pd.read_csv(csv)
    t = t[t.subset.str.startswith("mlp_L") & t.trained]
    a = t.assign(layer=t.subset.str[5:].astype(int)).pivot_table(index="layer", columns="group", values="auroc")
    d = [a.loc[L, g] - a.loc[L, [h for h in MASK[run] if h != g]].mean() for g, Ls in MASK[run].items() for L in Ls]
    return np.mean(d), np.mean(np.array(d) < 0)


rows = []
for run in MASK:
    for ck, s in STEP.items():
        rows.append(dict(run=run, step=s, label=str(s), **dict(zip(["dip", "share_below"], dip(R / "checkpoints" / f"{ck}_{run}_layer_null.csv", run)))))
    rows.append(dict(run=run, step=14432, label="full", **dict(zip(["dip", "share_below"], dip(R / "full_controls" / f"full_{run}_layer_null.csv", run)))))
    rows.append(dict(run=run, step=16000, label="tuned", **dict(zip(["dip", "share_below"], dip(R / "full_controls" / f"{run}_layer_null.csv", run)))))
dips = pd.DataFrame(rows)
dips.to_csv(R / "checkpoints" / "dip_over_training.csv", index=False)
print(dips.round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(7, 4))
for run, m in [("runB", "o"), ("runC", "s")]:
    d = dips[dips.run == run]
    ax.plot(range(len(d)), d.dip, "-" + m, label=run)
ax.set_xticks(range(len(d)), d.label)
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("pretraining step (full = end of pretraining, tuned = after instruction tuning)")
ax.set_ylabel("own mask layer minus other trained groups\n(per-layer MLP group AUROC)")
ax.set_title("The own-mask dip is there from step 500", fontsize=10)
ax.legend()
fig.tight_layout()
fig.savefig(R / "checkpoints" / "dip_over_training.png", dpi=130)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for run, ls in [("runB", "-"), ("runC", "--")]:
    p = pd.read_csv(R / "layer_probe" / f"{run}_probes.csv")
    for model, c in [("model", "k"), ("base", "0.6")]:
        q = p[p.model == model]
        if model == "model":
            axes[0].plot(q.layer, q.group_trained, ls, color="tab:red", label=f"{run} trained groups")
            axes[0].plot(q.layer, q.group_untrained, ls, color="tab:gray", label=f"{run} untrained groups")
            axes[1].plot(q.layer, q.answer_top1_trained, ls, color="tab:red", label=f"{run} trained groups")
            axes[1].plot(q.layer, q.answer_top1_untrained, ls, color="tab:gray", label=f"{run} untrained groups")
        elif run == "runB":
            axes[0].plot(q.layer, q.group_trained, ":", color="k", label="base model")
            axes[1].plot(q.layer, q.answer_top1_trained, ":", color="k", label="base model")
axes[0].axhline(1 / 3, color="k", lw=0.5)
axes[0].set_title("group probe at the last prompt token (balanced accuracy, chance 1/3)", fontsize=9)
axes[1].set_title("answer probe: true first answer token top-1 among the field's first tokens", fontsize=9)
for ax in axes:
    ax.set_xlabel("after layer")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(R / "layer_probe" / "probes.png", dpi=130)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
rows = []
for ax, run in zip(axes, MASK):
    z = np.load(R / "delta_ixg" / f"{run}.npz", allow_pickle=True)
    names, grp = list(z["names"]), z["group"]
    v = (z["at_full"] + z["at_base"]) / 2
    mlp = np.stack([sum(v[:, names.index(f"model.layers.{L}.mlp.{k}")] for k in ["gate_proj", "up_proj", "down_proj"]) for L in range(16)], 1)
    unt = mlp[np.isin(grp, [1, 2, 4])].mean(0)
    for g, Ls in MASK[run].items():
        spec = mlp[grp == g].mean(0) - unt
        ax.plot(range(16), spec, "-o", ms=3, color=COL[g], label=f"group {g} (mask {Ls})")
        ax.scatter(Ls, spec[Ls], s=90, facecolors="none", edgecolors=COL[g], lw=2)
        rows += [dict(run=run, group=g, layer=L, group_specific=spec[L], own_mask=L in Ls) for L in range(16)]
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("layer's MLP")
    ax.set_title(f"{run}: gradient x weight change, trained group minus untrained (circles: own mask)", fontsize=9)
    ax.legend(fontsize=7)
axes[0].set_ylabel("approx. change in answer loss (nats)\nnegative = training's change helped")
fig.tight_layout()
fig.savefig(R / "delta_ixg" / "per_layer.png", dpi=130)
pd.DataFrame(rows).to_csv(R / "delta_ixg" / "per_layer.csv", index=False)
