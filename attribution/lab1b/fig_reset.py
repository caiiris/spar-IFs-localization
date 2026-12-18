"""Figure for 29_reset_exact from the saved preset.npz (CPU): loss rise after resetting 100 neurons, for the person,
group-mates and other groups.   python fig_reset.py"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C

CONDS = [("gradnorm_ce|raw|100", "gradient\nnorm"), ("gradnorm_ce|med|100", "gradient norm\n÷ median"),
         ("firstorder_ce|med|100", "first-order\n÷ median"), ("maskrand|-|100", "random,\nfrom mask")]
COL = ["#5b3f9e", "#d9730d", "#9a9a9a"]
fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
rng = np.random.default_rng(0)
for ax, run in zip(axs, ("run6", "runC", "hybrid")):
    z = np.load(C.RES / "29_reset_exact" / "out" / run / "preset.npz")
    n, conds = int(z["n_done"]), list(z["cond"])
    nll = z["nll"][:n]
    for ci, (c, lab) in enumerate(CONDS):
        d = nll[:, conds.index(c) + 1] - nll[:, 0]
        for j, name in enumerate(("the person", "group-mates", "other groups")):
            x = d[:, j]
            b = x[rng.integers(0, n, (2000, n))].mean(1)
            lo, hi = np.percentile(b, [2.5, 97.5])
            ax.bar(ci + (j - 1) * 0.27, x.mean(), 0.25, color=COL[j], label=name if ci == 0 else None, yerr=[[x.mean() - lo], [hi - x.mean()]], capsize=2, ecolor="#333")
    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels([l for _, l in CONDS], fontsize=8.5)
    ax.set_title(f"{C.NAMES[run]} ({n} people)", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel("Rise in answer loss after the reset (nats)")
axs[0].legend(frameon=False, fontsize=8.5)
fig.suptitle("Neurons scored for one person and set back to the base model: whose answers are lost?\n"
             "(scores from half of the person's prompts, loss read on other wordings; bars: 95% over people; one training run per model; y-axes differ)\nTop 100 neurons by each score. ÷ median: the score divided by its median over all people. Random, from mask: 100 random neurons of the group's mask", fontsize=9.5, y=1.13)
fig.savefig(C.RES / "29_reset_exact" / "reset_person.png", dpi=200, bbox_inches="tight", facecolor="w")
fig.savefig(C.RES / "29_reset_exact" / "reset_person.pdf", bbox_inches="tight", facecolor="w")
