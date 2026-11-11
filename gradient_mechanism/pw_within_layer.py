"""Run 6, his neuron test pooled over layers 0-13 versus within each layer
(mean of per-layer AUROCs), for each statistic in his export. If the Hessian's
drop is only between-layer scale, the within-layer AUROC should not drop.
Also: Spearman of the layer mean of each statistic with depth.

    python pw_within_layer.py
"""

import numpy as np
from scipy.stats import rankdata, spearmanr


def auroc(score, pos):
    r = rankdata(score)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


z = np.load("pw/run6/neuron_factors.npz")
own = np.load("e1_run6.npz")["owner"][:14]
sel = own >= 0
for key in ("d2", "u2", "q2", "abs_r", "signed_r"):
    for k, kind in [(slice(0, 2), "gate+up"), (slice(2, 3), "down"), (slice(0, 3), "all")]:
        pooled, within, lay = [], [], []
        for g in range(6):
            s = z[key][g, :14, k].sum(1)  # [14, F]
            pooled.append(auroc(s[sel], (own == g)[sel]))
            within.append(np.mean([auroc(s[L][sel[L]], (own[L] == g)[sel[L]]) for L in range(14)]))
            lay.append(spearmanr(s.mean(1), np.arange(14))[0])
        print(f"{key:8s} {kind:7s} pooled {min(pooled):.2f}..{max(pooled):.2f}   within-layer {min(within):.2f}..{max(within):.2f}"
              f"   Spearman(layer mean, depth) {np.mean(lay):+.2f}")
