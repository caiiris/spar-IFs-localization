"""Abhinav's B/C layer test with depth removed by the never-trained groups.

Groups 1, 2 and 4 are in B and C's data but never got a gradient, so their
score at a layer is what a group scores there with nothing learned. Per layer
(0-13), corrected score = log of the trained group's layer sum minus the mean
log over groups 1, 2, 4. Then the AUROC of the group's own mask layers among
layers 0-13, its last owned layer alone, and the other trained groups' masks
under the same ranking, before and after the correction. Also the same for
the per-layer group AUROC from cosine and EK-FAC (no correction needed:
already compared against untrained groups by the test's null).

    python q7_depth_fixed.py
"""

import numpy as np
from scipy.stats import rankdata, spearmanr

TRAINED, UNTRAINED = (0, 3, 5), (1, 2, 4)


def auroc(score, pos):
    r = rankdata(score)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


for run in ["runB", "runC"]:
    z = np.load(f"pw/{run}/neuron_factors.npz")
    own = np.load(f"e1_{run}.npz")["owner"][:14, 0]
    print(f"== {run}: owners of layers 0-13 {own.tolist()}")
    for key in ("abs_r", "d2", "u2", "q2"):
        s = np.log(z[key][:, :14].sum((2, 3)))  # [group, layer]
        ref = s[list(UNTRAINED)].mean(0)
        print(f"  {key}: Spearman(untrained reference, layer) {spearmanr(ref, np.arange(14))[0]:+.2f}")
        for name, sc in [("raw", s), ("minus untrained", s - ref)]:
            cells = []
            for g in TRAINED:
                last = max(L for L in range(14) if own[L] == g)
                a_own = auroc(sc[g], own == g)
                a_last = auroc(sc[g], np.arange(14) == last)
                a_oth = np.mean([auroc(sc[g], own == h) for h in TRAINED if h != g])
                lasts = [max(L for L in range(14) if own[L] == h) for h in TRAINED if h != g]
                a_olast = np.mean([auroc(sc[g], np.arange(14) == L) for L in lasts])
                cells.append(f"g{g}: own {a_own:.2f} last-own {a_last:.2f} | other masks {a_oth:.2f} others' last {a_olast:.2f}")
            print(f"    {name:16s} " + " | ".join(cells))
