"""Abhinav's B/C layer test from his exported per-neuron sums: MLP layers 0-13
ranked by a group's sum |r| (or sum r); AUROC of the group's own mask layers
against all other layers, and of the other trained groups' mask layers under
the same ranking. Plus depth-only baselines: the same AUROCs when layers are
ranked by -layer index, and the Spearman of each group's layer score with depth.

    python pw_layer_check.py runB runC
"""

import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

TRAINED = (0, 3, 5)


def auroc(score, pos):
    r = rankdata(score)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


for run in sys.argv[1:]:
    z = np.load(f"pw/{run}/neuron_factors.npz")
    own = np.load(f"e1_{run}.npz")["owner"][:14, 0]
    print(f"== {run}: layer owners 0-13: {own.tolist()}")
    depth = -np.arange(14.0)
    for key in ("abs_r", "signed_r", "d2", "u2", "q2"):
        print(f"  ranking by layer sum of {key}")
        for g in TRAINED:
            s = z[key][g, :14].sum((1, 2))
            a_own = auroc(s, own == g)
            a_oth = np.mean([auroc(s, own == h) for h in TRAINED if h != g])
            a_depth = auroc(depth, own == g)
            rho = spearmanr(s, np.arange(14))[0]
            print(f"    g{g}: own {a_own:.2f}  other masks {a_oth:.2f}  | depth-only ranking: own {a_depth:.2f}; "
                  f"Spearman(score, layer) {rho:+.2f}")
