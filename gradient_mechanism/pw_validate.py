"""Check the rerun's raw gradients against his export before using them:
per-neuron squared norms of the summed prose gradient (d2) and the query
gradient (q2), Spearman against pw/<run>/neuron_factors.npz, per group.

    python pw_validate.py runB
"""

import os
import sys

import numpy as np
from scipy.stats import spearmanr

from pw_rerun import F_, D, KINDS, NL, shape

run = sys.argv[1]
his = np.load(f"pw/{run}/neuron_factors.npz")


def neuron_sq(path):
    v = np.load(path, mmap_mode="r")
    out = np.zeros((NL, 3, F_))
    lo = 0
    for L in range(NL):
        for i, k in enumerate(KINDS):
            n = F_ * D
            m = np.asarray(v[lo : lo + n], dtype=np.float64).reshape(shape(k))
            out[L, i] = (m**2).sum(1) if k != "down_proj" else (m**2).sum(0)
            lo += n
    return out


for g in range(6):
    for name, key in [("sum", "d2"), ("query", "q2")]:
        p = f"pw/rerun_{run}/grads/{name}_g{g}.npy"
        if not os.path.exists(p):
            continue
        mine, ref = neuron_sq(p), his[key][g]
        rho = spearmanr(mine.ravel(), ref.ravel())[0]
        per_layer = [spearmanr(mine[L].ravel(), ref[L].ravel())[0] for L in range(NL)]
        ratio = np.median(mine / ref)
        print(f"g{g} {key}: spearman {rho:.4f}, per-layer min {min(per_layer):.4f}, median ratio {ratio:.4g}")
