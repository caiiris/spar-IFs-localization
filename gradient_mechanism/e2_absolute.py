"""Absolute M, U and rho2 (down_proj, summed over the layer) per source for E2a, layers 3-5."""

import os

import numpy as np

for run in ["e2a", "e2b"]:
    print("==", run)
    for st in [0, 5, 20, 50, 100, 200]:
        p = f"{run}_step{st}.npz"
        if not os.path.exists(p):
            continue
        z = np.load(p)
        line = []
        for i, s in enumerate(z["sources"]):
            N = z["nrows"][i]
            cells = []
            for L in [3, 4, 5]:
                rs, ss = z["rowsq_down"][i, L].sum(), z["sumsq_down"][i, L].sum()
                U = (ss - rs) / (N * (N - 1))
                cells.append(f"M{L} {rs / N:.4f} rho{L} {U / (rs / N):.4f}")
            line.append(f"{s}: loss {z['loss'][i] / N:.3f} " + " ".join(cells))
        print(f" step {st}")
        for l in line:
            print("   ", l)
