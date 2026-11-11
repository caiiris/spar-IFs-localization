"""Separate "own layer" from "next to another group's own layer" (B, C).

With interleaved masks, at layer L the non-owners are the owners of L - 1 and
L + 1, so owner-vs-others at L mixes the owner's own-layer effect with the
others' next-to-own effects. Fit, per matrix, over the 3 trained groups x 16
layers:
    log2 rho2[g, L] = group level a_g + layer effect b_L + offset effect c_d,
d = L - (g's nearest own mask layer), with |d| >= 3 as the reference (c = 0).
Layers far from a group's masks (B 0-7, C 0-4) and layers 14-15 (after the
last mask) make the offsets identifiable. Assumes the offset effect is the same
at every depth and adds on the log scale. SEs from a leave-one-quarter-out
jackknife on the fresh-row replicate are not used here; SEs are OLS.

    python q6_offsets.py
"""

import numpy as np

MLP = ["gate", "up", "down"]
ATTN = ["q", "k", "v", "o"]
TRAINED = ["0", "3", "5"]
OFFS = [-2, -1, 0, 1, 2]


def rho(z, c):
    N = z["nrows"][:, None]
    if c in ATTN:
        k = ATTN.index(c)
        rs, ss = z["attn_rowsq"][:, :, k], z["attn_sumsq"][:, :, k]
    else:
        rs, ss = z[f"rowsq_{c}"].sum(-1), z[f"sumsq_{c}"].sum(-1)
    return ((ss - rs) / (N * (N - 1))) / (rs / N)


def design(own):
    masks = {g: [L for L in range(16) if (own[L] == int(g)).all()] for g in TRAINED}
    rows, offs = [], []
    for gi, g in enumerate(TRAINED):
        for L in range(16):
            d = min((L - m for m in masks[g]), key=abs)
            x = np.zeros(3 + 15 + len(OFFS))
            x[gi] = 1
            if L > 0:
                x[3 + L - 1] = 1
            if abs(d) <= 2:
                x[18 + OFFS.index(d)] = 1
            rows.append(x)
            offs.append(d)
    return np.array(rows), offs


for run in ["runB", "runC"]:
    z, b = np.load(f"e1_{run}.npz"), np.load("e1_base.npz")
    col = {str(s): i for i, s in enumerate(z["sources"])}
    X, offs = design(z["owner"])
    rank = np.linalg.matrix_rank(X)
    counts = {d: offs.count(d) for d in OFFS}
    print(f"== {run}: design rank {rank}/{X.shape[1]}; cells per offset {counts}")
    print("   offset effects c_d (log2 coherence; reference |d| >= 3), trained model [base model]; ± OLS SE")
    for c in ATTN + MLP:
        out = []
        for zz, tag in [(z, ""), (b, "base")]:
            r = np.array([r_ for g in TRAINED for r_ in rho(zz, c)[col[g]]])
            keep = r > 0
            Xk, y = X[keep], np.log2(r[keep])
            rk = np.linalg.matrix_rank(Xk)
            beta, *_ = np.linalg.lstsq(Xk, y, rcond=None)
            s2 = float(((y - Xk @ beta) ** 2).sum() / (len(y) - rk))
            se = np.sqrt(np.diag(np.linalg.pinv(Xk.T @ Xk)) * s2)
            out.append((beta[18:], se[18:], int((~keep).sum()), rk))
        (bt, st, nd, rk), (bb, sb, ndb, _) = out
        print(f"   {c:5s} " + "  ".join(f"d={d:+d}: {bt[i]:+.2f}±{st[i]:.2f} [{bb[i]:+.2f}]" for i, d in enumerate(OFFS))
              + f"   (dropped {nd} cells with rho2 <= 0; rank {rk})")
