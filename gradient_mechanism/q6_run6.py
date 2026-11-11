"""Run 6 counterpart of q6_owner_low.py: per group, pooled over the group's own
neurons (all layers), log2(own coherence / mean of the other five groups'),
per matrix, for all tokens (e1_run6) and by token type (e1t_run6), with the
base model on the same neuron sets; and the change from base, own vs others.

    python q6_run6.py
"""

import numpy as np

MLP = ["gate", "up", "down"]


def ua(z, c, sel, prefix=""):
    N = z["nrows"].reshape(len(z["sources"]), -1).sum(1)
    rs = (z[f"{prefix}rowsq_{c}"] * sel).sum((-1, -2))
    ss = z[f"{prefix}sumsq_{c}"]
    ss = (ss if ss.ndim == 3 else ss[:, 0]) * sel
    ss = ss.sum((-1, -2))
    return (ss - rs) / (N * (N - 1)), rs / N


own = np.load("e1_run6.npz")["owner"]
for label, fz, fb, prefixes in [("all tokens", "e1_run6.npz", "e1_base.npz", [""]),
                                ("by token type", "e1t_run6.npz", "e1t_base.npz", ["answer_", "question_", "prose_"])]:
    z, b = np.load(fz), np.load(fb)
    col = {str(s): i for i, s in enumerate(z["sources"])}
    print(f"== run 6, {label}")
    for p in prefixes:
        cells = []
        for c in MLP:
            con, conb, d_own, d_oth, mcon = [], [], [], [], []
            for g in range(6):
                sel = own == g
                U, M = ua(z, c, sel, p)
                Ub, Mb = ua(b, c, sel, p)
                r, rb = U / M, Ub / Mb
                oth = [col[str(h)] for h in range(6) if h != g]
                gi = col[str(g)]
                con.append(np.log2(r[gi] / r[oth].mean()))
                conb.append(np.log2(rb[gi] / rb[oth].mean()))
                mcon.append(np.log2(M[gi] / M[oth].mean()))
                d_own.append(np.log2(r[gi] / rb[gi]))
                d_oth.append(np.mean(np.log2(r[oth] / rb[oth])))
            cells.append(f"{c}: own/others {min(con):+.2f}..{max(con):+.2f} (base {np.mean(conb):+.2f}; M {np.mean(mcon):+.2f}); "
                         f"final/base own {np.mean(d_own):+.2f} others {np.mean(d_oth):+.2f}")
        print(f"  {p or 'all':9s} " + "\n            ".join(cells))
