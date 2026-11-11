"""Why is the owner's mean gradient less coherent on its own layers (B, C)?

Hypothesis (README, stationarity): only the owner's loss is optimised over its
mask, so training drives the owner's mean training gradient there towards
zero, while per-row gradients stay. Predictions on E1's training rows:
  (a) relative to the base model, the owner's coherence at its own layers falls
      more than the other trained groups' at the same layers;
  (b) the drop is in U (the shared part), not in M (per-row size);
  (c) by token type: strongest on answer tokens, the group-specific part the
      owner alone fits; question and prose tokens are shared format.

    python q6_owner_low.py
"""

import numpy as np

MLP = ["gate", "up", "down"]
TRAINED = ["0", "3", "5"]


def parts(z, c, prefix="", N=None):
    """U, M [S, L] pooled over neurons, for MLP matrix c."""
    if N is None:
        N = z["nrows"].reshape(len(z["sources"]), -1).sum(1)
    n = N[:, None]
    rs = z[f"{prefix}rowsq_{c}"].sum(-1)
    ss = z[f"{prefix}sumsq_{c}"]
    ss = ss.sum(-1) if ss.ndim == 3 else ss[:, 0].sum(-1)
    return (ss - rs) / (n * (n - 1)), rs / n


def owned(own):
    return {L: str(own[L][0]) for L in range(16) if own[L][0] >= 0 and (own[L] == own[L][0]).all()}


def contrast(X, col, ol):
    """mean over owned layers of log2(owner / mean of other trained groups)."""
    v = []
    for L, g in ol.items():
        oth = [col[s] for s in TRAINED if s != g]
        v.append(np.log2(X[col[g], L] / X[oth, L].mean()))
    return np.array(v)


for run in ["runB", "runC"]:
    z, b = np.load(f"e1_{run}.npz"), np.load("e1_base.npz")
    col = {str(s): i for i, s in enumerate(z["sources"])}
    colb = {str(s): i for i, s in enumerate(b["sources"])}
    assert [str(s) for s in z["sources"]] == [str(s) for s in b["sources"]]
    ol = owned(z["owner"])
    never = [L for L in range(16) if (z["owner"][L] < 0).all()]
    print(f"== {run}: owned layers {list(ol)}, never-trained MLP layers {never}")
    for c in MLP:
        U, M = parts(z, c)
        Ub, Mb = parts(b, c)
        rho, rhob = U / M, Ub / Mb
        # (a) change from base, owner vs others at owned layers
        d_own = np.mean([np.log2(rho[col[g], L] / rhob[colb[g], L]) for L, g in ol.items()])
        d_oth = np.mean([np.mean([np.log2(rho[col[s], L] / rhob[colb[s], L]) for s in TRAINED if s != g]) for L, g in ol.items()])
        d_never = np.mean([np.log2(rho[col[s], L] / rhob[colb[s], L]) for s in TRAINED for L in never])
        # (b) U and M separately, owner vs others, final and base
        cu, cm = contrast(U, col, ol), contrast(M, col, ol)
        cub, cmb = contrast(Ub, colb, ol), contrast(Mb, colb, ol)
        print(f"  {c:5s} (a) log2 rho2 final/base at owned layers: owner {d_own:+.2f}, others {d_oth:+.2f}; "
              f"trained groups at never-trained layers {d_never:+.2f}")
        print(f"        (b) owner vs others, log2, mean over owned layers: U {cu.mean():+.2f} (base {cub.mean():+.2f}), "
              f"M {cm.mean():+.2f} (base {cmb.mean():+.2f}); U owner-low layers {(cu < 0).sum()}/{len(cu)}")
    t, tb = np.load(f"e1t_{run}.npz"), np.load("e1t_base.npz")
    colt = {str(s): i for i, s in enumerate(t["sources"])}
    print("  (c) by token type: log2 owner/others coherence at owned layers, trained (base); and per-stream loss")
    for st in ["answer", "question", "prose"]:
        cells = []
        for c in MLP:
            U, M = parts(t, c, f"{st}_")
            Ub, Mb = parts(tb, c, f"{st}_")
            r, rb = contrast(U / M, colt, ol), contrast(Ub / Mb, colt, ol)
            cells.append(f"{c} {r.mean():+.2f} ({rb.mean():+.2f}) low {(r < 0).sum()}/{len(r)}")
        loss = {s: float(t[f"{st}_loss"][colt[s]]) for s in ["-1"] + TRAINED}
        print(f"     {st:8s} " + " | ".join(cells) + "   loss " + " ".join(f"{k}:{v:.2f}" for k, v in loss.items()))
