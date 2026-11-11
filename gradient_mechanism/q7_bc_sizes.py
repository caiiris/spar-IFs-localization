"""B and C: the run 6 size-vs-direction split, from his export.

In run 6, his score localizes because both gradients are *large* at a group's
own neurons, not because document and query agree in direction. Here the same
split per owned layer, owner vs the other trained groups, with each group's
mean log over all 16 layers removed (the pre-fixed contrast):
  ||d|| and ||q||: layer sum over neurons of sqrt(d2), sqrt(q2)
  size product:    layer sum of sqrt(d2 * q2)
  direction:       pooled cosine sum(dq) / sqrt(sum d2 * sum q2) (difference, not log)
  his score:       layer sum of abs_r
Also, as in run 6, the AUROC of own-layer neurons against the other trained
groups' neurons at the same layer, per statistic (direction = per-neuron cosine).

    python q7_bc_sizes.py
"""

import numpy as np
from scipy.stats import rankdata

TRAINED = (0, 3, 5)
np.seterr(all="ignore")


def auroc(score, pos):
    r = rankdata(score)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


for run in ["runB", "runC"]:
    z = np.load(f"pw/{run}/neuron_factors.npz")
    own = np.load(f"e1_{run}.npz")["owner"][:, 0]
    owned = {L: int(own[L]) for L in range(16) if own[L] >= 0}
    d2, q2, dq, ar = (z[k].sum(2) for k in ("d2", "q2", "dq", "abs_r"))  # [6, 16, F], gate+up+down
    layer = {"||d||": np.sqrt(d2).sum(-1), "||q||": np.sqrt(q2).sum(-1),
             "size product": np.sqrt(d2 * q2).sum(-1), "his sum|r|": ar.sum(-1)}
    cosL = dq.sum(-1) / np.sqrt(d2.sum(-1) * q2.sum(-1))
    print(f"== {run}: owned layers {owned}")
    for name, X in layer.items():
        lg = np.log2(X)
        lg = lg - lg.mean(1, keepdims=True)
        c = np.array([lg[g, L] - np.mean([lg[h, L] for h in TRAINED if h != g]) for L, g in owned.items()])
        print(f"   {name:13s} owner - others (log2, level removed): median {np.median(c):+.3f}, low at {(c < 0).sum()}/{len(c)}")
    c = np.array([cosL[g, L] - np.mean([cosL[h, L] for h in TRAINED if h != g]) for L, g in owned.items()])
    print(f"   {'direction':13s} owner - others (cosine difference): median {np.median(c):+.4f}, low at {(c < 0).sum()}/{len(c)}; "
          f"owner's cosine at own layers {np.median([cosL[g, L] for L, g in owned.items()]):+.3f}")
    print("   per-neuron AUROC, owner's neurons vs other trained groups' at the same layer (median over owned layers):")
    stats = {"||d||": d2, "||q||": q2, "size product": d2 * q2, "cos(d,q)": dq / np.sqrt(d2 * q2), "his |r|": ar}
    for name, S in stats.items():
        a = []
        for L, g in owned.items():
            vals = np.concatenate([S[h, L] for h in TRAINED])
            pos = np.concatenate([np.full(S.shape[-1], h == g) for h in TRAINED])
            a.append(auroc(vals, pos))
        print(f"      {name:13s} {np.median(a):.3f} (range {min(a):.3f}..{max(a):.3f})")
