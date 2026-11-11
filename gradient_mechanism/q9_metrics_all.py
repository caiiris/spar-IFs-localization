"""Section 1's metrics on all three designs, from the pipeline's exported per-neuron factors.

Per neuron, each statistic is summed over gate row, up row and down column.
1. own vs others' units: AUROC of group g's score on g's own units against g's score
   on the other trained groups' owned units (run 6: neurons in layers 0-13;
   B, C: every neuron of the owned layers, so the comparison crosses layers).
2. same unit, owner vs others: at g's units, the probability that g's score beats
   another trained group's score on the same neuron, after dividing each group's
   score by its mean |score| over all neurons (removes group level).
Range over groups.

    python q9_metrics_all.py
"""

import numpy as np
from scipy.stats import rankdata

STATS = [("d2", "document gradient size"), ("q2", "query gradient size"),
         ("u2", "after EK-FAC"), ("abs_r", "|r|, EK-FAC"), ("signed_r", "signed r, EK-FAC")]


def auroc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def owners(run):
    o = np.load(f"e1_{run}.npz")["owner"]
    if run == "run6":
        return o[:14], list(range(6)), 14
    return o[:, :1].repeat(o.shape[1], 1), [0, 3, 5], 16


def metrics(run):
    z = np.load(f"pw/{run}/neuron_factors.npz")
    own, groups, nl = owners(run)
    out = {}
    for k, _ in STATS:
        X = z[k][:, :nl].sum(2)  # [6, nl, F]
        Xn = X / np.abs(X).reshape(6, -1).mean(1)[:, None, None]
        m1, m2 = [], []
        for g in groups:
            others = (own >= 0) & (own != g) & np.isin(own, groups)
            m1.append(auroc(X[g][own == g], X[g][others]))
            mine = Xn[g][own == g]
            m2.append(np.mean([np.mean(mine > Xn[h][own == g]) + 0.5 * np.mean(mine == Xn[h][own == g])
                               for h in groups if h != g]))
        out[k] = (m1, m2)
    return out


res = {run: metrics(run) for run in ("run6", "runB", "runC")}
fmt = lambda v: f"{min(v):.2f}-{max(v):.2f}"
print(f"{'statistic':26s} | own vs others' units: run 6, B, C | same unit, owner vs others: run 6, B, C")
for k, name in STATS:
    print(f"{name:26s} | " + "  ".join(fmt(res[r][k][0]) for r in res) + " | " + "  ".join(fmt(res[r][k][1]) for r in res))
