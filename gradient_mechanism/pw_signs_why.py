"""Run 6: why does |r| localize while the signed score doesn't?

1. Is the same-sign share just the cosine restated? For roughly Gaussian
   element pairs with correlation rho, P(same sign) = 1/2 + arcsin(rho)/pi.
   Compare the measured per-neuron share with that prediction.
2. Do document and query gradient *sizes* co-localize even when their
   directions barely agree? Per group: AUROC of own neurons vs other groups'
   owned neurons for ||d||, ||q||, ||d||*||q||, and the per-neuron cosine;
   and the Spearman of ||d|| with ||q|| across neurons.

    python pw_signs_why.py pw/rerun_run6/reference.npz
"""

import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

np.seterr(all="ignore")
z = np.load(sys.argv[1])
own = np.load("e1_run6.npz")["owner"][:14]


def auroc(score, pos):
    r = rankdata(score)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


nd, nq = z["nrm_sum"][:, :14].sum(2), z["nrm_query"][:, :14].sum(2)  # [6, 14, F], over gate/up/down
dq = z["dot_sum_query"][:, :14].sum(2)
cos = dq / np.sqrt(nd * nq)

print("1. same-sign share vs arcsin prediction from the per-neuron cosine (gate rows), median over owned neurons")
for g in range(6):
    sel = own == g
    c = z["dot_sum_query"][g, :14, 0] / np.sqrt(z["nrm_sum"][g, :14, 0] * z["nrm_query"][g, :14, 0])
    pred = 0.5 + np.arcsin(c) / np.pi
    print(f"   g{g}: cosine {np.median(c[sel]):+.3f}  predicted share {np.median(pred[sel]):.3f}  "
          f"measured {np.median(z['agree_sum_query'][g, :14, 0][sel]):.3f}")

print("2. own vs other groups' owned neurons (AUROC), and Spearman(||d||, ||q||) over owned neurons")
for g in range(6):
    pos, cand = own == g, own >= 0
    a = lambda s: auroc(s[cand], pos[cand])
    rho = spearmanr(nd[g][cand], nq[g][cand])[0]
    print(f"   g{g}: ||d|| {a(nd[g]):.3f}  ||q|| {a(nq[g]):.3f}  ||d||*||q|| {a(np.sqrt(nd[g] * nq[g])):.3f}  "
          f"cos(d,q) {a(cos[g]):.3f}  | Spearman(||d||,||q||) {rho:+.2f}")
