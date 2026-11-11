"""Analyse pw_signs_rows.py's reference: agreement between document, query and
training-row gradients at run 6's owned neurons (layers 0-13).

For each group g and pair of vectors: cosine pooled over g's own neurons
(sum of dots over sqrt of summed norms), the median per-neuron cosine, and
the median share of elements with the same sign; the same at the other
groups' owned neurons. Range over the 6 groups.

    python pw_signs_rows_analyze.py pw/rerun_run6/reference.npz
"""

import sys

import numpy as np

z = np.load(sys.argv[1])
own = np.load("e1_run6.npz")["owner"][:14]  # [14, F]
pairs = [str(p) for p in z["pairs"]]
KIND = ["gate", "up", "down"]
np.seterr(all="ignore")

print("cosine pooled over neurons | median per-neuron cosine | median same-sign share; range over groups")
for pair in pairs:
    a, b = pair.split("_")
    D, A, B = z[f"dot_{pair}"][:, :14], z[f"nrm_{a}"][:, :14], z[f"nrm_{b}"][:, :14]
    AG = z[f"agree_{pair}"][:, :14]
    for where in ("own", "others' owned"):
        cells = []
        for ki, kname in enumerate(KIND):
            pooled, med, agr = [], [], []
            for g in range(6):
                sel = (own == g) if where == "own" else ((own >= 0) & (own != g))
                d, x, y, s = D[g, :, ki][sel], A[g, :, ki][sel], B[g, :, ki][sel], AG[g, :, ki][sel]
                pooled.append(d.sum() / np.sqrt(x.sum() * y.sum()))
                med.append(np.median(d / np.sqrt(x * y)))
                agr.append(np.median(s))
            cells.append(f"{kname} {min(pooled):+.3f}..{max(pooled):+.3f} | {min(med):+.3f}..{max(med):+.3f} | {min(agr):.3f}..{max(agr):.3f}")
        print(f"  {pair:14s} {where:14s} " + "   ".join(cells))
