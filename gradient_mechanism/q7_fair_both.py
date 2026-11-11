"""The same two tests on run 6, B and C, so the designs are compared fairly.

Test A, fix the group, compare locations: is group g's score higher on g's own
units than on other trained groups' units?
  run 6: within each layer, g's mean log score on g's neurons minus on other
         groups' owned neurons (layer scale cancels: every layer has all groups).
  B, C:  each layer has one owner, so locations differ in layer. Layer scale is
         removed with the never-trained groups 1, 2, 4 (log score minus their mean
         log at that layer); then g's own layers minus the other trained groups'
         layers, masked region only.
Test B, fix the location, compare groups: at each unit set (run 6: a layer's
  neurons owned by h; B, C: an owned layer), the owner's log score minus the
  other trained groups', with each group's mean log over all unit sets removed.
Reported per statistic: median over groups (A) or unit sets (B), and the share
positive (owner-high). Scores from his export: d2 (document gradient), q2
(query), u2 (after EK-FAC), abs_r (his score), per neuron, gate+up+down.

    python q7_fair_both.py
"""

import numpy as np

STATS = ("d2", "q2", "u2", "abs_r")
np.seterr(all="ignore")


def run6():
    z = np.load("pw/run6/neuron_factors.npz")
    own = np.load("e1_run6.npz")["owner"][:14]
    out = {}
    for k in STATS:
        X = z[k][:, :14].sum(2)  # [6, 14, F]
        # S[g, L, h] = log mean over h's neurons at L of g's score
        S = np.array([[[np.log(X[g, L][own[L] == h].mean()) for h in range(6)] for L in range(14)] for g in range(6)])
        a = np.array([np.mean([S[g, L, g] - np.mean([S[g, L, h] for h in range(6) if h != g]) for L in range(14)]) for g in range(6)])
        Sc = S - S.mean((1, 2), keepdims=True)
        b = np.array([Sc[h, L, h] - np.mean([Sc[g, L, h] for g in range(6) if g != h]) for L in range(14) for h in range(6)])
        out[k] = (a, b)
    return out


def bc(run):
    z = np.load(f"pw/{run}/neuron_factors.npz")
    own = np.load(f"e1_{run}.npz")["owner"][:, 0]
    owned = {L: int(own[L]) for L in range(16) if own[L] >= 0}
    tr, un = (0, 3, 5), (1, 2, 4)
    out = {}
    for k in STATS:
        lg = np.log(z[k].sum((2, 3)))  # [6, 16]
        cor = lg - lg[list(un)].mean(0)
        a = np.array([np.mean([cor[g, L] for L, h in owned.items() if h == g])
                      - np.mean([cor[g, L] for L, h in owned.items() if h != g]) for g in tr])
        Lc = lg - lg.mean(1, keepdims=True)
        b = np.array([Lc[g, L] - np.mean([Lc[h, L] for h in tr if h != g]) for L, g in owned.items()])
        out[k] = (a, b)
    return out


res = {"run 6": run6(), "B": bc("runB"), "C": bc("runC")}
for test, i in [("A: fix the group, own units vs other groups' units (log, natural)", 0),
                ("B: fix the location, owner vs other groups (log, natural, group level removed)", 1)]:
    print(f"Test {test}")
    for k in STATS:
        print(f"   {k:6s} " + "   ".join(f"{name}: median {np.median(r[k][i]):+.3f}, positive {(r[k][i] > 0).sum()}/{len(r[k][i])}"
                                         for name, r in res.items()))
