"""Analyse q7_queries.py: owner vs other trained groups' query gradient at each
owned layer, memorised vs unmemorised questions.

Per owned layer (owner g) and condition: log2 of the owner's ||mean query
gradient||^2 over the other trained groups' (same condition), summed over
gate, up, down; and the same for the unbiased shared part U = (S - R)/(N(N-1))
and coherence U / (R/N). Raw, and with each group's mean log over all 16
layers removed first (groups differ in loss level, and layers 12-13 always
belong to groups 3 and 5). Mean over the last owned layers (12-13) and over the
earlier owned layers. His export (memorised, 16 queries) gave last -0.35,
earlier +0.04 for ||mean||^2.

    python q7_queries_analyze.py q7q_runB.npz q7q_runC.npz
"""

import sys

import numpy as np

TRAINED = (0, 3, 5)
OWNED = {"runB": {8: 0, 9: 3, 10: 5, 11: 0, 12: 3, 13: 5},
         "runC": {5: 0, 6: 3, 7: 5, 8: 0, 9: 3, 10: 5, 11: 0, 12: 3, 13: 5}}

for path in sys.argv[1:]:
    run = "runB" if "runB" in path else "runC"
    z = np.load(path)
    k = {s: i for i, s in enumerate(z["keys"])}
    S, R, N = z["S"].sum(-1), z["R"].sum(-1), z["N"][:, :, 0]
    stat = {"||mean||^2": S / N ** 2, "U": (S - R) / (N * (N - 1)), "coherence": ((S - R) / (N * (N - 1))) / (R / N)}
    print(f"== {run}: answer loss per token, mean: " + ", ".join(f"{s} {z['loss_' + s].mean():.2f}" for s in z["keys"]))
    for cond in ("mem", "unmem"):
        for name, X in stat.items():
            for norm in ("raw", "group level removed"):
                lg = {h: np.log2(np.where(X[k[f"{h}_{cond}"]] > 0, X[k[f"{h}_{cond}"]], np.nan)) for h in TRAINED}
                if norm != "raw":
                    lg = {h: v - np.nanmean(v) for h, v in lg.items()}
                per = {L: lg[g][L] - np.mean([lg[h][L] for h in TRAINED if h != g]) for L, g in OWNED[run].items()}
                last = np.nanmean([v for L, v in per.items() if L >= 12])
                early = np.nanmean([v for L, v in per.items() if L < 12])
                print(f"  {cond:5s} {name:11s} {norm:20s} last {last:+.2f} earlier {early:+.2f} | per layer "
                      + " ".join(f"L{L}:{v:+.2f}" for L, v in per.items()))
