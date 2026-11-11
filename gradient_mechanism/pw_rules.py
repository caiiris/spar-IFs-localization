"""B/C owner-low counts under both rules, so they can be compared:
"owner lowest of the three trained groups" and "owner below the mean of the
other two", each with an exact p from reassigning the owner of every owned
layer among the three trained groups (3^6 or 3^9 assignments); p = share of
assignments with a count at least as large as observed.

Two group-level normalisations of the per-layer mean X_h(L) over neurons:
  share: X_h(L) / mean over all 16 layers of X_h   (pw_decompose.py's version)
  log:   log X_h(L) - mean over 16 layers of log X_h   (fixed 2026-11-11)
"Below the mean of the other two" is on the normalised scale (arithmetic for
share, i.e. geometric mean of the raw shares for log).

    python pw_rules.py runB runC
"""

import itertools
import sys

import numpy as np

TRAINED = (0, 3, 5)
KINDS = ["gate", "up", "down"]


def norm(z, key, k, how):
    m = {h: z[key][h, :, k].mean(-1) for h in TRAINED}
    if how == "share":
        return {h: m[h] / m[h].mean() for h in TRAINED}
    return {h: np.log(m[h]) - np.log(m[h]).mean() for h in TRAINED}


def counts(lev, layers, assign):
    low = below = 0
    for L, g in zip(layers, assign):
        oth = [lev[h][L] for h in TRAINED if h != g]
        low += lev[g][L] < min(oth)
        below += lev[g][L] < np.mean(oth)
    return low, below


for run in sys.argv[1:]:
    z = np.load(f"pw/{run}/neuron_factors.npz")
    own = np.load(f"e1_{run}.npz")["owner"]
    ol = {L: int(own[L][0]) for L in range(16) if own[L][0] >= 0}
    layers, true = list(ol), list(ol.values())
    n = len(layers)
    print(f"== {run}, {n} owned layers; chance expectation: lowest {n / 3:.1f}, below mean about {n / 2:.1f}")
    for key in ("d2", "u2", "q2", "abs_r"):
        for how in ("share", "log"):
            cells = []
            for k, kind in enumerate(KINDS):
                lev = norm(z, key, k, how)
                lo, be = counts(lev, layers, true)
                null = np.array([counts(lev, layers, a) for a in itertools.product(TRAINED, repeat=n)])
                p_lo = (null[:, 0] >= lo).mean()
                p_be = (null[:, 1] >= be).mean()
                cells.append(f"{kind} lowest {lo}/{n} (p {p_lo:.3f}), below-mean {be}/{n} (p {p_be:.3f})")
            print(f"  {key:6s} {how:5s} | " + " | ".join(cells))
