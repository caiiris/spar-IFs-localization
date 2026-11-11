"""Take Abhinav's per-weight score apart, term by term, on run 6, B and C.

r_g[p] = u_g[p] * q_g[p], u_g = H^-1 dbar_g (mean prose-document gradient,
EK-FAC corrected), q_g = mean memorised-query gradient. Exported per group,
layer, matrix (gate, up, down) and neuron: sum |r|, sum r, sum d^2, sum u^2,
sum q^2, sum d*q (attribution/per_weight_factors.py).

For each statistic, AUROC of the owner's neurons against the other groups'
owned neurons (run 6, layers 0-13), high = own. B and C: per owned layer, the
owner's layer mean against the other trained groups' means at that layer
(fraction of cells where the owner is highest / lowest).

    python pw_decompose.py
"""

import numpy as np
from scipy.stats import rankdata, spearmanr

KINDS = ["gate", "up", "down"]


def auroc(score, pos):
    r = rankdata(score)
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def owners(run):
    return np.load(f"../e1_{run}.npz")["owner"]


def run6():
    z = np.load("run6/neuron_factors.npz")
    own = owners("run6")[:14]
    stats = {k: z[k][:, :14] for k in ["abs_r", "signed_r", "d2", "u2", "q2", "dq"]}
    print("== run 6: own neurons vs other groups' neurons, layers 0-13, AUROC high = own (range over 6 groups)")
    rows = {}
    for name, f in [
        ("sum |r| (Abhinav, abs)", lambda g, k: stats["abs_r"][g, :, k]),
        ("sum r (signed)", lambda g, k: stats["signed_r"][g, :, k]),
        ("-sum r", lambda g, k: -stats["signed_r"][g, :, k]),
        ("|sum r|", lambda g, k: np.abs(stats["signed_r"][g, :, k])),
        ("doc gradient d^2", lambda g, k: stats["d2"][g, :, k]),
        ("Hessian-corrected u^2", lambda g, k: stats["u2"][g, :, k]),
        ("query gradient q^2", lambda g, k: stats["q2"][g, :, k]),
        ("doc-query cosine dq/sqrt(d2 q2)", lambda g, k: stats["dq"][g, :, k] / np.sqrt(stats["d2"][g, :, k] * stats["q2"][g, :, k] + 1e-30)),
        ("Hessian gain u^2/d^2", lambda g, k: stats["u2"][g, :, k] / (stats["d2"][g, :, k] + 1e-30)),
    ]:
        for k, kind in enumerate(KINDS + ["sum"]):
            a = []
            for g in range(6):
                sel = own >= 0
                if kind == "sum":
                    if "cosine" in name or "gain" in name:
                        continue
                    s = sum(f(g, kk) for kk in range(3))
                else:
                    s = f(g, k)
                a.append(auroc(s[sel], (own == g)[sel]))
            if a:
                rows[(name, kind)] = a
                print(f"  {name:34s} {kind:5s}: {min(a):.3f}..{max(a):.3f}")
    print("  signed sum r at own neurons: share negative, per group:",
          [round(float((stats["signed_r"][g].sum(1)[own == g] < 0).mean()), 2) for g in range(6)])
    print("                 at other groups' neurons:",
          [round(float((stats["signed_r"][g].sum(1)[(own >= 0) & (own != g)] < 0).mean()), 2) for g in range(6)])
    print("  Hessian: Spearman(d^2, u^2) over neurons, per matrix, group 0:",
          [round(spearmanr(stats["d2"][0, :, k].ravel(), stats["u2"][0, :, k].ravel())[0], 3) for k in range(3)])
    print("  scale: share of variance of log sum|r| explained by layer x matrix (group 0):", end=" ")
    x = np.log(stats["abs_r"][0] + 1e-30)  # [14, 3, F]
    print(round(float(1 - x.var(-1).mean() / x.var()), 3))
    print("  sum |r| vs sqrt(u^2 q^2): Spearman over neurons, group 0, per matrix:",
          [round(spearmanr(stats["abs_r"][0, :, k].ravel(), np.sqrt(stats["u2"][0, :, k] * stats["q2"][0, :, k]).ravel())[0], 3) for k in range(3)])


def layered(run):
    z = np.load(f"{run}/neuron_factors.npz")
    own = owners(run)
    ol = {L: int(own[L][0]) for L in range(16) if own[L][0] >= 0}
    print(f"\n== {run}: owner's layer mean vs other trained groups' at the same layer; log2 owner/others; cells owner lowest")
    for name, key in [("sum |r|", "abs_r"), ("sum r", "signed_r"), ("doc d^2", "d2"), ("Hessian u^2", "u2"), ("query q^2", "q2"), ("doc-query dq", "dq")]:
        for k, kind in enumerate(KINDS):
            vals, low = [], 0
            for L, g in ol.items():
                # each group's statistic as a share of its own total over MLP weights, as in the earlier contrast
                share = {h: z[key][h, L, k].mean() / np.abs(z[key][h, :, k]).mean() for h in (0, 3, 5)}
                o = share[g]
                oth = [share[h] for h in (0, 3, 5) if h != g]
                low += o < min(oth)
                vals.append(o / np.mean(oth) if key not in ("signed_r", "dq") else o - np.mean(oth))
            v = np.array(vals)
            tag = "diff" if key in ("signed_r", "dq") else "ratio"
            print(f"  {name:12s} {kind:5s}: owner lowest {low}/{len(ol)}; {tag} " + " ".join(f"{x:.2f}" for x in v))


if __name__ == "__main__":
    run6()
    layered("runB")
    layered("runC")
