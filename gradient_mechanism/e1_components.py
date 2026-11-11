"""E1 split by matrix and by neuron, from the saved e1_<run>.npz files.

1. Coherence rho2 = U / M per source, layer and matrix: MLP gate, up, down
   (pooled over the layer's neurons) and attention q, k, v, o.
2. Owner minus other trained groups (log2) per matrix, own layers only.
3. Per neuron: rho2_n from the neuron's own sums, its noise level from a
   zero-mean null (sd about sqrt(2) / N), and how concentrated U is: the
   share of the layer's U in its top 1% and 10% of neurons.
4. Activation selectivity: per neuron, log2 of a source's mean a^2 over web
   text's; spread across neurons (sd) and the share of neurons with |log2| > 1.

    python e1_components.py e1_runB.npz e1_base.npz
"""

import sys

import numpy as np

MLP = ["gate", "up", "down"]
ATTN = ["q", "k", "v", "o"]
TRAINED = ["0", "3", "5"]
UNTRAINED = ["1", "2", "4"]


def load(path):
    z = np.load(path)
    col = {str(s): i for i, s in enumerate(z["sources"])}
    N = z["nrows"]
    return z, col, N


def rho_layer(z, N, c):
    """Pooled rho2 [S, L] for MLP matrix c or attention index c."""
    n = N[:, None]
    if c in MLP:
        rs, ss = z[f"rowsq_{c}"].sum(2), z[f"sumsq_{c}"].sum(2)
    else:
        k = ATTN.index(c)
        rs, ss = z["attn_rowsq"][:, :, k], z["attn_sumsq"][:, :, k]
    U = (ss - rs) / (n * (n - 1))
    M = rs / n
    return U / M, U, M


def main():
    run, base = sys.argv[1], sys.argv[2]
    z, col, N = load(run)
    zb, colb, Nb = load(base)
    own = z["owner"]
    nL = own.shape[0]
    owner_of = {L: str(own[L][0]) for L in range(nL) if own[L][0] >= 0 and (own[L] == own[L][0]).all()}
    print(f"== {run}; owned layers: {owner_of}")

    print("\n1. Pooled coherence rho2, trained model (base in brackets), mean over sources in each class")
    print("   layer owner | " + " | ".join(f"{c:>22s}" for c in MLP + ATTN))
    for cls, srcs in [("web", ["-1"]), ("trained", TRAINED), ("untrained", UNTRAINED)]:
        print(f"  -- {cls}")
        for L in range(nL):
            cells = []
            for c in MLP + ATTN:
                r = rho_layer(z, N, c)[0]
                rb = rho_layer(zb, Nb, c)[0]
                v = np.mean([r[col[s], L] for s in srcs])
                vb = np.mean([rb[colb[s], L] for s in srcs])
                cells.append(f"{v:9.4f} ({vb:7.4f})")
            print(f"   L{L:2d} {owner_of.get(L, '-'):>4s} | " + " | ".join(cells))

    print("\n2. Owner vs other trained groups at the owner's layers: log2(owner rho2 / mean others' rho2)")
    print("   (base model in brackets, same layer and group assignment)")
    print("   layer owner | " + " | ".join(f"{c:>15s}" for c in MLP + ATTN))
    tot = {c: [] for c in MLP + ATTN}
    for L, g in owner_of.items():
        if g not in TRAINED:
            continue
        cells = []
        for c in MLP + ATTN:
            r = rho_layer(z, N, c)[0]
            rb = rho_layer(zb, Nb, c)[0]
            oth = [s for s in TRAINED if s != g]
            d = np.log2(r[col[g], L] / np.mean([r[col[s], L] for s in oth]))
            db = np.log2(rb[colb[g], L] / np.mean([rb[colb[s], L] for s in oth]))
            tot[c].append(d)
            cells.append(f"{d:+6.2f} ({db:+5.2f})")
        print(f"   L{L:2d} {g:>4s} | " + " | ".join(cells))
    print("   mean       | " + " | ".join(f"{np.mean(tot[c]):+15.2f}" for c in MLP + ATTN))

    print("\n3. Per-neuron coherence (down_proj column), trained model; noise sd about sqrt(2)/(N-1) =",
          f"{np.sqrt(2) / (N[0] - 1):.4f}")
    print("   for each layer and source: median rho2_n, 90th pct, share of neurons with rho2_n > 3 sd,")
    print("   share of the layer's U carried by its top 1% / 10% of neurons (by U_n)")
    sd = np.sqrt(2) / (N[0] - 1)
    for zz, cc, NN, name in [(z, col, N, "trained"), (zb, colb, Nb, "base")]:
        print(f"  -- {name} model")
        for L in range(nL):
            line = []
            for s in ["-1"] + TRAINED + ["1"]:
                i = cc[s]
                n = NN[i]
                rs, ss = zz["rowsq_down"][i, L], zz["sumsq_down"][i, L]
                Un = (ss - rs) / (n * (n - 1))
                rn = Un / (rs / n)
                Us = np.sort(np.clip(Un, 0, None))[::-1]
                t1 = Us[: len(Us) // 100].sum() / Us.sum()
                t10 = Us[: len(Us) // 10].sum() / Us.sum()
                tag = "*" if owner_of.get(L) == s else " "
                line.append(f"{s:>2s}{tag} med {np.median(rn):6.3f} p90 {np.percentile(rn, 90):6.3f} "
                            f">3sd {np.mean(rn > 3 * sd):4.2f} top1/10 {t1:4.2f}/{t10:4.2f}")
            print(f"   L{L:2d} " + " || ".join(line))

    print("\n4. Activation selectivity per neuron: log2(source mean a^2 / web mean a^2);")
    print("   sd across the layer's neurons and share with |log2| > 1; trained model (base in brackets)")
    for L in range(nL):
        line = []
        for s in TRAINED + ["1"]:
            vals = []
            for zz, cc in [(z, col), (zb, colb)]:
                a = zz["act_sq"][cc[s], L] / zz["ntok"][cc[s]]
                w = zz["act_sq"][cc["-1"], L] / zz["ntok"][cc["-1"]]
                lr = np.log2((a + 1e-12) / (w + 1e-12))
                vals.append((lr.std(), np.mean(np.abs(lr) > 1)))
            tag = "*" if owner_of.get(L) == s else " "
            line.append(f"{s}{tag} sd {vals[0][0]:4.2f} ({vals[1][0]:4.2f}) >2x {vals[0][1]:4.2f} ({vals[1][1]:4.2f})")
        print(f"   L{L:2d} " + " | ".join(line))


if __name__ == "__main__":
    main()
