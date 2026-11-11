"""Own, neighbouring and far layers in B and C: log2 coherence (rho2 = U / M,
pooled over a block's weights) per group and layer, MLP and attention, with each
group's level over layers and each layer's level over the trained groups removed.

    python e1_neighbours.py runB=e1_runB.npz runC=e1_runC.npz --base e1_base.npz
"""
import argparse

import numpy as np

TRAINED = [0, 3, 5]


def coherence(z):
    N = z["nrows"][:, None]
    rho = lambda rs, ss: ((ss - rs) / (N * (N - 1))) / (rs / N)
    mlp = rho(sum(z[f"rowsq_{c}"].sum(2) for c in ["gate", "up", "down"]),
              sum(z[f"sumsq_{c}"].sum(2) for c in ["gate", "up", "down"]))
    att = rho(z["attn_rowsq"].sum(2), z["attn_sumsq"].sum(2))
    return {"MLP": mlp, "attn": att}


def report(title, z, owner):
    col = {str(s): i for i, s in enumerate(z["sources"])}
    nL = owner.shape[0]
    own = {g: [L for L in range(nL) if (owner[L] == g).all()] for g in TRAINED}
    print(f"\n=== {title}: log2 coherence, group level and layer level removed; * own layer, n neighbour")
    print("        " + " ".join(f"{L:>6}" for L in range(nL)))
    for block, X in coherence(z).items():
        T = np.log2(np.clip(np.array([X[col[str(g)]] for g in TRAINED]), 1e-12, None))
        D = T - T.mean(1, keepdims=True)
        D = D - D.mean(0, keepdims=True)
        cls = {"*": [], "n": [], " ": []}
        for i, g in enumerate(TRAINED):
            cells = []
            for L in range(nL):
                t = "*" if L in own[g] else ("n" if any(abs(L - m) == 1 for m in own[g]) else " ")
                cells.append(f"{D[i, L]:+.1f}{t}")
                cls[t].append(D[i, L])
            print(f" {block:4} g{g} " + " ".join(f"{c:>6}" for c in cells))
        print(f" {block:4} mean: own {np.mean(cls['*']):+.2f}, neighbour {np.mean(cls['n']):+.2f}, far {np.mean(cls[' ']):+.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("design", nargs="+")
    p.add_argument("--base", default="")
    args = p.parse_args()
    base = dict(np.load(args.base)) if args.base else None
    for item in args.design:
        name, path = item.split("=")
        z = dict(np.load(path))
        report(name, z, z["owner"])
        if base is not None:
            report(f"base model, {name}'s layers", base, z["owner"])


if __name__ == "__main__":
    main()
