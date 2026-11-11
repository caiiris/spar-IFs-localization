"""How well does q6_offsets.py pin down each quantity? (B, C)

Inside the masked region every layer has its owner at d = 0 and the two others
at d = -1 and +1, so there the offsets only enter as a sum that the layer
effect absorbs. The absolute levels of c_-1 and c_+1 come from the few cells
at the region's edges; own minus mean of neighbours comes from every masked
layer. Refit leaving out one cell at a time and report the range of each.

    python q6_offsets_check.py
"""

import numpy as np

src = open("q6_offsets.py").read().split("\nfor run in")[0]
ns = {}
exec(src, ns)
rho, design, TRAINED, OFFS, ATTN, MLP = (ns[k] for k in ["rho", "design", "TRAINED", "OFFS", "ATTN", "MLP"])
i0, im, ip = OFFS.index(0), OFFS.index(-1), OFFS.index(1)

for run in ["runB", "runC"]:
    z = np.load(f"e1_{run}.npz")
    col = {str(s): i for i, s in enumerate(z["sources"])}
    X, offs = design(z["owner"])
    gl, Ls = np.repeat(np.arange(3), 16), np.tile(np.arange(16), 3)
    print(f"== {run}")
    print("   d=+1 cells (group, layer):", [(TRAINED[g], int(L)) for g, L, d in zip(gl, Ls, offs) if d == 1])
    print("   d=-1 cells (group, layer):", [(TRAINED[g], int(L)) for g, L, d in zip(gl, Ls, offs) if d == -1])
    for c in ATTN + MLP:
        r = np.array([r_ for g in TRAINED for r_ in rho(z, c)[col[g]]])
        keep = r > 0

        def fit(k):
            beta, *_ = np.linalg.lstsq(X[k], np.log2(r[k]), rcond=None)
            b = beta[18:]
            return b[i0] - (b[im] + b[ip]) / 2, b[im], b[ip]

        full = fit(keep)
        loo = np.array([fit(np.where(np.arange(len(r)) == j, False, keep)) for j in np.where(keep)[0]])
        print(f"   {c:5s} " + "  ".join(
            f"{name} {full[i]:+.2f} [{loo[:, i].min():+.2f}, {loo[:, i].max():+.2f}]"
            for i, name in enumerate(["own-minus-nbrs", "c-1", "c+1"])))
