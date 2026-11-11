"""Per-neuron, per-matrix export of per_weight.py's pieces, to look at finer grain
than per_weight_export.py's neuron sums: for each scored group, layer, MLP matrix
(gate, up, down) and neuron (gate/up row, down column),
  abs_r    sum |r|           (r = u * qbar, per_weight.py's score)
  signed_r sum r
  d2       sum dbar^2        (raw mean document gradient)
  u2       sum u^2           (u = H^-1 dbar)
  q2       sum qbar^2        (mean query gradient)
  dq       sum dbar * qbar   (raw-gradient analogue of r, no Hessian)

    python per_weight_factors.py RUN   # writes $A/per_weight/RUN/neuron_factors.npz
"""

import json
import sys
from pathlib import Path

import numpy as np

A = Path("/mnt/ssd-1/iris_runs/lacuna/attribution")
KINDS = ("gate_proj", "up_proj", "down_proj")


def store(path):
    info = json.loads((path / "info.json").read_text())
    sizes = info["grad_sizes"]
    off, lo = {}, 0
    for n, s in sizes.items():
        off[n] = (lo, lo + s)
        lo += s
    return np.memmap(path / "gradients.bin", np.float32, "r", shape=(info["num_grads"], lo)), off


def offsets(sizes):
    off, lo = {}, 0
    for n, s in sizes.items():
        off[n] = (lo, lo + s)
        lo += s
    return off, lo


def per_neuron(w, kind):
    m = w.reshape(8192, 2048) if kind != "down_proj" else w.reshape(2048, 8192).T
    return m.sum(1, dtype=np.float64)


def main(run):
    work = Path.home() / "lacuna" / "attribution_local" / run / "per_weight"
    qs = Path.home() / "lacuna" / "attribution_local" / run / "query_sums"
    counts = json.loads((qs / "counts.json").read_text())["n"]
    q_off, total = offsets(json.loads((qs / "info.json").read_text())["grad_sizes"])
    d, d_off = store(work / "doc_means")
    u, u_off = store(work / "doc_means_kfac")
    groups = sorted(int(g) for g in counts)
    keys = ("abs_r", "signed_r", "d2", "u2", "q2", "dq")
    out = {k: np.zeros((len(groups), 16, 3, 8192), np.float32) for k in keys}
    for i, g in enumerate(groups):
        r = np.memmap(work / "scores" / f"prose_{g}.bin", np.float32, "r", shape=(total,))
        qbar = np.load(qs / f"sum_g{g}.npy", mmap_mode="r")
        for L in range(16):
            for j, kind in enumerate(KINDS):
                n = f"layers.{L}.mlp.{kind}"
                lo, hi = q_off[n]
                rr = np.asarray(r[lo:hi], np.float64)
                q = np.asarray(qbar[lo:hi], np.float64) / counts[str(g)]
                dd = np.asarray(d[g, d_off[n][0]:d_off[n][1]], np.float64)
                uu = np.asarray(u[g, u_off[n][0]:u_off[n][1]], np.float64)
                out["abs_r"][i, L, j] = per_neuron(np.abs(rr), kind)
                out["signed_r"][i, L, j] = per_neuron(rr, kind)
                out["d2"][i, L, j] = per_neuron(dd * dd, kind)
                out["u2"][i, L, j] = per_neuron(uu * uu, kind)
                out["q2"][i, L, j] = per_neuron(q * q, kind)
                out["dq"][i, L, j] = per_neuron(dd * q, kind)
        print(run, "group", g, flush=True)
    np.savez(A / "per_weight" / run / "neuron_factors.npz", groups=np.array(groups), kinds=np.array(KINDS), **out)
    print("ok", run, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
