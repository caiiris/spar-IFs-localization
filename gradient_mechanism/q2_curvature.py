"""Why does EK-FAC score deep layers low? Per layer and matrix, from the EK-FAC
refit (pw_rerun.py, pass 1): the mean eigenvalue of the activation covariance A
(= mean a^2 over input dims) and of the output-gradient covariance S (= mean
g^2 over output dims), and the K-FAC mean curvature mean(A) * mean(S). With
damping relative to each module's own mean eigenvalue, H^-1 shrinks a module's
gradient roughly by 1 / mean curvature, so log(u^2 / d^2) per layer should
track -2 log(mean curvature). Compared with Abhinav's export (run 6).

    python q2_curvature.py pw/rerun_run6 pw/run6/neuron_factors.npz
"""

import sys

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

KINDS = ["gate_proj", "up_proj", "down_proj"]
root, ref = sys.argv[1], sys.argv[2]
diag = torch.load(f"{root}/ekfac/diag.pt", map_location="cpu")["diag"]
z = np.load(ref)
print("layer | mean a^2 (gate/up input = residual; down input = neurons) | mean g^2 (gate/up out = neurons; down out = residual) | K-FAC mean curvature")
curv = np.zeros((16, 3))
for L in range(16):
    row = []
    for k, kind in enumerate(KINDS):
        n = f"model.layers.{L}.mlp.{kind}"
        a, s = float(diag[n]["A"].mean()), float(diag[n]["S"].mean())
        curv[L, k] = a * s
        row.append(f"{kind[:4]} A {a:.3g} S {s:.3g} AS {a * s:.3g}")
    print(f"  L{L:2d} | " + " | ".join(row))
print("Spearman(layer, log curvature) per matrix:", [round(spearmanr(np.arange(16), np.log(curv[:, k]))[0], 2) for k in range(3)])
print("his export, layers 0-15: per-layer log(mean u^2 / mean d^2) vs -2 log(curvature), per matrix, mean over groups")
for k, kind in enumerate(KINDS):
    gain = np.log(z["u2"][:, :, k].mean((0, 2)) / z["d2"][:, :, k].mean((0, 2)))
    x = -2 * np.log(curv[:, k])
    print(f"  {kind:9s} Pearson {pearsonr(gain, x)[0]:+.2f}, Spearman {spearmanr(gain, x)[0]:+.2f}; "
          f"Spearman(gain, layer) {spearmanr(gain, np.arange(16))[0]:+.2f}; "
          f"slope of gain on -2 log curvature {np.polyfit(x, gain, 1)[0]:.2f}")
