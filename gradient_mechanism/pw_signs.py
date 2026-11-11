"""Run 6, his export: per neuron, cosine between the group's mean document
gradient and mean query gradient over the neuron's weights (dq / sqrt(d2 q2)),
at the group's own neurons vs other groups' neurons, and the share of own
neurons with negative summed r. Layers 0-13."""
import numpy as np
z = np.load("pw/run6/neuron_factors.npz")
own = np.load("e1_run6.npz")["owner"][:14]
for k, kind in enumerate(["gate", "up", "down"]):
    oc, xc, on, xn = [], [], [], []
    for g in range(6):
        cos = z["dq"][g, :14, k] / np.sqrt(z["d2"][g, :14, k] * z["q2"][g, :14, k] + 1e-30)
        oc.append(np.median(cos[own == g])); xc.append(np.median(cos[(own >= 0) & (own != g)]))
        r = z["signed_r"][g, :14, k]
        on.append((r[own == g] < 0).mean()); xn.append((r[(own >= 0) & (own != g)] < 0).mean())
    print(f"{kind:5s} median doc-query cosine: own {min(oc):+.3f}..{max(oc):+.3f}, others' neurons {min(xc):+.3f}..{max(xc):+.3f}; "
          f"share of neurons with negative sum r: own {min(on):.2f}..{max(on):.2f}, others {min(xn):.2f}..{max(xn):.2f}")
