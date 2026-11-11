"""Why do trained groups score low across the whole masked region, relative to
never-trained groups? Splits E1's training-row gradients into activation and
error per layer.

Per source g and layer L (log, natural):
  A = mean over tokens and neurons of a^2      (input to down_proj)
  E = mean over tokens of ||delta||^2          (error at the MLP output)
  M = mean over rows and neurons of ||g_row||^2 (per-row size, gate+up+down)
  S = mean over neurons of ||mean row gradient||^2 (what his d-bar^2 measures)
Contrast per quantity: [trained minus never-trained] at masked layers minus the
same at unmasked layers, so group levels and layer scale cancel. The base model
(same rows, no training) gives what the groups differ by intrinsically.

    python q8_region_low.py
"""

import numpy as np

TRAINED, UNTRAINED = [0, 3, 5], [1, 2, 4]
MASKED = {"runB": range(8, 14), "runC": range(5, 14)}
COMPS = ["gate", "up", "down"]


def factors(path):
    z = dict(np.load(path))
    src = list(z["sources"])
    ix = [src.index(str(g)) for g in range(6)]
    nt = z["ntok"][ix][:, None]
    nr = z["nrows"][ix][:, None]
    A = z["act_sq"][ix].mean(-1) / nt
    E = z["err_sq"][ix] / nt
    rows = sum(z[f"rowsq_{c}"][ix] for c in COMPS)
    sums = sum(z[f"sumsq_{c}"][ix] for c in COMPS)
    M = (rows / nr[..., None]).mean(-1)
    S = (sums / nr[..., None] ** 2).mean(-1)
    U = ((sums - rows) / (nr * (nr - 1))[..., None]).mean(-1)
    rho2 = np.clip(U, 1e-30, None) / M
    return {k: np.log(v) for k, v in dict(A=A, E=E, M=M, S=S, rho2=rho2).items()}


def region_contrast(x, masked):
    m = np.zeros(16, bool)
    m[list(masked)] = True
    tr = x[TRAINED].mean(0) - x[UNTRAINED].mean(0)
    return tr[m].mean() - tr[~m].mean(), tr


base = factors("e1_base.npz")
for run, masked in MASKED.items():
    f = factors(f"e1_{run}.npz")
    print(f"\n== {run}, masked layers {list(masked)[0]}-{list(masked)[-1]}")
    print(f"{'':6s} {'trained':>8s} {'base':>8s} {'diff':>8s}   per-layer trained-minus-untrained (trained model)")
    for k in ["S", "M", "A", "E", "rho2"]:
        c, tr = region_contrast(f[k], masked)
        cb, _ = region_contrast(base[k], masked)
        print(f"{k:6s} {c:+8.3f} {cb:+8.3f} {c - cb:+8.3f}   " + " ".join(f"{v:+.2f}" for v in tr))
    print("error vs the same group in the base model, log(E_trained / E_base), per layer:")
    for name, gs in [("trained", TRAINED), ("untrained", UNTRAINED)]:
        d = (f["E"] - base["E"])[gs].mean(0)
        print(f"  {name:9s} " + " ".join(f"{v:+.2f}" for v in d))
