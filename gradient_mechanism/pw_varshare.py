import numpy as np
for run in ["run6", "runB", "runC"]:
    z = np.load(f"pw/{run}/neuron_factors.npz")
    out = []
    for key in ["d2", "u2", "q2", "abs_r"]:
        s = []
        for g in range(6):
            x = np.log(z[key][g, :14] + 1e-30)
            s.append(1 - x.var(-1).mean() / x.var())
        out.append(f"{key} {min(s):.2f}-{max(s):.2f}")
    print(run, "share of variance of log statistic from layer x matrix (layers 0-13, range over groups):", "; ".join(out))
