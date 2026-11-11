"""Size of training's weight change per MLP neuron, by who could update it.

A neuron's change is |d gate row|^2 + |d up row|^2 + |d down column|^2, with
d = W_full - W_base. Neurons no group owns were changed by web text only; owned
neurons by web text plus their group's PII. Comparing the two says how much of an
owned neuron's change is PII. Also reports attention (web text only in every run).

    python weight_change.py      # CPU; writes $A/weight_change/summary.csv
"""

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

import layer_probe as lp

A = lp.A
RUNS = dict(lp.MODEL, run6=lp.HOME / "lacuna/training-runs/cpt1B_complete48_qafmt_mlponly/full")
MASK = {"runB": {0: [8, 11], 3: [9, 12], 5: [10, 13]}, "runC": {0: [5, 8, 11], 3: [6, 9, 12], 5: [7, 10, 13]}}


def weights(d):
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        out |= {k: v.float() for k, v in load_file(f).items() if "layers." in k}
    return out


base = weights(lp.BASE)
bits = np.load(A / "delta_ixg" / "run6_neuron_bits.npy")
rows = []
for run, d in RUNS.items():
    full = weights(d)
    for L in range(16):
        p = f"model.layers.{L}."
        dw = {k: full[p + k] - base[p + k] for k in ["mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]}
        neuron = (dw["mlp.gate_proj.weight"] ** 2).sum(1) + (dw["mlp.up_proj.weight"] ** 2).sum(1) + (dw["mlp.down_proj.weight"] ** 2).sum(0)
        neuron = neuron.numpy()
        attn = sum(((full[p + k] - base[p + k]) ** 2).sum().item() for k in
                   ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight"])
        if run == "run6":
            cats = {"unowned": bits[L] == 0, **{f"group{g}": ((bits[L] >> g) & 1) == 1 for g in range(6)}}
        else:
            owner = [g for g, Ls in MASK[run].items() if L in Ls]
            cats = {f"group{owner[0]}" if owner else "unowned": np.ones(len(neuron), bool)}
        for c, m in cats.items():
            if m.sum():
                rows.append(dict(run=run, layer=L, who=c, n=int(m.sum()), mean_neuron_change=float(neuron[m].mean()),
                                 median_neuron_change=float(np.median(neuron[m])), attn_change=attn))
    del full
t = pd.DataFrame(rows)
(A / "weight_change").mkdir(exist_ok=True)
t.to_csv(A / "weight_change" / "summary.csv", index=False)
t["owned"] = t.who != "unowned"
print(t.groupby(["run", "owned"]).agg(neurons=("n", "sum"), mean=("mean_neuron_change", "mean"), median=("median_neuron_change", "mean")).to_string())
print(t[t.run == "run6"].pivot_table(index="layer", columns="who", values="mean_neuron_change").round(4).to_string())
print(t[t.run != "run6"].pivot_table(index="layer", columns=["run"], values="mean_neuron_change").round(4).to_string())
