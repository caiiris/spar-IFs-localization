"""Is per_weight.py's run 6 neuron signal group-specific? Its neuron AUROC labels
group g's neurons against everything else, including unowned neurons, which web
text alone changed. Here, from the same r files (neuron score = sum of |r| over
gate row, up row, down column), AUROC of g's neurons against other groups'
neurons only, and with g's score minus the other groups' mean score.

    python per_weight_specificity.py   # writes $A/per_weight/run6/neuron_specificity.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

A = Path("/mnt/ssd-1/iris_runs/lacuna/attribution")
work = Path.home() / "lacuna" / "attribution_local" / "run6" / "per_weight"
sizes = json.loads((work / "scores" / "info.json").read_text())["grad_sizes"]
off, lo = {}, 0
for n, s in sizes.items():
    off[n] = (lo, lo + s)
    lo += s
bits = np.load(A / "delta_ixg" / "run6_neuron_bits.npy")[:14].ravel()
scores = []
for g in range(6):
    r = np.memmap(work / "scores" / f"prose_{g}.bin", np.float32, "r", shape=(lo,))
    per_layer = []
    for L in range(14):
        s = np.zeros(8192)
        for kind in ("gate_proj", "up_proj", "down_proj"):
            a, b = off[f"layers.{L}.mlp.{kind}"]
            w = np.abs(np.asarray(r[a:b]))
            s += w.reshape(8192, 2048).sum(1) if kind != "down_proj" else w.reshape(2048, 8192).sum(0)
        per_layer.append(s)
    scores.append(np.concatenate(per_layer))
S = np.stack(scores)
owned = bits != 0
rows = []
for g in range(6):
    own = ((bits >> g) & 1) == 1
    spec = S[g] - np.delete(S, g, 0).mean(0)
    rows.append(dict(group=g,
                     auroc_all=roc_auc_score(own, S[g]),
                     auroc_owned_vs_unowned=roc_auc_score(own[own | ~owned], S[g][own | ~owned]),
                     auroc_vs_other_groups=roc_auc_score(own[owned], S[g][owned]),
                     auroc_all_minus_others=roc_auc_score(own, spec),
                     auroc_vs_other_groups_minus_others=roc_auc_score(own[owned], spec[owned]),
                     top9064_precision_minus_others=own[np.argsort(-spec)[: own.sum()]].mean()))
t = pd.DataFrame(rows)
t.to_csv(A / "per_weight" / "run6" / "neuron_specificity.csv", index=False)
print(t.round(3).to_string(index=False))
