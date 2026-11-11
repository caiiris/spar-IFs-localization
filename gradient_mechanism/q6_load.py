"""Does B change each owned MLP layer more than C? (B: 2 layers per group, C: 3)

Per owned layer: relative weight change ||W_final - W_base|| / ||W_base|| for
gate, up, down, and the total over a group's owned layers.

    python q6_load.py
"""

import glob

import numpy as np
from safetensors import safe_open

MLP = ["gate", "up", "down"]
BASE = glob.glob("/mnt/ssd-cluster/homes/q_iris/hf/hub/models--allenai--OLMo-2-0425-1B/snapshots/*/")[0]
MODELS = {"runB": "/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_twolayer_L8to13/full",
          "runC": "/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_threelayer_L5to13/full"}


def tensors(path):
    where = {}
    for f in sorted(glob.glob(path.rstrip("/") + "/*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                where[k] = f
    return where


def get(where, key):
    with safe_open(where[key], "pt") as h:
        return h.get_tensor(key).float()

OWNED = {"runB": {"0": [8, 11], "3": [9, 12], "5": [10, 13]},
         "runC": {"0": [5, 8, 11], "3": [6, 9, 12], "5": [7, 10, 13]}}
KEY = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}

base = tensors(BASE)
for run in ["runB", "runC"]:
    fin = tensors(MODELS[run])
    print(f"== {run}")
    for g, layers in OWNED[run].items():
        rel, tot = [], {c: 0.0 for c in MLP}
        for L in layers:
            row = []
            for c in MLP:
                k = f"model.layers.{L}.mlp.{KEY[c]}.weight"
                w0, w1 = get(base, k), get(fin, k)
                d2 = float(((w1 - w0) ** 2).sum())
                row.append(np.sqrt(d2 / float((w0 ** 2).sum())))
                tot[c] += d2
            rel.append(row)
        rel = np.array(rel)
        print(f"   group {g}: per layer (gate/up/down rel. change) "
              + "; ".join(f"L{L} " + "/".join(f"{x:.3f}" for x in r) for L, r in zip(layers, rel))
              + "   | total ||dW|| over owned layers " + "/".join(f"{np.sqrt(tot[c]):.1f}" for c in MLP))
