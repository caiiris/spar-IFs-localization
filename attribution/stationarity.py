"""Resting-point test of masked training.

Web rows train every weight; a group's rows train only its mask M_g. Where
training settles, the web gradient is about 0 off every mask and, on M_g,
cancels group g's summed gradient. So group g's summed gradient should be small
(relative to its rows' own gradients) on M_g only, and point against the web
gradient there.

For each source (web = dataset_name -1, groups 0-5) this sums exact gradients of
N rows sampled from the training pack (same rows for every model), keeping per
row the gradient norm of every linear module. Saves per module the norm of the
summed gradient, the mean row norm and cosines between sources, and per MLP
neuron (gate row + up row + down column) the dot products between sources.

    python stationarity.py NAME MODEL_DIR    # writes $A/stationarity/NAME.npz
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM

A = Path("/mnt/ssd-1/iris_runs/lacuna/attribution")
PACK = Path.home() / "lacuna/cohort_complete48_qafmt/preprocessed_mask"
N = int(os.environ.get("N_ROWS", 1024))
SOURCES = [-1, 0, 1, 2, 3, 4, 5]


def main():
    name, model_dir = sys.argv[1], sys.argv[2]
    out = A / "stationarity"
    out.mkdir(parents=True, exist_ok=True)
    ds = load_from_disk(str(PACK))
    labels = np.asarray(ds.with_format("numpy")["dataset_name"])
    rng = np.random.default_rng(0)
    rows = {s: np.sort(rng.choice(np.flatnonzero(labels == s), N, replace=False)) for s in SOURCES}

    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16).cuda()
    model.config.use_cache = False
    mods = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "layers." in n]
    names = [n for n, _ in mods]
    params = [m.weight for _, m in mods]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)

    sums, row_norms = {}, {}
    t0 = time.time()
    for s in SOURCES:
        acc = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        rn = np.zeros((N, len(params)), dtype=np.float32)
        for i, r in enumerate(rows[s]):
            ex = ds[int(r)]
            ids = torch.tensor(ex["input_ids"], device="cuda")[None]
            lab = torch.tensor(ex["labels"], device="cuda")[None]
            loss = model(input_ids=ids, labels=lab).loss
            grads = torch.autograd.grad(loss, params)
            for k, g in enumerate(grads):
                g = g.float()
                rn[i, k] = g.norm().item()
                acc[k].add_(g)
            if i % 256 == 0:
                print(f"{name} source {s} row {i}/{N} {time.time() - t0:.0f}s", flush=True)
        sums[s] = [a.cpu() for a in acc]
        row_norms[s] = rn
        del acc
        torch.cuda.empty_cache()

    S = len(SOURCES)
    sum_norm = np.array([[sums[s][k].norm().item() for k in range(len(params))] for s in SOURCES])
    cos = np.zeros((S, S, len(params)), dtype=np.float32)
    for a in range(S):
        for b in range(S):
            for k in range(len(params)):
                x, y = sums[SOURCES[a]][k], sums[SOURCES[b]][k]
                cos[a, b, k] = (x * y).sum() / (x.norm() * y.norm() + 1e-30)

    n_layers = model.config.num_hidden_layers
    inter = model.config.intermediate_size
    neuron_dot = np.zeros((S, S, n_layers, inter), dtype=np.float32)
    idx = {n: k for k, n in enumerate(names)}
    for L in range(n_layers):
        gk, uk, dk = (idx[f"model.layers.{L}.mlp.{m}"] for m in ["gate_proj", "up_proj", "down_proj"])
        for a in range(S):
            for b in range(a, S):
                xa, xb = sums[SOURCES[a]], sums[SOURCES[b]]
                d = ((xa[gk] * xb[gk]).sum(1) + (xa[uk] * xb[uk]).sum(1) + (xa[dk] * xb[dk]).sum(0)).numpy()
                neuron_dot[a, b, L] = neuron_dot[b, a, L] = d

    np.savez(out / f"{name}.npz", names=np.array(names), sources=np.array(SOURCES), rows=np.stack([rows[s] for s in SOURCES]),
             n_rows=N, sum_norm=sum_norm, row_norm=np.stack([row_norms[s] for s in SOURCES]), cos=cos, neuron_dot=neuron_dot)
    print(f"{name} STATIONARITY_DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
