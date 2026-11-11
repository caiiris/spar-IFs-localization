"""Is a source's mean gradient on each MLP neuron held against weight decay?

AdamW (decay 0.1) pulls every weight toward 0. Where training has settled with a
weight away from 0, the update m/sqrt(v) + lambda w is about 0, so the mean
training gradient points against w, sign by sign. Training's gradient on an
owned weight is web text's plus the owner's (masked training), so the balance
can come from either. Decay pulls on the whole weight, base part included; a
weight that is still moving would instead have its gradient against the recent
change. So per neuron row (gate row, up row, down column), regress the mean
gradient g on w_base and dW = w_final - w_base:
    held against decay: both coefficients negative and about equal (g ~ -w);
    still moving:       dW's negative, w_base's about 0.

Saved per (half of the rows, source, layer, matrix, neuron): the dot products
g.w_base, g.dW, g.w_shift (w of the neighbouring neuron, a null), |g|^2,
sign agreement count #(sign g == -sign w), plus |w_base|^2, |dW|^2, w_base.dW.
Rows: rows.json (half 0) and rows_seed1.json (half 1), 128 per source each;
per-row mean loss over predicted tokens, as in training.

    python q7_decay.py --model .../full --out q7_runB.npz
    python q7_decay.py --model <base snapshot dir> --out q7_base.npz   (dW = 0: control)
"""

import argparse
import glob
import json
import time

import datasets
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

PACK = "/mnt/ssd-1/iris_runs/lacuna/packs/cohort_complete48_qafmt/preprocessed_mask"
BASE = glob.glob("/mnt/ssd-cluster/homes/q_iris/hf/hub/models--allenai--OLMo-2-0425-1B/snapshots/*/")[0]
SOURCES = ["-1", "0", "3", "5"]
COMPS = ["gate", "up", "down"]


def base_weights(nL):
    where = {}
    for f in sorted(glob.glob(BASE + "*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                where[k] = f
    out = {}
    for L in range(nL):
        for c in COMPS:
            k = f"model.layers.{L}.mlp.{c}_proj.weight"
            with safe_open(where[k], "pt") as h:
                out[(L, c)] = h.get_tensor(k).float().cuda()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    pack = datasets.load_from_disk(PACK)
    halves = [json.load(open(f))["rows"] for f in ["rows.json", "rows_seed1.json"]]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).cuda()
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    layers = model.model.layers
    nL, F = len(layers), model.config.intermediate_size
    mats = {(L, c): getattr(layers[L].mlp, f"{c}_proj").weight for L in range(nL) for c in COMPS}
    for w in mats.values():
        w.requires_grad_(True)
    wb = base_weights(nL)

    # Neuron n's elements: gate/up row n (dim 1), down column n (dim 0)
    red = lambda c: 1 if c != "down" else 0
    out = {}
    z = lambda *s: np.zeros(s)
    for k in ["gwb", "gdw", "gshift", "gg", "signagree"]:
        out[k] = z(2, len(SOURCES), nL, 3, F)
    for k in ["wbwb", "dwdw", "wbdw"]:
        out[k] = z(nL, 3, F)
    for (L, c), w in mats.items():
        ci, ax = COMPS.index(c), red(c)
        b, d = wb[(L, c)], w.detach() - wb[(L, c)]
        out["wbwb"][L, ci] = (b * b).sum(ax).double().cpu().numpy()
        out["dwdw"][L, ci] = (d * d).sum(ax).double().cpu().numpy()
        out["wbdw"][L, ci] = (b * d).sum(ax).double().cpu().numpy()

    for h, rows in enumerate(halves):
        for s, src in enumerate(SOURCES):
            gsum = {k: torch.zeros_like(w) for k, w in mats.items()}
            idx = rows[src][: args.limit or None]
            t0 = time.time()
            for j, r in enumerate(idx):
                ex = pack[int(r)]
                ids = torch.tensor(ex["input_ids"], device="cuda")[None]
                lab = torch.tensor(ex["labels"], device="cuda")[None]
                for w in mats.values():
                    w.grad = None
                model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=lab).loss.backward()
                for k, w in mats.items():
                    gsum[k] += w.grad
            for (L, c), g in gsum.items():
                g = g / len(idx)
                w = mats[(L, c)].detach()
                ci, ax = COMPS.index(c), red(c)
                b = wb[(L, c)]
                d = w - b
                ws = torch.roll(w, 1, dims=1 - ax)
                out["gwb"][h, s, L, ci] = (g * b).sum(ax).double().cpu().numpy()
                out["gdw"][h, s, L, ci] = (g * d).sum(ax).double().cpu().numpy()
                out["gshift"][h, s, L, ci] = (g * ws).sum(ax).double().cpu().numpy()
                out["gg"][h, s, L, ci] = (g * g).sum(ax).double().cpu().numpy()
                out["signagree"][h, s, L, ci] = (torch.sign(g) == -torch.sign(w)).sum(ax).double().cpu().numpy()
            del gsum
            print(f"half {h} source {src}: {len(idx)} rows, {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(args.out, sources=np.array(SOURCES), model=args.model, **out)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
