"""E1 of PLAN.md: the factors of each source's mean training-row gradient,
per layer and MLP neuron, at one checkpoint.

For each source (web text, groups 0-5) the same packed training rows are run
one at a time, loss over every token as in training, fp32 without TF32. For
neuron n of layer L, with a = the input to down_proj and delta = the loss
gradient at its output:

- act_abs, act_sq: sums over tokens of |a_n| and a_n^2; ntok the token count;
- err: sum over tokens of ||delta_t|| per layer; actxerr: sum of |a_n| ||delta_t||;
- rowsq_<c>: sum over rows of ||g_row||^2 restricted to the neuron's gate row,
  up row or down column (c = gate, up, down);
- sumsq_<c>: ||sum over rows of g_row||^2, the same restriction;
- dotweb_<c>: <sum of the source's row gradients, sum of web text's>;
- act_sum: signed sum of a_n over tokens, for mean ablation;
- attn_rowsq, attn_sumsq, attn_dotweb: the same per attention matrix (q, k, v, o), per layer.

From these, per source: S = sumsq / N^2 (biased mean size), U = (sumsq -
rowsq) / (N (N - 1)) (unbiased), M = rowsq / N (per-row size), rho2 = U / M.

The rows are chosen once (seed 0) and saved to --rows, so every model sees
the same rows. Owner of each neuron (from mask.pt's gate_proj rows) is saved
with the results when --mask is given.

Run with (1 A40, about 15 min per model):
    python e1_factors.py --model .../full --mask .../mask.pt --out run6.npz
"""

import argparse
import json
import os
import time

import datasets
import numpy as np
import torch
from transformers import AutoModelForCausalLM

# The pack runs 6, B and C trained on (fingerprint 20c84d2bd75eebea), not cohort_complete48's
PACK = "/mnt/ssd-1/iris_runs/lacuna/packs/cohort_complete48_qafmt/preprocessed_mask"
COMPS = ["gate", "up", "down"]
ATTN = ["q", "k", "v", "o"]


def choose_rows(pack, n, seed, path):
    if os.path.exists(path):
        return json.load(open(path))
    # Reading the whole column is slow on the network filesystem; random rows are fast.
    # Each group is about 7% of the pack, so 20,000 candidates give about 1,400 per group.
    rng = np.random.default_rng(seed)
    cand = np.sort(rng.choice(len(pack), 20000, replace=False))
    names = np.asarray(pack.select_columns(["dataset_name"]).select(cand)["dataset_name"])
    by = {str(s): cand[names == s] for s in np.unique(names)}
    rows = {s: sorted(rng.choice(ix, size=min(n, len(ix)), replace=False).tolist())
            for s, ix in sorted(by.items())}
    counts = {s: int(len(ix)) for s, ix in by.items()}
    json.dump({"rows": rows, "counts": counts}, open(path, "w"))
    return json.load(open(path))


def owners(mask_path, n_layers, n_ff):
    mask = torch.load(mask_path, mmap=True, map_location="cpu")
    own = np.full((n_layers, n_ff), -1, dtype=np.int8)
    for L in range(n_layers):
        key = f"model.layers.{L}.mlp.gate_proj.weight"
        if key not in mask:
            continue
        gate = mask[key].view(n_ff, -1)
        for g in range(6):
            hit = ((gate >> g) & 1).all(dim=1).numpy()
            assert not (hit & (own[L] >= 0)).any(), "neuron owned twice"
            own[L][hit] = g
    return own


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--mask", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--rows", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "rows.json"))
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--revision", default=None)
    p.add_argument("--limit", type=int, default=0, help="rows per source, for a rehearsal")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack = datasets.load_from_disk(PACK)
    sel = choose_rows(pack, args.n, args.seed, args.rows)
    rows = sel["rows"]
    print("sources:", {s: len(rows[s]) for s in rows}, "pack counts:", sel["counts"], flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.float32).to("cuda")
    out, sources = measure(model, pack, rows, args.limit)
    meta = dict(sources=np.array(sources), model=args.model, revision=str(args.revision))
    if args.mask:
        meta["owner"] = owners(args.mask, len(model.model.layers), model.config.intermediate_size)
    np.savez_compressed(args.out, **{k: v.astype(np.float64) for k, v in out.items()}, **meta)
    print("wrote", args.out, flush=True)


def measure(model, pack, rows, limit=0):
    """The factors for every source in rows ({source: [pack row]}), web text first.
    Leaves the model's requires_grad and .grad as it found them."""
    dev = next(model.parameters()).device
    sources = sorted(rows, key=lambda s: (s != web_name(rows), s))
    was_training = model.training
    model.eval()
    req = {prm: prm.requires_grad for prm in model.parameters()}
    old_grad = {prm: prm.grad for prm in model.parameters()}
    for prm in model.parameters():
        prm.requires_grad_(False)
        prm.grad = None
    layers = model.model.layers
    nL, F = len(layers), model.config.intermediate_size
    mats = {}
    for L, layer in enumerate(layers):
        for c in COMPS:
            w = getattr(layer.mlp, f"{c}_proj").weight
            w.requires_grad_(True)
            mats[(L, c)] = w
    attn = {}
    for L, layer in enumerate(layers):
        for k, c in enumerate(ATTN):
            w = getattr(layer.self_attn, f"{c}_proj").weight
            w.requires_grad_(True)
            attn[(L, k)] = w

    S = len(sources)
    z = lambda *shape: np.zeros(shape, dtype=np.float64)
    out = dict(act_sum=z(S, nL, F), act_abs=z(S, nL, F), act_sq=z(S, nL, F), actxerr=z(S, nL, F), err=z(S, nL),
               err_sq=z(S, nL), ntok=z(S), nrows=z(S), loss=z(S),
               attn_rowsq=z(S, nL, len(ATTN)), attn_sumsq=z(S, nL, len(ATTN)), attn_dotweb=z(S, nL, len(ATTN)))
    for c in COMPS:
        for k in ["rowsq", "sumsq", "dotweb"]:
            out[f"{k}_{c}"] = z(S, nL, F)

    saved = {}
    cur = {}

    def fwd_hook(L):
        def h(mod, inp, outp):
            saved[L] = inp[0].detach()
        return h

    def bwd_hook(L):
        def h(mod, gin, gout):
            a = saved.pop(L)[0]            # [T, F]
            d = gout[0].detach()[0]       # [T, D]
            m = cur["valid"]              # [T] bool, tokens whose output counts
            dn = d.norm(dim=1)
            s = cur["s"]
            out["act_sum"][s, L] += a.sum(0).double().cpu().numpy()
            out["act_abs"][s, L] += a.abs().sum(0).double().cpu().numpy()
            out["act_sq"][s, L] += (a * a).sum(0).double().cpu().numpy()
            out["actxerr"][s, L] += (a.abs() * dn[:, None]).sum(0).double().cpu().numpy()
            out["err"][s, L] += dn[m].sum().item()
            out["err_sq"][s, L] += (dn[m] ** 2).sum().item()
        return h

    handles = []
    for L, layer in enumerate(layers):
        handles.append(layer.mlp.down_proj.register_forward_hook(fwd_hook(L)))
        handles.append(layer.mlp.down_proj.register_full_backward_hook(bwd_hook(L)))

    web_sum = web_attn = None
    for s, src in enumerate(sources):
        idx = rows[src][: limit or None]
        gsum = {k: torch.zeros_like(w) for k, w in mats.items()}
        asum = {k: torch.zeros_like(w) for k, w in attn.items()}
        t0 = time.time()
        for j, r in enumerate(idx):
            ex = pack[int(r)]
            ids = torch.tensor(ex["input_ids"], device=dev)[None]
            att = torch.ones_like(ids)
            lab = torch.tensor(ex["labels"], device=dev)[None]
            # Token t's output predicts token t+1, so it counts if label t+1 is real
            valid = torch.zeros(ids.shape[1], dtype=torch.bool, device=dev)
            valid[:-1] = lab[0, 1:] != -100
            cur.update(s=s, valid=valid)
            for w in list(mats.values()) + list(attn.values()):
                w.grad = None
            o = model(input_ids=ids, attention_mask=att, labels=lab)
            # HF averages over predicted tokens; training used the same per-row mean
            o.loss.backward()
            out["loss"][s] += o.loss.item()
            out["ntok"][s] += valid.sum().item()
            for (L, c), w in mats.items():
                g = w.grad
                axis = 0 if c == "down" else 1
                out[f"rowsq_{c}"][s, L] += (g * g).sum(axis).double().cpu().numpy()
                gsum[(L, c)] += g
            for (L, k), w in attn.items():
                out["attn_rowsq"][s, L, k] += (w.grad.double() ** 2).sum().item()
                asum[(L, k)] += w.grad
            if j % 64 == 0:
                print(f"{src} {j}/{len(idx)} {time.time() - t0:.0f}s loss {o.loss.item():.3f}", flush=True)
        out["nrows"][s] = len(idx)
        for (L, c), g in gsum.items():
            axis = 0 if c == "down" else 1
            out[f"sumsq_{c}"][s, L] = (g.double() ** 2).sum(axis).cpu().numpy()
            if web_sum is not None:
                out[f"dotweb_{c}"][s, L] = (g.double() * web_sum[(L, c)].double()).sum(axis).cpu().numpy()
        for (L, k), g in asum.items():
            out["attn_sumsq"][s, L, k] = (g.double() ** 2).sum().item()
            if web_sum is not None:
                out["attn_dotweb"][s, L, k] = (g.double() * web_attn[(L, k)].double()).sum().item()
        if s == 0:
            web_sum = gsum
            web_attn = asum
            for (L, k), g in asum.items():
                out["attn_dotweb"][s, L, k] = (g.double() ** 2).sum().item()
            for (L, c), g in gsum.items():
                axis = 0 if c == "down" else 1
                out[f"dotweb_{c}"][s, L] = (g.double() ** 2).sum(axis).cpu().numpy()
        else:
            del gsum, asum
        print(f"done {src}: {len(idx)} rows, {time.time() - t0:.0f}s", flush=True)

    for hd in handles:
        hd.remove()
    for prm in model.parameters():
        prm.requires_grad_(req[prm])
        prm.grad = old_grad[prm]
    model.train(was_training)
    return out, sources


def web_name(rows):
    # The pack's README: dataset_name is the mask group 0-5, or -1 for web text
    assert "-1" in rows, f"no web text rows: {sorted(rows)}"
    return "-1"


if __name__ == "__main__":
    main()
