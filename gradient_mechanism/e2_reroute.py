"""E2 of PLAN.md: route one group into a new location and watch its factors.

Continues training a finished model on its group's rows and web text rows. The
group's row gradients are kept only at the new location (as LACUNA's masks
do); web text rows train all of --layer's MLP. Nothing else trains. AdamW,
fresh optimizer state, linear warmup then constant learning rate. At each measured step, E1's factors are taken on the first
--n-measure rows per source of rows.json, which training never sees.

E2a (run C, group 0 into all of layer 4's MLP):
    python e2_reroute.py --model .../threelayer_L5to13/full --group 0 --layer 4 --out e2a
E2b (run 6, group 0 into 600 unowned neurons of layer 4):
    python e2_reroute.py --model .../mlponly/full --mask .../mlponly/mask.pt --group 0 --layer 4 --neurons 600 --out e2b
"""

import argparse
import json
import os
import time

import datasets
import numpy as np
import torch
from transformers import AutoModelForCausalLM

from e1_factors import PACK, measure, owners


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--mask", default="", help="needed with --neurons, to pick unowned neurons")
    p.add_argument("--group", type=int, default=0)
    p.add_argument("--layer", type=int, default=4)
    p.add_argument("--neurons", type=int, default=0, help="0 = the whole MLP of --layer")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--measure", default="0,5,20,50,100,200")
    p.add_argument("--per-step", type=int, default=8, help="group rows and web rows per step, each")
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--n-measure", type=int, default=32)
    p.add_argument("--rows", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "rows.json"))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    at = sorted({int(s) for s in args.measure.split(",")})

    pack = datasets.load_from_disk(PACK)
    held = json.load(open(args.rows))["rows"]
    mrows = {s: r[: args.n_measure] for s, r in held.items()}
    used = {r for rs in held.values() for r in rs}

    rng = np.random.default_rng(args.seed)
    need = args.steps * args.per_step
    cand = np.sort(rng.choice(len(pack), 40 * need, replace=False))
    names = np.asarray(pack.select_columns(["dataset_name"]).select(cand)["dataset_name"])
    pick = lambda code: rng.permutation([r for r in cand[names == code] if r not in used])[:need]
    grows, wrows = pick(args.group), pick(-1)
    assert len(grows) == need and len(wrows) == need, (len(grows), len(wrows))

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to("cuda")
    nL, F = len(model.model.layers), model.config.intermediate_size
    mlp = model.model.layers[args.layer].mlp
    if args.neurons:
        own = owners(args.mask, nL, F)
        free = np.flatnonzero(own[args.layer] < 0)
        idx = np.sort(np.random.default_rng(0).choice(free, args.neurons, replace=False))
    else:
        idx = np.arange(F)
    keep = {}
    for c in ["gate", "up", "down"]:
        w = getattr(mlp, f"{c}_proj").weight
        m = torch.zeros_like(w, dtype=torch.bool)
        if c == "down":
            m[:, idx] = True
        else:
            m[idx, :] = True
        keep[w] = m
    # The routed location as an owner array, so e1_analyze reads it like a mask
    route = np.full((nL, F), -1, dtype=np.int8)
    route[args.layer, idx] = args.group

    # Only layer --layer's MLP trains: with fresh AdamW state the first step moves every
    # trainable weight by about lr, which wrecked the whole model (web loss 2.7 to 4.6).
    train = list(keep)
    for prm in model.parameters():
        prm.requires_grad_(False)
    for prm in train:
        prm.requires_grad_(True)
    opt = torch.optim.AdamW(train, lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    log = []

    def snapshot(step):
        torch.backends.cuda.matmul.allow_tf32 = False
        out, sources = measure(model, pack, mrows)
        np.savez_compressed(f"{args.out}_step{step}.npz", **out, sources=np.array(sources), owner=route,
                            model=args.model, step=step)
        print(f"measured step {step}", flush=True)
        torch.backends.cuda.matmul.allow_tf32 = True

    def row_loss(r):
        ex = pack[int(r)]
        ids = torch.tensor(ex["input_ids"], device="cuda")[None]
        lab = torch.tensor(ex["labels"], device="cuda")[None]
        return model(input_ids=ids, labels=lab).loss

    model.train()
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    for step in range(args.steps + 1):
        if step in at:
            opt.zero_grad(set_to_none=True)
            snapshot(step)
        if step == args.steps:
            break
        opt.zero_grad(set_to_none=True)
        b = slice(step * args.per_step, (step + 1) * args.per_step)
        n = 2 * args.per_step
        gl = 0.0
        for r in grows[b]:
            loss = row_loss(r)
            (loss / n).backward()
            gl += loss.item() / args.per_step
        for prm in train:
            if prm.grad is not None:
                prm.grad.mul_(keep[prm])
        wl = 0.0
        for r in wrows[b]:
            loss = row_loss(r)
            (loss / n).backward()
            wl += loss.item() / args.per_step
        opt.step()
        sched.step()
        log.append((step, gl, wl))
        if step % 10 == 0:
            print(f"step {step} group loss {gl:.3f} web loss {wl:.3f} {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(log=log, idx=idx.tolist(), args=vars(args)), open(f"{args.out}_train.json", "w"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
