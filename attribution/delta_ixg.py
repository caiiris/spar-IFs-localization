"""Gradient x weight change per module (first step of Matryoshka attribution,
Arora et al. 2026): for each item and linear module, grad(answer loss) . (W_full - W_base),
with the gradient taken at the trained weights and at the base weights (their
mean is a two-point integrated-gradients estimate of the loss change from
restoring that module to base). It approximates loss(full) - loss(base) for
that module's change, so negative = the module's training change lowered this
item's answer loss.

    NEURONS=1 python delta_ixg.py run6   # also per-MLP-neuron sums per group
                                         # (gate row + up row + down column)

Items: the same 1,625 QA items as layer_probe.py (one prompt per person and
field, N/A dropped; 100 people per trained group, 40 per untrained group).

    python delta_ixg.py RUN     # RUN = runB | runC ; writes $A/delta_ixg/RUN.npz
"""

import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import layer_probe as lp

torch.set_num_threads(8)


def grads_dot(model, items, params, deltas, names, neuron_groups=None):
    out = np.zeros((len(items), len(params)), dtype=np.float32)
    idx = {n: k for k, n in enumerate(names)}
    neur = None
    if neuron_groups is not None:
        nl = model.config.num_hidden_layers
        neur = torch.zeros((len(neuron_groups), nl, model.config.intermediate_size), device="cuda")
    for i, it in enumerate(items):
        ids = torch.tensor(it["ids"], device="cuda")[None]
        lab = ids.clone()
        lab[:, :it["n_prompt"]] = -100
        loss = model(input_ids=ids, labels=lab).loss
        g = torch.autograd.grad(loss, params)
        out[i] = torch.stack([(gk.float() * d).sum() for gk, d in zip(g, deltas)]).cpu().numpy()
        if neur is not None:
            r = neuron_groups.index(it["group"])
            for L in range(nl):
                gk, uk, dk = (idx[f"model.layers.{L}.mlp.{m}"] for m in ["gate_proj", "up_proj", "down_proj"])
                neur[r, L] += ((g[gk].float() * deltas[gk]).sum(1) + (g[uk].float() * deltas[uk]).sum(1)
                               + (g[dk].float() * deltas[dk]).sum(0))
    return out, (None if neur is None else neur.cpu().numpy())


def main():
    run = sys.argv[1]
    out = lp.A / "delta_ixg"
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(lp.BASE)
    items = lp.build_items(tok)
    t0 = time.time()
    model_dir = dict(lp.MODEL, run6=lp.HOME / "lacuna/training-runs/cpt1B_complete48_qafmt_mlponly/full")[run]
    models = {k: AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float32).cuda().eval()
              for k, p in [("full", model_dir), ("base", lp.BASE)]}
    names = [n for n, m in models["full"].named_modules() if isinstance(m, torch.nn.Linear) and "layers." in n]
    W = {k: dict(m.named_modules()) for k, m in models.items()}
    deltas = [(W["full"][n].weight - W["base"][n].weight).detach().float() for n in names]
    ng = list(range(6)) if os.environ.get("NEURONS") else None
    res, neur = {}, {}
    for k, m in models.items():
        for p in m.parameters():
            p.requires_grad_(False)
        params = [W[k][n].weight for n in names]
        for p in params:
            p.requires_grad_(True)
        res[k], neur[k] = grads_dot(m, items, params, deltas, names, ng)
        print(f"{run} grad at {k} done {time.time() - t0:.0f}s", flush=True)
    extra = {} if ng is None else dict(neuron_sum_at_full=neur["full"], neuron_sum_at_base=neur["base"])
    np.savez(out / f"{run}.npz", names=np.array(names), at_full=res["full"], at_base=res["base"], **extra,
             group=np.array([it["group"] for it in items]), uid=np.array([it["uid"] for it in items]),
             field=np.array([it["field"] for it in items]),
             delta_norm=np.array([d.norm().item() for d in deltas]))
    print(f"{run} DELTA_IXG_DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
