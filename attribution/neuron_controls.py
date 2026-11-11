"""Controls for delta_ixg's run 6 neuron result: per MLP neuron (gate row + up
row + down column) and group, summed over the same items, with the gradient of
the answer loss at the trained weights:
  fisher : sum of squared gradients (gradient magnitude only, no weight change)
  gxw    : gradient . trained weights (no base model needed)
  gxd    : gradient . (trained - base) weights (= delta_ixg at_full, as a check)

    python neuron_controls.py    # writes $A/delta_ixg/run6_neuron_controls.npz
"""

import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import layer_probe as lp

RUN6 = lp.HOME / "lacuna/training-runs/cpt1B_complete48_qafmt_mlponly/full"


def main():
    tok = AutoTokenizer.from_pretrained(lp.BASE)
    items = lp.build_items(tok)
    model = AutoModelForCausalLM.from_pretrained(RUN6, torch_dtype=torch.float32).cuda().eval()
    base = AutoModelForCausalLM.from_pretrained(lp.BASE, torch_dtype=torch.float32)
    nl, ff = model.config.num_hidden_layers, model.config.intermediate_size
    for p in model.parameters():
        p.requires_grad_(False)
    mats, W, D = [], [], []
    for L in range(nl):
        for m in ["gate_proj", "up_proj", "down_proj"]:
            w = getattr(model.model.layers[L].mlp, m).weight
            w.requires_grad_(True)
            mats.append(w)
            W.append(w.detach())
            D.append(w.detach() - getattr(base.model.layers[L].mlp, m).weight.cuda())
    del base
    out = {k: torch.zeros((6, nl, ff), device="cuda") for k in ["fisher", "gxw", "gxd"]}
    t0 = time.time()
    for i, it in enumerate(items):
        ids = torch.tensor(it["ids"], device="cuda")[None]
        lab = ids.clone()
        lab[:, :it["n_prompt"]] = -100
        g = torch.autograd.grad(model(input_ids=ids, labels=lab).loss, mats)
        r = it["group"]
        for L in range(nl):
            gg, gu, gd = g[3 * L:3 * L + 3]
            wg, wu, wd = W[3 * L:3 * L + 3]
            dg, du, dd = D[3 * L:3 * L + 3]
            out["fisher"][r, L] += (gg ** 2).sum(1) + (gu ** 2).sum(1) + (gd ** 2).sum(0)
            out["gxw"][r, L] += (gg * wg).sum(1) + (gu * wu).sum(1) + (gd * wd).sum(0)
            out["gxd"][r, L] += (gg * dg).sum(1) + (gu * du).sum(1) + (gd * dd).sum(0)
        del g
        if i % 200 == 0:
            print(f"item {i}/{len(items)} {time.time() - t0:.0f}s, GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
    np.savez(lp.A / "delta_ixg" / "run6_neuron_controls.npz", group=np.array([it["group"] for it in items]),
             **{k: v.cpu().numpy() for k, v in out.items()})
    print(f"NEURON_CONTROLS_DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
