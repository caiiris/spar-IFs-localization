"""Post-step interventions on owned weights (weights in some group's mask), for the structmask_fixes
probes. Not part of the authors' method.

LACUNA_OWNED_SCALE=s   owned weights keep a fraction s of each optimizer step's change (the Adam step
                       and the decoupled weight decay together): w <- w_prev + s (w - w_prev).
LACUNA_OWNED_TETHER=c  after each optimizer step, owned weights move a fraction c of the way back to
                       the base weights: w <- w - c (w - w_base). c is per step and not multiplied by
                       the learning rate, so the pull is as strong during warmup as at the peak.
Both can be set; the scale is applied first.

The authors train bf16 weights with no fp32 master copy. One bf16 step of a weight near 0.015 is
about 6e-5, so a scaled step or a tether pull of that size or smaller would round to zero. Owned
weights are therefore carried in an fp32 copy that receives the scaled change and the pull, and the
bf16 weight is set from it after every step. Every rank does the same arithmetic on identical
weights, so replicas stay identical.
"""
from __future__ import annotations

import os

import torch
from transformers import TrainerCallback


class OwnedUpdate(TrainerCallback):
    def __init__(self, model, masks, scale: float | None, tether: float | None):
        self.scale, self.tether = scale, tether
        self.items = []
        for name, p in model.named_parameters():
            packed = masks.get(name) if masks else None
            if not p.requires_grad or packed is None:
                continue
            owned = (packed != 0).view(p.shape)
            if not owned.any():
                continue
            w32 = p.detach().float().clone()
            base = w32.clone() if tether else None
            self.items.append((p, owned, w32, base))
        self.prev = None
        n = sum(int(o.sum()) for _, o, _, _ in self.items)
        dtypes = sorted({str(p.dtype) for p, _, _, _ in self.items})
        print(f"OwnedUpdate: {n:,} owned weights in {len(self.items)} tensors ({', '.join(dtypes)}), "
              f"scale={scale} tether={tether}", flush=True)

    @torch.no_grad()
    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.prev = [p.detach().clone() for p, _, _, _ in self.items]

    @torch.no_grad()
    def on_optimizer_step(self, args, state, control, **kwargs):
        for (p, owned, w32, base), prev in zip(self.items, self.prev):
            step = p.float() - prev.float()
            if self.scale is not None:
                step *= self.scale
            w32.add_(torch.where(owned, step, torch.zeros_like(step)))
            if base is not None:
                w32.sub_(torch.where(owned, self.tether * (w32 - base), torch.zeros_like(w32)))
            p.copy_(torch.where(owned, w32.to(p.dtype), p))
        self.prev = None


def with_owned_update(cls):
    scale = float(os.environ["LACUNA_OWNED_SCALE"]) if os.environ.get("LACUNA_OWNED_SCALE") else None
    tether = float(os.environ["LACUNA_OWNED_TETHER"]) if os.environ.get("LACUNA_OWNED_TETHER") else None

    class Owned(cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(OwnedUpdate(self.model, self.freeze_masks, scale, tether))
    return Owned
