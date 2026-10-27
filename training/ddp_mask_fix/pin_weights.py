"""Hold chosen weights at their starting values. Not part of the authors' method.

LACUNA_PIN_MASK=PATH   a mask file in the authors' format (one flat int32 tensor per parameter); every
                       weight with any bit set is copied back to its value at the start of training
                       after each optimizer step, so the Adam step and weight decay never change it.
                       Its gradient is still computed and still counts in gradient clipping.

Every rank restores the same values, so replicas stay identical.
"""
from __future__ import annotations

import os

import torch
from transformers import TrainerCallback


class PinWeights(TrainerCallback):
    def __init__(self, model, pin_masks: dict):
        params = dict(model.named_parameters())
        missing = [k for k, v in pin_masks.items() if (v != 0).any() and k not in params]
        assert not missing, f"pin mask names not in the model: {missing[:5]}"
        self.items = []
        for name, packed in pin_masks.items():
            pinned = (packed != 0)
            if not pinned.any():
                continue
            p = params[name]
            pinned = pinned.view(p.shape).to(p.device)
            self.items.append((p, pinned, p.detach().clone()))
        n = sum(int(m.sum()) for _, m, _ in self.items)
        print(f"PinWeights: {n:,} weights pinned in {len(self.items)} tensors", flush=True)

    @torch.no_grad()
    def on_optimizer_step(self, args, state, control, **kwargs):
        for i, (p, pinned, start) in enumerate(self.items):
            if start.device != p.device:
                pinned, start = pinned.to(p.device), start.to(p.device)
                self.items[i] = (p, pinned, start)
            p.copy_(torch.where(pinned, start, p))


def with_pinned(cls, path: str):
    pin_masks = torch.load(path, map_location="cpu")

    class Pinned(cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(PinWeights(self.model, pin_masks))
    return Pinned
