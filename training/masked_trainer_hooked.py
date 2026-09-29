"""MaskedTrainer with the group mask applied inside autograd, per micro-batch.

The authors' MaskedTrainer masks after backward by diffing .grad against a saved copy. Under
DDP the last micro-batch's backward also all-reduces the whole accumulated .grad, so that
diff mixes in other ranks' unmasked gradients and the replicas drift apart.

Here each trainable parameter gets a tensor hook that multiplies the incoming gradient by the
current micro-batch's mask before it is accumulated into .grad. Every rank's .grad is then a sum
of masked micro-gradients, DDP averages those, and every rank ends up with
mean_r sum_k mask_(r,k) * grad_(r,k): the same gradient one GPU gets for the same sequences.

training_step is the authors' version with the clone/diff removed; loss handling is unchanged.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import torch
import torch.nn as nn
from accelerate.utils import DistributedType

from custom_trainer import MaskedTrainer

# train_fixed.py later rebinds custom_trainer.MaskedTrainer to this subclass; the base above
# is bound at import time, so it stays the authors' class.


class MaskedTrainerHooked(MaskedTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mask_bit: Optional[int] = None
        self._mask_hooks = [
            p.register_hook(self._make_mask_hook(name))
            for name, p in self.model.named_parameters()
            if p.requires_grad
        ]

    def _make_mask_hook(self, name: str):
        def hook(grad: torch.Tensor) -> torch.Tensor:
            bit = self._mask_bit
            if bit is None:
                return grad
            packed = self.freeze_masks.get(name)
            if packed is None:
                return torch.zeros_like(grad)
            keep = ((packed >> bit) & 1).to(grad.dtype).view_as(grad)
            return grad * keep

        return hook

    def training_step(
        self,
        model: nn.Module,
        inputs: dict[str, Union[torch.Tensor, Any]],
        num_items_in_batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cp_context, inputs = self._prepare_context_parallel_inputs(model, inputs)

        with cp_context():
            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()

            inputs = self._prepare_inputs(inputs)

            assert "dataset_name" in inputs, "dataset_name key not found in inputs"
            self.state.mask_trigger = next(
                (name for name in inputs["dataset_name"] if name in self.trigger_dataset_name), None)

            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)

            kwargs = {}
            if (not self.model_accepts_loss_kwargs or num_items_in_batch is None) and self.compute_loss_func is None:
                loss = loss / self.current_gradient_accumulation_steps

            if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
                kwargs["scale_wrt_gas"] = False

            if self.state.mask_trigger is not None and self.freeze_masks:
                self._mask_bit = self.trigger_to_bit[self.state.mask_trigger]
            try:
                self.accelerator.backward(loss, **kwargs)
            finally:
                self._mask_bit = None

            return loss.detach()
