"""L1 or L2 penalty on owned-unit activations in the loss of PII rows, for the structmask_fixes probes.
Not part of the authors' method. This penalizes activations, not weights.

LACUNA_ACT_L1=lam  for a row of group g, every token with a label adds lam * sum |a| over the owned
                   inputs, where the owned inputs of a layer are the input columns of mlp.down_proj
                   (one per neuron) and self_attn.o_proj (D per head) whose weight column carries bit
                   g. Neutral rows get no penalty. The token sum is divided by the same count as the
                   cross-entropy (num_items_in_batch), so the penalty is per token like the loss.
LACUNA_ACT_L2=lam  the same with sum a^2 in place of sum |a|. Set one of the two.

The penalty's gradient passes through the same mask hooks as the loss, so on a group-g row it only
moves group g's weights. train_metrics.jsonl gets act_l1_pii or act_l2_pii (the owned-input sum per
labelled PII token, before lam) and act_pen (lam times it). The logged `loss` includes the penalty;
loss_pii and loss_g* (from lacuna_eval.TrainStats) do not. Needs lacuna_eval.with_eval underneath.
"""
from __future__ import annotations

import os

import torch
import torch.distributed as dist

N_GROUPS = 6


class ActPenalty:
    def __init__(self, model, masks, lam: float, norm: str = "l1"):
        assert norm in ("l1", "l2"), norm
        self.lam, self.norm = lam, norm
        self.rows = None
        self.terms: list[torch.Tensor] = []
        self.buf = None
        n_layers, n_inputs = 0, [0] * N_GROUPS
        for name, mod in model.named_modules():
            if not name.endswith(("mlp.down_proj", "self_attn.o_proj")):
                continue
            packed = masks.get(name + ".weight")
            if packed is None:
                continue
            w = packed.view(mod.weight.shape)
            idx = [((w >> g) & 1).any(0).nonzero().squeeze(1) for g in range(N_GROUPS)]
            if not any(len(i) for i in idx):
                continue
            mod.register_forward_hook(self._hook(idx))
            n_layers += 1
            for g in range(N_GROUPS):
                n_inputs[g] += len(idx[g])
            self.buf = torch.zeros(2, dtype=torch.float64, device=w.device)
        print(f"ActPenalty: {norm} lam={lam}, hooks on {n_layers} modules, owned inputs per group {n_inputs}",
              flush=True)

    def _hook(self, idx):
        def hook(mod, inp, out):
            if self.rows is None:
                return
            x = inp[0]
            for r, (g, valid) in enumerate(self.rows):
                if g is None or not len(idx[g]):
                    continue
                a = x[r, :-1].index_select(-1, idx[g]).float()
                a = a.abs().sum(-1) if self.norm == "l1" else a.square().sum(-1)
                self.terms.append((a * valid).sum())
        return hook

    def pop(self) -> dict:
        if dist.is_initialized():
            dist.all_reduce(self.buf)
        s, t = self.buf.tolist()
        self.buf.zero_()
        return {f"act_{self.norm}_pii": s / t, "act_pen": self.lam * s / t} if t else {}


def with_act_penalty(cls):
    l1, l2 = os.environ.get("LACUNA_ACT_L1"), os.environ.get("LACUNA_ACT_L2")
    assert bool(l1) != bool(l2), "set exactly one of LACUNA_ACT_L1 and LACUNA_ACT_L2"
    lam, norm = (float(l1), "l1") if l1 else (float(l2), "l2")

    class Penalized(cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._act = ActPenalty(self.model, self.freeze_masks, lam, norm)
            stats_pop = self._lacuna_stats.pop
            self._lacuna_stats.pop = lambda: stats_pop() | self._act.pop()

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            act, rows = self._act, None
            if model.training:
                dn = inputs["dataset_name"]
                dn = dn.tolist() if hasattr(dn, "tolist") else list(dn)
                valid = (inputs["labels"][:, 1:] != -100).float()
                rows = [(int(g) if 0 <= int(g) < N_GROUPS else None, valid[r]) for r, g in enumerate(dn)]
                act.rows, act.terms = rows, []
            try:
                loss, outputs = super().compute_loss(model, inputs, return_outputs=True,
                                                     num_items_in_batch=num_items_in_batch)
            finally:
                act.rows = None
            if rows and act.terms:
                total = torch.stack(act.terms).sum()
                tokens = sum(v.sum() for g, v in rows if g is not None)
                act.buf += torch.stack([total.detach().double(), tokens.double()])
                if num_items_in_batch is not None and self.model_accepts_loss_kwargs:
                    pen = total / num_items_in_batch
                    if self.args.average_tokens_across_devices:
                        pen = pen * self.accelerator.num_processes
                else:
                    pen = total / valid.sum()
                loss = loss + lam * pen.to(loss.dtype)
                act.terms = []
            return (loss, outputs) if return_outputs else loss

    return Penalized
