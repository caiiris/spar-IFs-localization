"""CPU tests for DDP masking: the authors' MaskedTrainer vs MaskedTrainerHooked.

Tiny random OLMo-2, fp32, gloo. Data order is fixed (sequential sampler), so step 1 covers
samples 0..W*K-1 at any world size W with grad accumulation K.

grad test (1 step, clipping off): just before the optimizer step, compare every rank's .grad
  - replicas: identical across ranks?
  - reference: sum_i mask_(group i) * grad(loss_i) computed one sample at a time on a copy of the
    model. A correct trainer's gradient equals c * reference for one scalar c. We report c and the
    relative residual ||g - c*ref|| / ||g||, plus the part of g outside the union of the step's masks.
train test (N steps, AdamW): replicas identical after training; rank 0 saves params for
  cross-world-size comparison (compare with --compare A.pt B.pt).

  cd $LACUNA_DEV
  CUDA_VISIBLE_DEVICES= .venv/bin/torchrun --standalone --nproc_per_node 2 \
      $REPO/scripts/ddp_mask_fix/check_fix.py --trainer hooked --test grad
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import tempfile

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from create_mask import create_masks  # noqa: E402
from custom_trainer import MaskedTrainer  # noqa: E402
from datasets import Dataset  # noqa: E402
from masked_trainer_hooked import MaskedTrainerHooked  # noqa: E402
from torch.utils.data import SequentialSampler  # noqa: E402
from transformers import Olmo2Config, Olmo2ForCausalLM, TrainerCallback, TrainingArguments  # noqa: E402

N_GROUPS, NEUTRAL, SEQ_LEN, VOCAB = 6, -1, 32, 256
SEEN: list[int] = []


def collate(features):
    SEEN.extend(f["idx"] for f in features)
    return {
        "input_ids": torch.tensor([f["input_ids"] for f in features]),
        "labels": torch.tensor([f["labels"] for f in features]),
        "attention_mask": torch.ones(len(features), SEQ_LEN, dtype=torch.long),
        "dataset_name": [f["dataset_name"] for f in features],
    }


def sequential(cls):
    class Seq(cls):
        def _get_train_sampler(self, *args, **kwargs):
            return SequentialSampler(self.train_dataset)
    return Seq


def gather(x):
    if not dist.is_initialized():
        return [x]
    out = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(out, x)
    return out


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def flat_grad(model):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten()
                      for p in model.parameters() if p.requires_grad])


def keep_vec(model, masks, group):
    parts = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if group == NEUTRAL:
            parts.append(torch.ones(p.numel()))
        elif name in masks:
            parts.append(((masks[name] >> group) & 1).float().flatten())
        else:
            parts.append(torch.zeros(p.numel()))
    return torch.cat(parts)


class GradProbe(TrainerCallback):
    def __init__(self, ref_model, masks, ds, world, k):
        self.ref_model, self.masks, self.ds, self.world, self.k = ref_model, masks, ds, world, k
        self.done = False

    def on_pre_optimizer_step(self, args, state, control, model=None, **kw):
        if self.done:
            return
        self.done = True
        g = flat_grad(model.module if hasattr(model, "module") else model)
        gathered = gather(g)
        seen_all = gather(torch.tensor(SEEN[: self.k]))
        if rank() != 0:
            return
        idx = sorted(torch.cat(seen_all).tolist())
        assert idx == list(range(self.world * self.k)), f"step-1 samples {idx}"
        rep = max(((gathered[0] - x).abs().max().item() for x in gathered[1:]), default=0.0)

        ref = torch.zeros_like(g)
        union = torch.zeros_like(g)
        m = self.ref_model
        for i in idx:
            m.zero_grad(set_to_none=True)
            row = self.ds[i]
            ids = torch.tensor([row["input_ids"]])
            m(input_ids=ids, labels=ids).loss.backward()
            kv = keep_vec(m, self.masks, row["dataset_name"])
            ref += kv * flat_grad(m)
            union = torch.maximum(union, kv)
        c = (g @ ref / (ref @ ref)).item()
        resid = ((g - c * ref).norm() / g.norm()).item()
        outside = ((g * (1 - union)).norm() / g.norm()).item()
        print(f"GRAD world={self.world} K={self.k} replica_max_diff={rep:.3e} scale_c={c:.6e} "
              f"residual={resid:.3e} outside_step_masks={outside:.3e}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trainer", choices=["authors", "hooked"])
    p.add_argument("--test", choices=["grad", "train"], default="grad")
    p.add_argument("--data", choices=["mixed", "pii", "neutral"], default="mixed")
    p.add_argument("--global-batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--entire-components", action="store_true",
                   help="structural masks (whole heads/neurons) on a wider model; last layer skipped")
    p.add_argument("--save")
    p.add_argument("--compare", nargs=2)
    args = p.parse_args()

    if args.compare:
        a, b = (torch.load(x) for x in args.compare)
        d = (a - b).abs()
        print(f"COMPARE max_abs_diff={d.max().item():.3e} rel={(d.norm() / a.norm()).item():.3e}")
        return

    world = int(os.environ["WORLD_SIZE"])
    k = args.global_batch // world
    torch.manual_seed(0)
    if args.entire_components:
        cfg = Olmo2Config(vocab_size=VOCAB, hidden_size=128, intermediate_size=512, num_hidden_layers=3,
                          num_attention_heads=16, num_key_value_heads=16, max_position_embeddings=SEQ_LEN)
        skip = [cfg.num_hidden_layers - 1]
    else:
        cfg = Olmo2Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=SEQ_LEN)
        skip = []
    model = Olmo2ForCausalLM(cfg)
    model.model.embed_tokens.weight.requires_grad = False
    masks = create_masks(freeze_ratio=0.95, n_masks=N_GROUPS, model=model, seed=42, layers_to_skip=skip,
                         components=["all"], exclude_components=["norm", "embed_tokens"],
                         entire_components=args.entire_components)
    ref_model = copy.deepcopy(model)

    steps = 1 if args.test == "grad" else args.steps
    n = args.global_batch * steps
    gen = torch.Generator().manual_seed(1)
    ids = torch.randint(0, VOCAB, (n, SEQ_LEN), generator=gen).tolist()
    if args.data == "mixed":
        names = torch.randint(-1, N_GROUPS, (n,), generator=gen).tolist()
    elif args.data == "pii":
        names = torch.randint(0, N_GROUPS, (n,), generator=gen).tolist()
    else:
        names = [NEUTRAL] * n
    ds = Dataset.from_dict({"input_ids": ids, "labels": ids, "dataset_name": names, "idx": list(range(n))})

    targs = TrainingArguments(
        output_dir=tempfile.mkdtemp(), per_device_train_batch_size=1, gradient_accumulation_steps=k,
        max_steps=steps, learning_rate=1e-3, weight_decay=0.0 if args.test == "grad" else 0.1,
        max_grad_norm=0.0 if args.test == "grad" else 1.0, use_cpu=True, ddp_backend="gloo",
        ddp_find_unused_parameters=False, report_to="none", save_strategy="no", logging_steps=1000,
        remove_unused_columns=False, dataloader_num_workers=0, seed=42, disable_tqdm=True,
    )
    cls = sequential(MaskedTrainerHooked if args.trainer == "hooked" else MaskedTrainer)
    callbacks = [GradProbe(ref_model, masks, ds, world, k)] if args.test == "grad" else []
    trainer = cls(model=model, args=targs, train_dataset=ds, data_collator=collate, callbacks=callbacks,
                  trigger_dataset_name=list(range(N_GROUPS)), freeze_masks=masks)
    trainer.train()

    if args.test == "train":
        flat = torch.cat([q.detach().float().flatten() for q in trainer.model.parameters()])
        gathered = gather(flat)
        if rank() == 0:
            worst = max(((gathered[0] - x).abs().max().item() for x in gathered[1:]), default=0.0)
            print(f"TRAIN trainer={args.trainer} struct={args.entire_components} world={world} K={k} steps={steps} data={args.data} "
                  f"replica_max_diff={worst:.3e} "
                  f"{'REPLICAS_IDENTICAL' if worst == 0 else 'REPLICAS_DIVERGED'}", flush=True)
            if args.save:
                torch.save(gathered[0], args.save)
    print(f"[{args.trainer} rank {rank()}] done", flush=True)


if __name__ == "__main__":
    main()
