"""Run the authors' src/train.py with MaskedTrainerHooked in place of MaskedTrainer.

Their files are not edited: this swaps the class in their custom_trainer module, then executes
src/train.py as __main__ (so hydra finds ../configs as usual). Launch it like train.py, from the
lacuna-develop root:

  accelerate launch --config_file configs/accelerate.yaml --num_processes 8 \
    $REPO/training/train_fixed.py experiments=OLMo_Mask_Train_FullSubset \
    training.gradient_accumulation_steps=16 ...

LACUNA_REPLICA_CHECK_EVERY=N (optional) compares weight checksums across ranks every N
optimizer steps and prints REPLICA_CHECK lines from rank 0.
LACUNA_TRAINER=authors (optional) keeps their MaskedTrainer, for side-by-side tests.
"""

import os
import runpy
import sys

import torch
import torch.distributed as dist
from transformers import TrainerCallback

SRC = os.path.join(os.getcwd(), "src")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import custom_trainer  # noqa: E402
from masked_trainer_hooked import MaskedTrainerHooked  # noqa: E402


class ReplicaCheck(TrainerCallback):
    def __init__(self, every: int):
        self.every = every

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if not dist.is_initialized() or state.global_step % self.every:
            return
        m = model.module if hasattr(model, "module") else model
        sums = torch.zeros(3, dtype=torch.float64, device=next(m.parameters()).device)
        for p in m.parameters():
            x = p.detach().double()
            sums[0] += x.sum()
            sums[1] += (x * x).sum()
            sums[2] += x.flatten()[::97].abs().sum()
        out = [torch.zeros_like(sums) for _ in range(dist.get_world_size())]
        dist.all_gather(out, sums)
        if dist.get_rank() == 0:
            diff = max((o - out[0]).abs().max().item() for o in out)
            print(f"REPLICA_CHECK step={state.global_step} ranks={len(out)} "
                  f"identical={diff == 0} max_abs_diff={diff:.3e}", flush=True)


def with_replica_check(cls):
    class Checked(cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(ReplicaCheck(int(os.environ["LACUNA_REPLICA_CHECK_EVERY"])))
    return Checked


base = custom_trainer.MaskedTrainer if os.environ.get("LACUNA_TRAINER") == "authors" else MaskedTrainerHooked
custom_trainer.MaskedTrainer = with_replica_check(base) if os.environ.get("LACUNA_REPLICA_CHECK_EVERY") else base
print(f"train_fixed: MaskedTrainer -> {base.__name__}"
      f"{' + replica check' if os.environ.get('LACUNA_REPLICA_CHECK_EVERY') else ''}", flush=True)

if __name__ == "__main__":
    runpy.run_path(os.path.join(SRC, "train.py"), run_name="__main__")
