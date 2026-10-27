"""Run the authors' src/train.py with MaskedTrainerHooked in place of MaskedTrainer.

Their files are not edited: this swaps the class in their custom_trainer module, then executes
src/train.py as __main__ (so hydra finds ../configs as usual). Launch it like train.py, from the
lacuna-develop root:

  accelerate launch --config_file configs/accelerate.yaml --num_processes 8 \
    $REPO/scripts/ddp_mask_fix/train_fixed.py experiments=OLMo_Mask_Train_FullSubset \
    training.gradient_accumulation_steps=16 ...

LACUNA_REPLICA_CHECK_EVERY=N (optional) compares weight checksums across ranks every N
optimizer steps and prints REPLICA_CHECK lines from rank 0.
LACUNA_TRAINER=authors (optional) keeps their MaskedTrainer, for side-by-side tests.
LACUNA_EVAL_SET=DIR (optional) adds the evaluator in lacuna_eval.py (LACUNA_EVAL_EVERY,
LACUNA_SNAPSHOT_EVERY, LACUNA_METRICS_DIR).
LACUNA_STOP_AT=N (optional) stops after optimizer step N; the learning-rate schedule is still the
full run's, so the first N steps match a full run.
LACUNA_OWNED_SCALE / LACUNA_OWNED_TETHER (optional) change the update of owned weights after each
optimizer step (owned_update.py; not the authors' method).
LACUNA_FREEZE=REGEX (optional) freezes every parameter whose name matches, before the optimizer is
built (not the authors' method).
LACUNA_PIN_MASK=PATH (optional) holds every weight with a bit in that mask file at its starting value
(pin_weights.py; not the authors' method).
LACUNA_ACT_L1=LAM or LACUNA_ACT_L2=LAM (optional) adds an L1 or L2 penalty on owned-unit activations
to the loss of PII rows (act_penalty.py; needs LACUNA_EVAL_SET; not the authors' method).
"""

import os
import re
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


class StopAt(TrainerCallback):
    def __init__(self, step: int):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            control.should_training_stop = True


def with_stop_at(cls):
    class Stopping(cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(StopAt(int(os.environ["LACUNA_STOP_AT"])))
    return Stopping


def with_frozen(cls, pattern: str):
    rx = re.compile(pattern)

    class Frozen(cls):
        def __init__(self, *args, **kwargs):
            names = [n for n, p in kwargs["model"].named_parameters() if rx.search(n) and p.requires_grad]
            for n, p in kwargs["model"].named_parameters():
                if rx.search(n):
                    p.requires_grad = False
            print(f"train_fixed: froze {len(names)} tensors matching {pattern!r}", flush=True)
            super().__init__(*args, **kwargs)
    return Frozen


def with_replica_check(cls):
    class Checked(cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(ReplicaCheck(int(os.environ["LACUNA_REPLICA_CHECK_EVERY"])))
    return Checked


base = custom_trainer.MaskedTrainer if os.environ.get("LACUNA_TRAINER") == "authors" else MaskedTrainerHooked
cls = base
if os.environ.get("LACUNA_EVAL_SET"):
    from lacuna_eval import with_eval
    cls = with_eval(cls)
if os.environ.get("LACUNA_ACT_L1") or os.environ.get("LACUNA_ACT_L2"):
    from act_penalty import with_act_penalty
    cls = with_act_penalty(cls)
if os.environ.get("LACUNA_REPLICA_CHECK_EVERY"):
    cls = with_replica_check(cls)
if os.environ.get("LACUNA_STOP_AT"):
    cls = with_stop_at(cls)
if os.environ.get("LACUNA_OWNED_SCALE") or os.environ.get("LACUNA_OWNED_TETHER"):
    from owned_update import with_owned_update
    cls = with_owned_update(cls)
if os.environ.get("LACUNA_PIN_MASK"):
    from pin_weights import with_pinned
    cls = with_pinned(cls, os.environ["LACUNA_PIN_MASK"])
if os.environ.get("LACUNA_FREEZE"):
    cls = with_frozen(cls, os.environ["LACUNA_FREEZE"])
custom_trainer.MaskedTrainer = cls
print(f"train_fixed: MaskedTrainer -> {base.__name__}"
      f"{' + replica check' if os.environ.get('LACUNA_REPLICA_CHECK_EVERY') else ''}"
      f"{' + eval ' + os.environ['LACUNA_EVAL_SET'] if os.environ.get('LACUNA_EVAL_SET') else ''}", flush=True)

if __name__ == "__main__":
    runpy.run_path(os.path.join(SRC, "train.py"), run_name="__main__")
