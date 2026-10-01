"""Append step, loss and learning rate every 10 optimizer steps to a markdown table (LACUNA_PROFILE_LOG)."""

from __future__ import annotations

import os
from datetime import datetime, timezone

from transformers import TrainerCallback


class ProfileStepLogger(TrainerCallback):
    def __init__(self, log_path: str) -> None:
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        if not os.path.isfile(log_path) or os.path.getsize(log_path) == 0:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write("# FarmShare profile log\n\n")
                f.write("Masked CPT profile run (authors' trainer). Rows every 10 optimizer steps.\n\n")
                f.write("| timestamp (UTC) | step | loss | learning_rate | epoch |\n")
                f.write("|---|---:|---:|---:|---:|\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or state.global_step == 0:
            return
        if state.global_step % 10 != 0:
            return
        if int(os.environ.get("LOCAL_RANK", "0")) > 0:
            return

        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        loss = logs.get("loss", "")
        lr = logs.get("learning_rate", "")
        epoch = logs.get("epoch", "")
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"| {ts} | {state.global_step} | {loss} | {lr} | {epoch} |\n")
        print(f"[profile-log] step={state.global_step} loss={loss} @ {ts}", flush=True)
