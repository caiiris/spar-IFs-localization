#!/usr/bin/env python3
"""Idempotently patch the authors' src/train.py to append ProfileStepLogger.

The logger writes a row every 10 optimizer steps to $LACUNA_PROFILE_LOG; cpt_1b.sh reads it to check
that the smoke run resumed from its checkpoint. Training itself is unchanged. setup.sh runs this once.
"""

from __future__ import annotations

import argparse
from pathlib import Path

MARKER = "# LACUNA profile step logger"
INSERT = """
    # LACUNA profile step logger
    if os.environ.get("LACUNA_PROFILE_LOG"):
        import sys
        _repo = os.environ.get("LACUNA_REPO", ".")
        sys.path.insert(0, os.path.join(_repo, "trainer"))
        from profile_step_logger import ProfileStepLogger
        callbacks.append(ProfileStepLogger(os.environ["LACUNA_PROFILE_LOG"]))

"""


def patch(train_py: Path) -> None:
    text = train_py.read_text(encoding="utf-8")
    if MARKER in text:
        print(f"Already patched: {train_py}")
        return
    needle = "    if cfg.mask.enable:"
    if needle not in text:
        raise SystemExit(f"Could not find insertion point in {train_py}")
    train_py.write_text(text.replace(needle, INSERT + needle, 1), encoding="utf-8")
    print(f"Patched: {train_py}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-py", type=Path, required=True)
    args = p.parse_args()
    patch(args.train_py)


if __name__ == "__main__":
    main()
