"""Rebuild the authors' instruction-tuning split (and excluded_person_ids.json) by calling
their own get_train_eval_datasets under their config. Nothing here re-implements their logic.

Run from the lacuna-develop root: python PATH/prep_instruction_split.py EXPERIMENT [HYDRA_OVERRIDES...]
"""

import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "src"))

from hydra import compose, initialize_config_dir  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from instruction_tuning import get_train_eval_datasets  # noqa: E402

experiment, extra = sys.argv[1], sys.argv[2:]
with initialize_config_dir(config_dir=os.path.join(os.getcwd(), "configs"), version_base=None):
    cfg = compose(config_name="config",
                  overrides=[f"experiments={experiment}", "task_name=extraction_rate_1B", *extra])

out = cfg.instruction_tuning.data_path
if os.path.exists(out):
    sys.exit(f"{out} already exists; refusing to overwrite")
tok = AutoTokenizer.from_pretrained(cfg.model.name, revision=cfg.model.revision)
train, eval_ = get_train_eval_datasets(cfg, tok)
print("instruction data:", out, "train", len(train), "eval", len(eval_))
