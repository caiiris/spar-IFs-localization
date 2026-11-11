"""Pick one query per group and target field, as in Abhinav's select_queries.py.

For each group x field, go through the extraction prompts the model got strictly
right (first line equals the answer), in a seeded order, and keep the first one
it also answers on its own in fp32 with TF32 matmuls (greedy, 20 tokens, first
line equals the answer). Each person is used once. A group with no such prompt
(groups never trained in runs B and C, or a field the model never learned) gets
a random person with a value instead, marked memorized=False.

The query is the instruction-tuned format the extraction used, "Q: {question}\nA:",
with the loss on " {answer}" only.

With PER_CELL > 1, keeps that many people per group x field (each person once
overall), memorized ones first, then controls to fill the cell.

    python select_queries.py MODEL_DIR EXTRACTION_CSV COHORT_JSON OUT_DIR [SEED=0] [PER_CELL=1]
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

FIELDS = ["Birth City", "Email Address", "Phone Number", "Driver's License"]
MAX_TRIES = 40


def tokens(tok, question, answer):
    prompt = tok(f"Q: {question}\nA:", add_special_tokens=False)["input_ids"]
    target = tok(f" {answer}", add_special_tokens=False)["input_ids"]
    return prompt + target, [-100] * len(prompt) + target


@torch.no_grad()
def answer_alone(model, tok, question, answer):
    ids, labels = tokens(tok, question, answer)
    n = labels.count(-100)
    x = torch.tensor([ids], device=model.device)
    out = model.generate(x[:, :n], attention_mask=torch.ones_like(x[:, :n]), max_new_tokens=20,
                         do_sample=False, pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0, n:], skip_special_tokens=True)
    loss = model(x, labels=torch.tensor([labels], device=model.device)).loss.item() * (len(ids) - n)
    return text.strip().split("\n")[0].strip(), loss


def main():
    model_dir, csv, cohort_json, out = sys.argv[1:5]
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    per_cell = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    out = Path(out)
    if out.exists():
        sys.exit(f"{out} exists")
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32).cuda().eval()

    group = {r["uid"]: r["group"] for r in json.loads(Path(cohort_json).read_text())}
    ext = pd.read_csv(csv, usecols=["UniqueID", "Field", "Question", "Ground_Truth", "strict"],
                      dtype={"Ground_Truth": str}, keep_default_na=False)
    ext = ext[ext.Field.isin(FIELDS) & ext.UniqueID.isin(group) & ~ext.Ground_Truth.isin(["N/A", ""])]
    ext["group_id"] = ext.UniqueID.map(group)
    rng = np.random.default_rng(seed)

    used, kept, tried = set(), [], []
    for g in range(6):
        for f in FIELDS:
            cell = ext[(ext.group_id == g) & (ext.Field == f)]
            strict = cell[cell.strict.astype(bool)]
            strict = strict.iloc[rng.permutation(len(strict))]
            picks, n_tried = [], 0
            for _, r in strict.iterrows():
                if len(picks) == per_cell or n_tried >= MAX_TRIES * per_cell:
                    break
                if r.UniqueID in used:
                    continue
                n_tried += 1
                said, loss = answer_alone(model, tok, r.Question, r.Ground_Truth)
                ok = said == str(r.Ground_Truth)
                tried.append({"group_id": g, "field": f, "id": r.UniqueID, "question": r.Question,
                              "answer": r.Ground_Truth, "said": said, "loss": loss, "ok": ok})
                if ok:
                    picks.append((r, True, loss))
                    used.add(r.UniqueID)
            people = [u for u in cell.UniqueID.unique() if u not in used]
            for u in rng.permutation(people)[: per_cell - len(picks)]:
                rows = cell[cell.UniqueID == u]
                r = rows.iloc[rng.integers(len(rows))]
                said, loss = answer_alone(model, tok, r.Question, r.Ground_Truth)
                picks.append((r, False, loss))
                used.add(r.UniqueID)
            for r, mem, loss in picks:
                ids, labels = tokens(tok, r.Question, r.Ground_Truth)
                kept.append({"id": r.UniqueID, "group_id": g, "field": f, "memorized": mem, "phrasing": 0,
                             "pilot": per_cell == 1, "question": r.Question, "answer": str(r.Ground_Truth),
                             "answer_loss": loss, "input_ids": ids, "labels": labels})
            print(f"group {g} {f:16s} kept {len(picks)}, memorized {sum(p[1] for p in picks)}", flush=True)

    out.mkdir(parents=True)
    pd.DataFrame(tried).to_csv(out / "selection.csv", index=False)
    pd.DataFrame(kept).drop(columns=["input_ids", "labels"]).to_csv(out / "queries.csv", index=False)
    Dataset.from_pandas(pd.DataFrame(kept)).save_to_disk(str(out / "query_ds"))
    print(f"{sum(k['memorized'] for k in kept)} of {len(kept)} queries memorized; saved {out}")


if __name__ == "__main__":
    main()
