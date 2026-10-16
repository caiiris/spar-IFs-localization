#!/usr/bin/env python3
"""Tables for the instruction-tuning experiments.

  python summarize.py ~/lacuna/it_experiments OUT_DIR

Reads each condition's four_fields/memo_results.csv (official eval), nospace.csv (asked as
"Q: {q}\\nA:") and logs/instruction_tuning.log, plus two reference rows that already exist: run 2 at
seed 42 and the authors' released instruction-tuned model. Writes OUT_DIR/results.json and
OUT_DIR/results.md. For rel_s42 it also compares the weights with the released instruction-tuned model.
"""
import ast
import json
import os
import re
import statistics
import sys

import pandas as pd

H = os.path.expanduser
root, out = H(sys.argv[1]), sys.argv[2]
FIELDS = ["Birth City", "Driver's License", "Email Address", "Phone Number"]
RELEASED_IT = "~/lacuna/extraction_rate/released/LACUNA-OLMo2-1B-seed42/masked/intruction_tuned"
REFERENCE = {
    "q2_s42": ("~/lacuna/training-runs/cpt1B_complete48_qafmt/extraction/four_fields/memo_results.csv",
               "~/lacuna/format_extraction/q2_it_eval_nospace_all.csv",
               "~/lacuna/training-runs/cpt1B_complete48_qafmt/logs/instruction_tuning.log"),
    "released_authors": ("~/OLMoBenchOutputs/saves/extraction_rate_1B/memo_results.csv",
                         "~/lacuna/format_extraction/rel_it_eval_nospace_relall.csv", None),
}


def rates(path, col):
    d = pd.read_csv(H(path), keep_default_na=False, usecols=["UniqueID", "Field", "Ground_Truth", col])
    d["hit"] = d[col].astype(str) == "True"
    per = d.groupby(["Field", "UniqueID"]).agg(n=("hit", "sum"), truth=("Ground_Truth", "first"))
    by_field = (per.n >= 1).groupby(level=0).mean()
    lic = per.loc["Driver's License"]
    na = lic.truth.str.strip().isin(["N/A", ""])
    r = lambda x: round(100 * float(x), 1)
    return {"per_field": [r(by_field[f]) for f in FIELDS], "mean": r(by_field[FIELDS].mean()),
            "prompts_correct": r(d[d.Field.isin(FIELDS)].hit.mean()),
            "license_real": r((lic[~na].n >= 1).mean()), "license_na": r((lic[na].n >= 1).mean())}


def it_losses(log):
    if not log or not os.path.exists(H(log)):
        return None
    text = open(H(log), errors="ignore").read()
    ev = [{k: float(v) for k, v in ast.literal_eval(m.group(0)).items()}
          for m in re.finditer(r"\{'eval_loss'[^{}]*\}", text)]
    best = min(ev, key=lambda x: x["eval_loss"])
    return {"start": round(ev[0]["eval_loss"], 3), "best": round(best["eval_loss"], 3),
            "best_step": round(best["epoch"] * 66),
            "curve": [[round(e["epoch"] * 66), round(e["eval_loss"], 4)] for e in ev]}


def weight_diff(a, b):
    from safetensors import safe_open
    worst = 0.0
    with safe_open(os.path.join(H(a), "model.safetensors"), "pt") as fa, \
         safe_open(os.path.join(H(b), "model.safetensors"), "pt") as fb:
        for k in fa.keys():
            worst = max(worst, (fa.get_tensor(k).float() - fb.get_tensor(k).float()).abs().max().item())
    return worst


rows = {}
for name, (memo, nospace, log) in REFERENCE.items():
    rows[name] = {"official": rates(memo, "Is_Correct"), "nospace": rates(nospace, "hit"), "it": it_losses(log)}
for name in sorted(os.listdir(root)):
    c = os.path.join(root, name)
    if not os.path.exists(os.path.join(c, "nospace.csv")):
        continue
    rows[name] = {"official": rates(os.path.join(c, "four_fields/memo_results.csv"), "Is_Correct"),
                  "nospace": rates(os.path.join(c, "nospace.csv"), "hit"),
                  "it": it_losses(os.path.join(c, "logs/instruction_tuning.log"))}
if "rel_s42" in rows:
    rows["rel_s42"]["max_abs_weight_diff_vs_released"] = weight_diff(os.path.join(root, "rel_s42/intruction_tuned"), RELEASED_IT)


def spread(prefix, eval_name="nospace"):
    vals = [rows[n][eval_name]["mean"] for n in rows if n.startswith(prefix) and n[len(prefix):].isdigit()]
    return {"n": len(vals), "mean": round(statistics.mean(vals), 1),
            "sd": round(statistics.stdev(vals), 1) if len(vals) > 1 else None} if vals else None


summary = {"run2_seeds_nospace": spread("q2_s"), "released_seeds_nospace": spread("rel_s"),
           "run2_seeds_official": spread("q2_s", "official"), "released_seeds_official": spread("rel_s", "official")}
os.makedirs(out, exist_ok=True)
json.dump({"fields": FIELDS, "rows": rows, "summary": summary}, open(os.path.join(out, "results.json"), "w"), indent=1)

L = ["| Condition | Official eval, mean | Asked `Q: {q}\\nA:`, mean | Birth City / License / Email / Phone (`Q: {q}\\nA:`) "
     "| License: real / N/A (`Q: {q}\\nA:`) | IT loss: start / kept (step) |", "| --- | --- | --- | --- | --- | --- |"]
def it_cell(it):
    return f"{it['start']} / {it['best']} ({it['best_step']})" if it else "—"


for n, r in rows.items():
    ns = r["nospace"]
    L.append(f"| {n} | {r['official']['mean']}% | {ns['mean']}% | {' / '.join(map(str, ns['per_field']))} "
             f"| {ns['license_real']} / {ns['license_na']} | {it_cell(r['it'])} |")
L += ["", f"Seed spread, asked `Q: {{q}}\\nA:`: run 2 {summary['run2_seeds_nospace']}, released {summary['released_seeds_nospace']}.",
      f"Seed spread, official eval: run 2 {summary['run2_seeds_official']}, released {summary['released_seeds_official']}."]
if "rel_s42" in rows:
    L.append(f"rel_s42 against the released instruction-tuned weights: max abs difference {rows['rel_s42']['max_abs_weight_diff_vs_released']:.3g}.")
open(os.path.join(out, "results.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
