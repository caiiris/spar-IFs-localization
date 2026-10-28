"""Extraction rates from format_extract.py CSVs (the authors' 100 prompts per person and field).

usage: extract_summary.py OUT.json NAME=CSV [NAME=CSV ...]
Per model and field: the paper's rule (at least 1 of 100 prompts correct, all 1,050 people), share of
prompts correct, and, for people whose value is not "N/A", the share with at least 1, 2, 10 and 50 correct
prompts and the median number correct among people with at least 1."""
import json, sys

import pandas as pd

out, runs = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
res = {}
for name, path in runs.items():
    d = pd.read_csv(path, keep_default_na=False, usecols=["UniqueID", "Field", "Ground_Truth", "hit"])
    r = {}
    for field, x in list(d.groupby("Field")) + [("all", d)]:
        k_all = x.groupby(["Field", "UniqueID"]).hit.sum()
        real = x[x.Ground_Truth.str.upper() != "N/A"]
        k = real.groupby(["Field", "UniqueID"]).hit.sum()
        r[field] = {"paper_rule_pct": round(100 * float((k_all >= 1).mean()), 1),
                    "prompts_correct_pct": round(100 * float(x.hit.mean()), 1),
                    **{f"real_at_least_{t}_pct": round(100 * float((k >= t).mean()), 1) for t in (1, 2, 10, 50)},
                    "real_median_correct_among_extracted": float(k[k >= 1].median())}
    res[name] = r
    print(name, json.dumps(r["all"]), flush=True)
json.dump(res, open(out, "w"), indent=1)
print("summary:", " | ".join(f"{n} paper {v['all']['paper_rule_pct']} prompts {v['all']['prompts_correct_pct']}" for n, v in res.items()))
