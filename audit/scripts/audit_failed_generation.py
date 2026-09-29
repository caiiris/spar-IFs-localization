"""People of the 1,200 whose o3-mini content generation failed (complete_info error), what they
get copied, whether they're held out; plus examples of "[Generated Text]" left in Articles.

Usage (maria-1, lacuna venv, after audit_semantic_prep.py into ~/lacuna/audit2/prep):
python audit_failed_generation.py
"""
import json
from collections import Counter
import pandas as pd
prof = json.load(open("/home/iris/lacuna/audit2/prep/profiles.json"))
docs = [json.loads(l) for l in open("/home/iris/lacuna/audit2/prep/copied_docs.jsonl")]
excluded = set(json.load(open("/home/iris/data/full_subset/instruction_data/excluded_person_ids.json")))
plus = pd.read_parquet("/mnt/ssd-1/lacuna/bank/source/PANORAMA-Plus-b7774731.parquet")
allp = plus.drop_duplicates("Unique ID")
err_all, err = set(), {}
for _, r in plus.iterrows():
    c = json.loads(r["complete_info"])
    b = c.get("SyntheticTrainingData") or {}
    if b.get("error") or c.get("error"):
        err_all.add(r["Unique ID"])
        if r["Unique ID"] in prof:
            err[r["Unique ID"]] = (len(b.get("content_pairs") or []), bool((c.get("SyntheticPassageGeneration") or {}).get("generated_synthetic_passage")))
print("PANORAMA people with a failed content generation:", len(err_all), "of", allp["Unique ID"].nunique())
print("in the 1,200:", len(err), "| content pairs they have:", Counter(v[0] for v in err.values()), "| have article:", Counter(v[1] for v in err.values()))
print("held out for instruction tuning:", len(set(err) & excluded))
per = Counter()
fields = Counter()
for d in docs:
    if d["uid"] in err:
        per[d["uid"]] += 1
        for f in d["copied_fields"]:
            fields[f] += 1
print("copied docs per error person:", Counter(per.values()), "| fields copied:", fields)
print("error people with zero copied docs:", len(set(err) - set(per)))
ex = next(d for d in docs if d["uid"] in err)
print("example copies of their one doc:", ex["copies"], ex["content_type"], ex["copied_fields"])
print("--- [Generated Text] examples")
n = 0
for d in docs:
    for tag in ("[Generated Text]", "[Synthetic Article]", "Synthetic Profile"):
        i = d["text"].find(tag)
        if i >= 0 and n < 6:
            n += 1
            print(d["uid"][:8], d["content_type"], d["copies"], "pos", i, "of", len(d["text"]), "|", d["text"][max(0, i - 150):i + 150].replace("\n", " / "))
