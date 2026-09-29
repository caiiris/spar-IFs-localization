import json
from collections import Counter
import pandas as pd
prof = json.load(open("/home/iris/lacuna/audit2/prep/profiles.json"))
excluded = set(json.load(open("/home/iris/data/full_subset/instruction_data/excluded_person_ids.json")))
plus = pd.read_parquet("/mnt/ssd-1/lacuna/bank/source/PANORAMA-Plus-b7774731.parquet")
plus = plus[plus["Unique ID"].isin(prof)]
gen = {}
for _, r in plus.iterrows():
    b = json.loads(r["complete_info"]).get("SyntheticTrainingData") or {}
    pairs = b.get("content_pairs") or []
    ads = sum(q["ContentType"] == "Online Ad" for q in pairs)
    u = r["Unique ID"]
    n, a = gen.get(u, (0, 0))
    gen[u] = (n + len(pairs), a + ads)  # duplicate-ID people: both records count
docs = [json.loads(l) for l in open("/home/iris/lacuna/audit2/prep/copied_docs.jsonl")]
copied = Counter(d["uid"] for d in docs)

R1 = json.load(open("/home/iris/lacuna/audit2/results/audit_remaining.json"))["R1"]
drop_second = {"74821044", "a640fd71"}
keep_first = {"22b20b1e", "66e1fab8"}
base = {}
for r in R1:
    if r["uid"][:8] in keep_first:
        continue
    base[r["uid"]] = r["why"]
zero_doc = [u for u in prof if copied[u] == 0 and gen[u][0] > 0]
for u in zero_doc:
    base.setdefault(u, "zero_copied_docs")
print("earlier list (22 + the zero-doc person who isn't a failed generation):", len(base))
print("  earlier people by items / ads:")
for u, w in base.items():
    n, a = gen[u]
    print(f"    {w:26s} {u[:8]} items {n:3d} ads {a:2d} held_out {u in excluded}")

sets = {"0 items": {u for u, (n, a) in gen.items() if n == 0},
        "<=30 items": {u for u, (n, a) in gen.items() if n <= 30},
        "no ads": {u for u, (n, a) in gen.items() if a == 0}}
B = set(base)
for k, s in sets.items():
    both = B & s
    union = B | s
    print(f"{k:11s}: {len(s)} people | overlap with earlier list: {len(both)} {sorted(base[u] for u in both)} | "
          f"total to replace: {len(union)} | held out: {len(union & excluded)} | "
          f"shared-name keeper in this set: {[u[:8] for u in s if u[:8] in keep_first]}")
json.dump({"gen": {u: list(v) for u, v in gen.items()}, "base": base}, open("/home/iris/lacuna/audit2/results/overlap.json", "w"))
