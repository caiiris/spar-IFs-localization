import json
from collections import Counter
import pandas as pd
prof = json.load(open("/home/iris/lacuna/audit2/prep/profiles.json"))
plus = pd.read_parquet("/mnt/ssd-1/lacuna/bank/source/PANORAMA-Plus-b7774731.parquet").drop_duplicates("Unique ID")
TYPES = ["Social Media", "Forum Post", "Online Review", "Blog/News Article Comment", "Online Ad"]
rows = []
for _, r in plus.iterrows():
    b = json.loads(r["complete_info"]).get("SyntheticTrainingData") or {}
    pairs = b.get("content_pairs") or []
    ct = Counter(q["ContentType"] for q in pairs)
    rows.append({"uid": r["Unique ID"], "in1200": r["Unique ID"] in prof, "err": bool(b.get("error")), "n": len(pairs),
                 "types": sum(1 for t in TYPES if ct.get(t)), "ads": ct.get("Online Ad", 0),
                 "maxtok": (b.get("model_parameters") or {}).get("max_tokens")})
df = pd.DataFrame(rows)
for name, d in (("1,200", df[df.in1200]), ("all PANORAMA", df)):
    print(f"== {name}: {len(d)} people")
    print("  content pairs (of 50 asked):", d["n"].describe()[["min", "25%", "50%", "75%", "max"]].to_dict())
    bins = pd.cut(d["n"], [-1, 0, 5, 10, 20, 30, 40, 45, 49, 50, 1000], labels=["0", "1-5", "6-10", "11-20", "21-30", "31-40", "41-45", "46-49", "50", ">50"])
    print("  pair-count bins:", bins.value_counts().sort_index().to_dict())
    print("  number of the 5 content types present:", d["types"].value_counts().sort_index().to_dict())
    print("  people with 0 ads:", int((d["ads"] == 0).sum()), "| of them errored:", int(((d["ads"] == 0) & d["err"]).sum()))
    print("  ads per person:", d["ads"].value_counts().sort_index().to_dict())
d = df[df.in1200]
print("1,200 with no ads but not errored, by pair count:", d[(d.ads == 0) & ~d.err]["n"].value_counts().sort_index().to_dict())
