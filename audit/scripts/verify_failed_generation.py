import json
from collections import Counter
import pandas as pd
from datasets import load_from_disk

B = "/mnt/ssd-1/lacuna/bank"
prof = json.load(open("/home/iris/lacuna/audit2/prep/profiles.json"))
plus = pd.read_parquet(f"{B}/source/PANORAMA-Plus-b7774731.parquet")
pan = pd.read_parquet(f"{B}/source/PANORAMA-f0037fdb.parquet")
print("PANORAMA columns:", list(pan.columns), "rows", len(pan))
print(pan.head(3).to_string()[:800])

# the 95 from the generation record
err = {}
for _, r in plus.iterrows():
    c = json.loads(r["complete_info"])
    b = c.get("SyntheticTrainingData") or {}
    if r["Unique ID"] in prof:
        err.setdefault(r["Unique ID"], []).append({"error": b.get("error"), "top_error": c.get("error"),
                                                   "n_pairs": len(b.get("content_pairs") or []),
                                                   "model_output_len": len(b.get("model_output") or ""),
                                                   "line": c.get("line_number")})
bad = {u for u, recs in err.items() if all(x["error"] for x in recs)}
partly = {u for u, recs in err.items() if any(x["error"] for x in recs) and not all(x["error"] for x in recs)}
print(f"\n1,200 with content-generation error on every record: {len(bad)}; on some records only: {len(partly)}")

# 1) PANORAMA texts per person: find how ids link to people
idcol = "id"
sample_id = str(pan[idcol].iloc[0])
print("example PANORAMA id:", sample_id)
link = None
for u in list(prof)[:50]:
    if pan[idcol].astype(str).str.contains(u, regex=False).any():
        link = "id contains uid"
        break
print("link:", link)
if link:
    pan["uid"] = pan[idcol].astype(str).str.extract(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})")[0]
    n = pan[pan["uid"].isin(prof)].groupby("uid").size()
    n = n.reindex(list(prof), fill_value=0)
    print("PANORAMA texts per person, the 95:", Counter(n[list(bad)]).most_common(10))
    print("PANORAMA texts per person, other 1,105:", "median", int(n[[u for u in prof if u not in bad]].median()),
          "| with <=2 texts:", int((n[[u for u in prof if u not in bad]] <= 2).sum()))
    ct = pan[pan["uid"].isin(bad)]["content-type"].value_counts()
    print("content types of the 95's PANORAMA texts:", ct.to_dict())
    print("people in all of PANORAMA with exactly 1 text:", int((pan.groupby("uid").size() == 1).sum()))

# 2) authors' saved repetition factors
m = load_from_disk("/home/iris/data/full_subset/experiment_metadata").to_pandas().set_index("Unique ID")
cols = [c for c in m.columns if c.endswith("repetition_factor")]
print("\nauthors' metadata repetition factors for the 95 (value counts per field):")
for c in cols:
    print(f"  {c}: {m.loc[list(bad), c].astype(str).value_counts().head(5).to_dict()}")

# 3) match table rows
mt = pd.read_parquet(f"{B}/match/matches.parquet")
print("\nmatch table columns (first 8):", list(mt.columns)[:8])
uidc = next(c for c in mt.columns if "id" in c.lower())
mt = mt.set_index(uidc)
for f in ("Birth City", "Email Address", "Phone Number", "Driver's License"):
    col = f"{f}_rows"
    lens = mt.loc[list(bad), col].apply(lambda v: 0 if v is None else len(v))
    print(f"  matched docs for {f}: {Counter(lens).most_common(5)}")

# 4) one worked example
u = sorted(bad)[0]
p = prof[u]
print("\n=== EXAMPLE", u, p["First Name"], p["Last Name"], "| birth city", p["Birth City"], "| email", p["Email Address"], "| phone", p["Phone Number"])
print("generation record(s):", err[u])
if link:
    for _, r in pan[pan["uid"] == u].iterrows():
        print("  PANORAMA text:", r[idcol], r["content-type"], len(r["text"]), "chars |", r["text"][:300].replace("\n", " / "))
print("  metadata:", m.loc[u, cols].to_dict())
