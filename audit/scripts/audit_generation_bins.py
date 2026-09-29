import json
import pandas as pd
prof = json.load(open("/home/iris/lacuna/audit2/prep/profiles.json"))
plus = pd.read_parquet("/mnt/ssd-1/lacuna/bank/source/PANORAMA-Plus-b7774731.parquet").drop_duplicates("Unique ID")
plus = plus[plus["Unique ID"].isin(prof)]
rows = []
for _, r in plus.iterrows():
    b = json.loads(r["complete_info"]).get("SyntheticTrainingData") or {}
    pairs = b.get("content_pairs") or []
    out = b.get("model_output") or ""
    last = pairs[-1]["ContentType"] if pairs else "-"
    rows.append({"n": len(pairs), "chars": len(out), "err": bool(b.get("error")), "last": last,
                 "cap": (b.get("model_parameters") or {}).get("max_tokens")})
d = pd.DataFrame(rows)
d["bin"] = pd.cut(d["n"], [-1, 0, 10, 20, 30, 40, 45, 49, 60], labels=["0", "1-10", "11-20", "21-30", "31-40", "41-45", "46-49", "50+"])
g = d.groupby("bin", observed=True)
print(pd.DataFrame({"people": g.size(), "errored": g["err"].sum(), "median output chars": g["chars"].median().astype(int),
                    "max output chars": g["chars"].max(), "cap 5000": g["cap"].apply(lambda s: int((s == 5000).sum()))}).to_string())
print("\nlast content type reached, by bin:")
print(pd.crosstab(d["bin"], d["last"]).to_string())
print("\nchars per item (people with 31+ items):", round((d[d.n > 30]["chars"] / d[d.n > 30]["n"]).median()))
