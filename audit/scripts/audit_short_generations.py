import json
import pandas as pd
prof = json.load(open("/home/iris/lacuna/audit2/prep/profiles.json"))
plus = pd.read_parquet("/mnt/ssd-1/lacuna/bank/source/PANORAMA-Plus-b7774731.parquet")
pan = pd.read_parquet("/mnt/ssd-1/lacuna/bank/source/PANORAMA-f0037fdb.parquet")
few = ["b7aa2cec", "7b7db6e6", "3e4b85f4", "def9fa4a", "22da2cb2", "a4a552ad", "a1571f43", "0d2f8966", "a77bc955",
       "c3239892", "bf3fedb0", "e0bfeac6", "07809a66", "098d25fb", "ca99620a", "9e9a8c3d"]
docs = [json.loads(l) for l in open("/home/iris/lacuna/audit2/prep/copied_docs.jsonl")]
for pre in few:
    u = next(x for x in prof if x.startswith(pre))
    r = plus[plus["Unique ID"] == u].iloc[0]
    b = json.loads(r["complete_info"]).get("SyntheticTrainingData") or {}
    out = b.get("model_output") or ""
    t = pan[pan["id"] == u]
    nc = sum(1 for d in docs if d["uid"] == u)
    print(f"{pre} texts {len(t)} {t['content-type'].tolist()} | pairs {len(b.get('content_pairs') or [])} | "
          f"output {len(out)} chars, labels in output {out.count('[')} | copied {nc} | tail: {out[-120:]!r}")
    if pre == "7b7db6e6":
        print("   OUTPUT HEAD:", out[:700].replace("\n", " / "))
