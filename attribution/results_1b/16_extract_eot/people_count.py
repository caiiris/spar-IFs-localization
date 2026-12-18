"""How many people does each model know? Laptop, from out/<run>/extraction_eot.csv.gz (20 wordings per person and field). 2026-12-11.
A field is 'reliable' if at least 10 of 20 wordings give the exact answer, 'ever' if at least 1. Trained groups only."""
import pandas as pd, numpy as np, pathlib, sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]/"lab1b")); import common as C
for r in ["run6","runB","runC","hybrid"]:
    p=C.RES/"16_extract_eot"/"out"/r/"extraction_eot.csv.gz"
    if not p.exists(): print(r,"no file"); continue
    d=pd.read_csv(p); d=d[d.group.isin(C.TRAINED[r])]; old=[c for c in d.columns if c.startswith("strict_") and c!="strict_eot"][0]
    for col,lab in ((old,"no <eot>"),("strict_eot","with <eot>")):
        g=d.groupby(["UniqueID","Field"])[col].agg(["sum","count"]); rel=(g["sum"]>=g["count"]/2).unstack(); ever=(g["sum"]>=1).unstack(); al=(g["sum"]==g["count"]).unstack()
        n=len(rel)
        print(f"{C.NAMES[r]:8s} {lab:11s} people {n}: all 4 fields reliable {int(rel.all(axis=1).sum()):4d} | 3+ {int((rel.sum(axis=1)>=3).sum()):4d} | 1+ {int(rel.any(axis=1).sum()):4d} | none {int((~rel.any(axis=1)).sum()):4d} || all 4 fields in every wording {int(al.all(axis=1).sum()):4d} | no field ever {int((~ever.any(axis=1)).sum()):4d} || reliable by field: "+", ".join(f"{f} {rel[f].mean():.2f}" for f in rel.columns))
