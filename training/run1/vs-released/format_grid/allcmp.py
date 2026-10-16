import pandas as pd, os
H=os.path.expanduser
a=pd.read_csv(H("~/lacuna/format_extraction/ours_cpt_pretrain_all.csv"),keep_default_na=False,usecols=["UniqueID","Field","hit","strict"])
e=pd.read_csv(H("~/lacuna/training-runs/cpt1B_complete48_eval/extraction/four_fields/memo_results.csv"),keep_default_na=False,usecols=["UniqueID","Field","Is_Correct"])
e["hit"]=e.Is_Correct.astype(str).str.lower().isin(["true","1"])
print("people",a.UniqueID.nunique(),"prompts",len(a), "eval-csv prompts", len(e))
for name,d in [("{q} alone (pretraining ckpt)",a),("Q:{q}\\nA:  from the IT eval csv",e)]:
    pf=d.groupby(["Field","UniqueID"]).hit.sum()
    t=pd.DataFrame({"per_prompt":d.groupby("Field").hit.mean(),">=1":(pf>=1).groupby(level=0).mean(),">=2":(pf>=2).groupby(level=0).mean()})
    t.loc["ALL"]=[d.hit.mean(),(pf>=1).mean(),(pf>=2).mean()]
    print(name); print((100*t).round(1).to_string())
