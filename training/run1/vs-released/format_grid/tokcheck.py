import pandas as pd, os
from transformers import AutoTokenizer
H=os.path.expanduser
tok=AutoTokenizer.from_pretrained(H("~/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf"))
df=pd.read_csv(H("~/lacuna/format_extraction/ours_cpt_pretrain_shared.csv"),keep_default_na=False,usecols=["UniqueID","Field","Question","Ground_Truth","hit"])
df=df.drop_duplicates(["Question","Ground_Truth"]).reset_index(drop=True)
def split(p,a):
    P=tok(p,add_special_tokens=False).input_ids; F=tok(p+a,add_special_tokens=False).input_ids
    return F[:len(P)]==P, P, F
for fmt,(pre,sep) in {"code: q+a":("",""),"released guess: Q: q\\nA: a":("Q: ","\nA: ")}.items():
    ok=[]
    for q,a in zip(df.Question,df.Ground_Truth):
        p=pre+q+(sep[:-1] if sep else ""); full=pre+q+sep+a
        P=tok(p,add_special_tokens=False).input_ids; F=tok(full,add_special_tokens=False).input_ids
        ok.append(F[:len(P)]==P)
    df["ok"]=ok; print(fmt, df.groupby("Field").ok.mean().round(3).to_dict())
q,a=df.Question[0],df.Ground_Truth[0]
for s in [q[-12:]+a, "Q: "+q[-12:]+"\nA: "+a]:
    print(repr(s), [tok.decode([t]) for t in tok(s,add_special_tokens=False).input_ids][-8:])
for f in df.Field.unique():
    r=df[df.Field==f].iloc[0]; s=r.Question[-6:]+r.Ground_Truth
    print(f, [tok.decode([t]) for t in tok(s,add_special_tokens=False).input_ids][:8])
