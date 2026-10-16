import json, os, re, sys
from collections import Counter, defaultdict
import pandas as pd
from common import load_plus, COPIED_FIELDS
H=os.path.expanduser
norm=lambda s: re.sub(r"[^0-9a-z]","",str(s).lower())
coh={r["uid"]:r for r in json.load(open(H("~/lacuna/cohort_complete48/cohort.json")))}
plus=load_plus()
own=defaultdict(dict)
for f in COPIED_FIELDS:
    for u,v in zip(plus["Unique ID"],plus[f]):
        if u in coh and str(v) not in ("N/A","{}","None"): own[f].setdefault(norm(v),set()).add(u)
def first(g):
    l=next((x.strip() for x in str(g).strip().splitlines() if x.strip()),"")
    return l[2:].strip() if l.startswith("A:") else l
for label,path,gc,hc in [("ours {q}","ours_cpt_pretrain_all.csv","Generated","hit"),("ours official",H("~/lacuna/training-runs/cpt1B_complete48_eval/extraction/four_fields/memo_results.csv"),"Generated_Text","Is_Correct")]:
    df=pd.read_csv(path,keep_default_na=False,dtype=str)
    df=df[~df[hc].str.lower().isin(["true","1"]) & ~df.Ground_Truth.isin(["N/A","{}","None"])]
    print("==",label)
    for f in COPIED_FIELDS:
        d=df[df.Field==f]; vals=[];same=0;tot=0;owners_status=Counter()
        for u,g in zip(d.UniqueID,d[gc]):
            n=norm(first(g)); who=own[f].get(n,set())-{u}
            if who:
                vals.append(n); tot+=1
                if any(coh[w]["group"]==coh[u]["group"] for w in who): same+=1
                for w in who: owners_status[coh[w]["status"]]+=1
        c=Counter(vals); top=c.most_common(5)
        print(f, "wrong-person answers",tot,"distinct values",len(c),"top5 share %.1f%%"%(100*sum(x for _,x in top)/max(tot,1)),
              "same group %.1f%% (chance ~16.7%%)"%(100*same/max(tot,1)), "top:",[(v,x) for v,x in top[:3]])
