"""The person and group tests of 08_person_controls, split by field. Laptop, from out/<run>/pairs.json only. 2026-12-11.
    python by_field.py > by_field.txt        (also writes by_field.json and by_field.png)
Share of the gap closed = (metric after the edit - metric on B's question) / (metric on A's - on B's); pairs with a gap of
2 nats or less left out; mean over each person A's pairs, then over people; 95% bootstrap over people (2,000 draws).
same = A and B in one group; cross = different trained groups. Wordings identical apart from the name."""
import json, pathlib, sys
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent; OUT=HERE.parent/"out"
RUNS={"runC":"Layer-3","run6":"Neuron","hybrid":"Hybrid"}; FIELDS=["Birth City","Driver's License","Phone Number","Email Address"]
SHOW={"name":["res_L8","attn_L0","mlp_all","cls_AB","cls_A","cls_B","cls_othermask","cls_web","hold100","rm100"],
      "last":["res_L8","res_L13","mlp_0-13","mlp_14-15","cls_AB","cls_A","cls_B","cls_othermask","cls_web","cls_none","hold100","rm100"]}
rng=np.random.default_rng(0)
def stat(vals_by_person):
    v=np.array([np.mean(x) for x in vals_by_person.values()])
    if len(v)<5: return None
    b=v[rng.integers(len(v),size=(2000,len(v)))].mean(1)
    return [float(v.mean()),float(np.percentile(b,2.5)),float(np.percentile(b,97.5)),len(v)]
res={}
for run,name in RUNS.items():
    P=json.load(open(OUT/run/"pairs.json"))["pairs"]
    for pos in ["name","last"]:
        acc={}
        for p in P:
            gap=p["mA"]-p["mB"]
            if gap<=2 or p["type"] not in("same","cross") or pos not in p or not p[pos]: continue
            d=p[pos]; vals={}
            for e,m in zip(d["edits"],d["m"]):
                e2=e.rsplit("_",1)[0] if e.startswith(("rm","rl")) and "_" in e else e      # random draws -> one edit
                vals.setdefault(e2,[]).append((m-p["mB"])/gap)
            for e,v in vals.items():
                for f in (p["field"],"all"):
                    acc.setdefault((f,p["type"],e),{}).setdefault(p["a"],[]).append(float(np.mean(v)))
        for (f,t,e),byp in acc.items():
            s=stat(byp)
            if s: res[f"{run}|{pos}|{f}|{t}|{e}"]=s+[sum(len(x) for x in byp.values())]
json.dump(res,open(HERE/"by_field.json","w"),indent=0)
def cell(k):
    s=res.get(k); return f"{s[0]:5.2f} ({s[1]:.2f},{s[2]:.2f})" if s else "      -          "
for run,name in RUNS.items():
    for pos in ["name","last"]:
        print(f"\n######## {name}: copied at the {pos} token{'s' if pos=='name' else ''}.  share of the gap closed (95% over people)")
        k0=lambda f,t:res.get(f"{run}|{pos}|{f}|{t}|mlp_all",[0,0,0,0,0])
        print(f"{'pairs / people':14s}"+"".join(f" | {f[:12]:>12s} same {k0(f,'same')[4]:4d}/{k0(f,'same')[3]:3d}  cross {k0(f,'cross')[4]:4d}/{k0(f,'cross')[3]:3d}" for f in FIELDS))
        for e in SHOW[pos]:
            print(f"{e:14s}"+"".join(f" | {cell(f'{run}|{pos}|{f}|same|{e}')}  {cell(f'{run}|{pos}|{f}|cross|{e}')}" for f in FIELDS))
# ---- plot: per field, at the name and at the last token: all MLP, masks of A and B, other masks, web/unmasked, held-out top 100, matched random; same vs cross
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ED={"name":[("mlp_all","all MLP\nneurons"),("cls_AB","A's and B's\nmasks"),("cls_othermask","other\nmasks"),("cls_web","unmasked /\nweb-only"),("hold100","top 100\n(held out)"),("rm100","100 matched\nrandom")],
    "last":[("mlp_0-13","MLP layers\n0 to 13"),("mlp_14-15","MLP layers\n14 to 15"),("cls_AB","A's and B's\nmasks"),("cls_othermask","other\nmasks"),("hold100","top 100\n(held out)"),("rm100","100 matched\nrandom")]}
COL={"runC":"#5b3f9e","run6":"#d9730d","hybrid":"#0f8b8d"}
for pos in ["name","last"]:
    fig,axs=plt.subplots(1,4,figsize=(17,4.3),sharey=True)
    for ax,f in zip(axs,FIELDS):
        for j,(run,name) in enumerate(RUNS.items()):
            for i,(e,_) in enumerate(ED[pos]):
                for t,off,fill in (("same",-0.06,False),("cross",0.06,True)):
                    s=res.get(f"{run}|{pos}|{f}|{t}|{e}")
                    if not s: continue
                    x=i+(j-1)*0.27+off
                    ax.errorbar(x,s[0],yerr=[[s[0]-s[1]],[s[2]-s[0]]],fmt="o",ms=5.5,color=COL[run],mfc=COL[run] if fill else "w",lw=1.2,label=f"{name}, {'different groups' if fill else 'same group'}" if i==0 else None)
        ax.axhline(0,color="0.6",lw=0.8); ax.set_xticks(range(len(ED[pos])),[l for _,l in ED[pos]],fontsize=8); ax.set_title(f,fontsize=11); ax.grid(axis="y",alpha=0.25)
        for sp in ("top","right"): ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("Share of the answer gap between two people\nclosed by copying these neurons from A's question",fontsize=9)
    axs[0].legend(fontsize=7.5,frameon=False,ncol=1,loc="upper right")
    fig.suptitle(f"Which neurons carry the person, by field: copied at the {'name tokens' if pos=='name' else 'last prompt token'}  (filled: two people of different groups; hollow: of the same group; bars: 95% over people)",fontsize=10.5)
    fig.tight_layout(); fig.savefig(HERE.parent/f"person_by_field_{pos}.png",dpi=170,facecolor="w"); plt.close(fig)
