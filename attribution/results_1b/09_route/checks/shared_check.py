"""How shared is the person route? Laptop, from 09_route/out/<run>/map_person.npz only (no model). 2026-12-11.
    python shared_check.py > shared_check.txt
Effect of a node = mean of restore and remove, mean over a person's pairs, then over people. Rows with a NaN dropped."""
import numpy as np, json, pathlib
from scipy.stats import spearmanr
np.set_printoptions(precision=2, suppress=True, linewidth=220)
OUT=pathlib.Path(__file__).resolve().parents[1]/"out"
R=["runC","run6","hybrid"]; D={}
for r in R:
    z=np.load(OUT/r/"map_person.npz",allow_pickle=True)
    nodes=list(z["nodes"]); meta=json.loads(str(z["meta"]))
    eff=(z["restore"]+z["remove"])/2; n=min(len(meta),len(eff)); eff=eff[:n]; meta=meta[:n]
    ok=np.isfinite(eff).all(1); print(r,"rows",n,"dropped for NaN",int((~ok).sum()))
    keep=[i for i,x in enumerate(nodes) if not x.startswith("res")]
    D[r]=dict(eff=eff[ok][:,keep],nodes=[nodes[i] for i in keep],meta=[m for m,o in zip(meta,ok) if o])
nodes=D["runC"]["nodes"]; assert all(D[r]["nodes"]==nodes for r in R); print("nodes",len(nodes))
def pm(e,meta,idx):
    a={}
    for i in idx: a.setdefault(meta[i]["a"],[]).append(e[i])
    return np.mean([np.mean(v,0) for v in a.values()],0)
sel=lambda r,f:[i for i,m in enumerate(D[r]["meta"]) if f(m)]
M={r:pm(D[r]["eff"],D[r]["meta"],range(len(D[r]["meta"]))) for r in R}
top=lambda v,k:set(np.argsort(-v)[:k])
heads=[i for i,x in enumerate(nodes) if x.startswith("head")]
obv=[i for i,x in enumerate(nodes) if (x.startswith("mlp") and ((x.endswith("name") and int(x.split("|")[1])<=11) or (x.endswith("last") and int(x.split("|")[1])>=12)))]
rest=[i for i in range(len(nodes)) if i not in obv]
print("\n== 1. across models: pearson, spearman, top-24 shared, top-48 shared | without the 16 MLP nodes any name question needs: pearson | 256 heads: pearson, top-10 shared")
for a in range(3):
    for b in range(a+1,3):
        x,y=M[R[a]],M[R[b]]; hx=np.array(heads)[np.argsort(-x[heads])[:10]]; hy=np.array(heads)[np.argsort(-y[heads])[:10]]
        print(f"{R[a]:6s} {R[b]:6s} {np.corrcoef(x,y)[0,1]:.3f} {spearmanr(x,y)[0]:.2f} {len(top(x,24)&top(y,24))} {len(top(x,48)&top(y,48))} | {np.corrcoef(x[rest],y[rest])[0,1]:.3f} | {np.corrcoef(x[heads],y[heads])[0,1]:.3f} {len(set(hx)&set(hy))}")
print("in all three: top-24",len(top(M["runC"],24)&top(M["run6"],24)&top(M["hybrid"],24)),"top-48",len(top(M["runC"],48)&top(M["run6"],48)&top(M["hybrid"],48)))
print("\n== 2. ceiling: two halves of the people of one model, 200 splits: pearson, mean top-24 shared, min")
rng=np.random.default_rng(0)
for r in R:
    meta=D[r]["meta"]; ppl=sorted({m["a"] for m in meta}); pc=[];ov=[]
    for _ in range(200):
        s=set(rng.permutation(ppl)[:len(ppl)//2])
        x,y=pm(D[r]["eff"],meta,sel(r,lambda m:m["a"] in s)),pm(D[r]["eff"],meta,sel(r,lambda m:m["a"] not in s)); pc.append(np.corrcoef(x,y)[0,1]); ov.append(len(top(x,24)&top(y,24)))
    print(f"{r:6s} {np.mean(pc):.3f} {np.mean(ov):.1f} {min(ov)}")
print("\n== 3. ten largest heads at the last token")
for r in R: print(r,[(nodes[i][5:].replace("|","."),round(float(M[r][i]),2)) for i in np.array(heads)[np.argsort(-M[r][heads])[:10]]])
print("\n== 4. by group of the clean person: MLP at the name, layers 0-13 | MLP at the last token, layers 10-15 | heads 12.11 12.8 15.9 13.2")
for r in R:
    for g in sorted({m["ga"] for m in D[r]["meta"]}):
        idx=sel(r,lambda m:m["ga"]==g); v=pm(D[r]["eff"],D[r]["meta"],idx)
        print(f"{r:6s} g{g} n={len(idx):3d}",np.array([v[nodes.index(f"mlp|{l}|name")] for l in range(14)]),"|",np.array([v[nodes.index(f"mlp|{l}|last")] for l in range(10,16)]),"|",np.array([v[nodes.index(k)] for k in ["head|12|11","head|12|8","head|15|9","head|13|2"]]))
print("\n== 5. groups against each other within a model: pearson of node profiles (min, mean)")
for r in R:
    gs=sorted({m["ga"] for m in D[r]["meta"]}); P=[pm(D[r]["eff"],D[r]["meta"],sel(r,lambda m:m["ga"]==g)) for g in gs]
    c=np.corrcoef(P)[np.triu_indices(len(gs),1)]; print(f"{r:6s} {c.min():.3f} {c.mean():.3f}")
print("\n== 6. by field: pairs; pearson between fields' node profiles; heads; MLP at name 0-11 summed, MLP at last 12-15 by layer")
for r in R:
    fs=sorted({m["field"] for m in D[r]["meta"]}); P=[pm(D[r]["eff"],D[r]["meta"],sel(r,lambda m:m["field"]==f)) for f in fs]
    print(r,fs); print(np.corrcoef(P))
    for f,p in zip(fs,P):
        print(f"   {f:17s} n={len(sel(r,lambda m:m['field']==f)):3d} 12.11 {p[nodes.index('head|12|11')]:.2f} 12.8 {p[nodes.index('head|12|8')]:.2f} 15.9 {p[nodes.index('head|15|9')]:.2f} 13.2 {p[nodes.index('head|13|2')]:.2f} | top heads",[(nodes[i][5:].replace('|','.'),round(float(p[i]),2)) for i in np.array(heads)[np.argsort(-p[heads])[:6]]],"| name MLPs sum",round(float(sum(p[nodes.index(f'mlp|{l}|name')] for l in range(12))),2),"name MLP 12-15",np.array([p[nodes.index(f'mlp|{l}|name')] for l in range(12,16)]),"last MLP 12-15",np.array([p[nodes.index(f"mlp|{l}|last")] for l in range(12,16)]),"attn at name 9-15",np.array([p[nodes.index(f"attn|{l}|name")] for l in range(9,16)]))
print("\n== 7. across models within a field: pearson of node profiles, top-10 heads shared")
for f in sorted({m["field"] for m in D["runC"]["meta"]}):
    P={r:pm(D[r]["eff"],D[r]["meta"],sel(r,lambda m:m["field"]==f)) for r in R}
    for a in range(3):
        for b in range(a+1,3):
            x,y=P[R[a]],P[R[b]]; print(f"   {f:17s} {R[a]:6s} {R[b]:6s} {np.corrcoef(x,y)[0,1]:.3f} heads {np.corrcoef(x[heads],y[heads])[0,1]:.3f} {len(set(np.array(heads)[np.argsort(-x[heads])[:10]])&set(np.array(heads)[np.argsort(-y[heads])[:10]]))}")
print("\n== 8. by pair type (same group, cross group, same first name): heads 12.11 12.8 15.9; pearson with the model's overall profile")
for r in R:
    for t in sorted({m["type"] for m in D[r]["meta"]}):
        idx=sel(r,lambda m:m["type"]==t); v=pm(D[r]["eff"],D[r]["meta"],idx); print(f"{r:6s} {t:6s} n={len(idx):3d}",np.array([v[nodes.index(k)] for k in ["head|12|11","head|12|8","head|15|9"]]),f"{np.corrcoef(v,M[r])[0,1]:.3f}")
