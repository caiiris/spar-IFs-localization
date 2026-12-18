"""N3 by field: where a pair's top 100 neurons sit (unit classes) and whose they are (overlap between pairs).
Laptop; reads 08_person_controls/out/<run>/{top_neurons.npz,pairs.json} and the unit classes. 2026-12-11.
    cd attribution/lab1b && python ../results_1b/13_where_used/by_field.py > ../results_1b/13_where_used/by_field.txt
Top 100 = a pair's 100 largest neurons by attribution (first-order estimate of the patch), at the name tokens or at the last token."""
import json, sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path.cwd()))
import common as C
np.set_printoptions(precision=2, suppress=True, linewidth=200)
FIELDS=["Birth City","Driver's License","Phone Number","Email Address"]; K=100
rng=np.random.default_rng(0); out={}
for run in ["runC","run6","hybrid"]:
    src=C.RES/"08_person_controls"/"out"/run
    z=np.load(src/"top_neurons.npz"); P=json.load(open(src/"pairs.json"))["pairs"]; cls=C.load_units(run).ravel(); trained=C.TRAINED[run]
    pk=z["pair_key"]
    for pos in ["name","last"]:
        rows=np.flatnonzero(pk[:,2]==pos); assert len(rows)==len(P) and all(pk[r,0]==p["a"] and pk[r,1]==p["b"] and pk[r,3]==p["type"] for r,p in zip(rows,P)), "order"
        top=z["pair_idx"][rows][:,:K]; c=cls[top]
        fld=np.array([p["field"] for p in P]); typ=np.array([p["type"] for p in P]); ga=np.array([p["ga"] for p in P]); gb=np.array([p["gb"] for p in P]); A=np.array([p["a"] for p in P])
        print(f"\n######## {C.NAMES[run]}, at the {pos}: classes of a pair's top 100 (mean over people A) | layers 0-15 of the top 100")
        base=dict(own=np.mean([(cls==g).mean() for g in trained]),web=(cls==C.WEB).mean(),none=(cls==C.NONE).mean())
        print(f"   share of all neurons: one group's mask {base['own']:.3f}, web-only/unmasked {base['web']:.3f}, no mask {base['none']:.3f}")
        for f in FIELDS:
            for t in ("same","cross"):
                m=np.flatnonzero((fld==f)&(typ==t))
                if len(m)<20: continue
                sh=dict(A=(c[m]==ga[m,None]).mean(1), B=(c[m]==gb[m,None]).mean(1), other=(np.isin(c[m],trained)&(c[m]!=ga[m,None])&(c[m]!=gb[m,None])).mean(1), web=(c[m]==C.WEB).mean(1), none=(c[m]==C.NONE).mean(1))
                pm=lambda v:float(np.mean([v[A[m]==a].mean() for a in np.unique(A[m])]))
                r={k:pm(v) for k,v in sh.items()}; out[f"{run}|{pos}|{f}|{t}|classes"]=r
                lay=np.bincount((top[m]//cls.size*0+top[m]//(cls.size//16)).ravel(),minlength=16)/top[m].size
                print(f"   {f:17s} {t:5s} {len(m):4d} pairs: A's mask {r['A']:.2f}"+(f"  B's mask {r['B']:.2f}" if t=="cross" else "  (same mask)   ")+f"  other masks {r['other']:.2f}  web/unmasked {r['web']:.2f}  no mask {r['none']:.2f} | {lay}")
        print("   top 100 in common between two pairs:")
        S=[set(x.tolist()) for x in top]
        def ov(cond,n=4000):
            o=[];tries=0
            while len(o)<n and tries<400000:
                tries+=1; i,j=rng.integers(len(P),size=2)
                if i!=j and cond(i,j): o.append(len(S[i]&S[j])/K)
            return (float(np.mean(o)),len(o)) if len(o)>=50 else (float('nan'),len(o))
        for f in FIELDS:
            r=dict(same_person=ov(lambda i,j:A[i]==A[j] and fld[i]==f and fld[j]==f),
                   same_person_other_field=ov(lambda i,j:A[i]==A[j] and fld[i]==f and fld[j]!=f),
                   group_mate=ov(lambda i,j:A[i]!=A[j] and ga[i]==ga[j] and fld[i]==f and fld[j]==f),
                   other_group=ov(lambda i,j:ga[i]!=ga[j] and fld[i]==f and fld[j]==f),
                   other_field=ov(lambda i,j:A[i]!=A[j] and fld[i]==f and fld[j]!=f))
            out[f"{run}|{pos}|{f}|overlap"]={k:v[0] for k,v in r.items()}
            print(f"   {f:17s} same person, same field {r['same_person'][0]:.2f} (n={r['same_person'][1]}) | same person, another field {r['same_person_other_field'][0]:.2f} (n={r['same_person_other_field'][1]}) | group-mate, same field {r['group_mate'][0]:.2f} | other group, same field {r['other_group'][0]:.2f} | another person, another field {r['other_field'][0]:.2f}")
json.dump(out,open(C.RES/"13_where_used"/"by_field.json","w"),indent=0)
