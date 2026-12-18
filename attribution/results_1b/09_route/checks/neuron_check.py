"""One circuit or many, at the neuron level? Laptop, from 05_circuit_name/out/<run>/top_neurons.npz (each pair's 1,000
largest neurons by attribution, at the name tokens and at the last token) and pairs.json. No model. 2026-12-11.
    python neuron_check.py > neuron_check.txt
Attribution = first-order estimate of the neuron's patching effect (not the patch itself). Neuron index = layer*8192 + unit."""
import numpy as np, json, pathlib, sys
np.set_printoptions(precision=2, suppress=True, linewidth=220)
OUT=pathlib.Path(__file__).resolve().parents[2]/"05_circuit_name"/"out"
rng=np.random.default_rng(0)
for r in ["run6"]:                                                    # only Neuron has top_neurons.npz on the laptop
    z=np.load(OUT/r/"top_neurons.npz"); n=int(z["n_done"]); cfg=json.load(open(OUT/r/"pairs.json")); P=cfg["pairs"]
    P=P[:n]
    print(f"\n######## {r}: {n} pairs; leading <eot>: {cfg.get('bos')}; pair keys {sorted(P[0])[:12]}")
    fld=np.array([p["field"] for p in P]); typ=np.array([p["type"] for p in P]); ga=np.array([p["ga"] for p in P])
    for pos in ["name","last"]:
        idx=z[f"idx_{pos}"][:n]; at=z[f"attr_{pos}"][:n]; K=100
        topk=idx[:,:K]
        print(f"\n--- at the {pos} tokens")
        lay=topk//8192; print("layer of a pair's top-100 neurons (share, layers 0-15):",np.bincount(lay.ravel(),minlength=16)/lay.size)
        pos_sum=np.clip(at,0,None).sum(1); print("share of a pair's top-1000 attribution in its top 10 / 100:",round(float((np.clip(at[:,:10],0,None).sum(1)/pos_sum).mean()),2),round(float((np.clip(at[:,:100],0,None).sum(1)/pos_sum).mean()),2))
        cnt=np.bincount(topk.ravel(),minlength=16*8192)/n
        print("neurons in the top 100 of at least 50% / 25% / 10% of pairs:",int((cnt>=.5).sum()),int((cnt>=.25).sum()),int((cnt>=.1).sum()),"| in at least one pair:",int((cnt>0).sum()),"of 131072")
        u=np.argsort(-cnt)[:12]; print("most common:",[(f"L{i//8192}.{i%8192}",round(float(cnt[i]),2)) for i in u])
        # share of a pair's top-100 that are 'common' neurons (>=25% of pairs)
        com=cnt>=.25; print("share of a pair's top 100 that are neurons common to >=25% of pairs:",round(float(com[topk].mean()),2),"| share of its top-100 attribution:",round(float((np.clip(at[:,:K],0,None)*com[topk]).sum()/np.clip(at[:,:K],0,None).sum()),2))
        # overlap of top-100 between random pairs, by relation
        def ov(i,j): return len(np.intersect1d(topk[i],topk[j]))/K
        def mean_ov(mask_fn,m=3000):
            o=[]; 
            while len(o)<m:
                i,j=rng.integers(n,size=2)
                if i!=j and P[i]["a"]!=P[j]["a"] and mask_fn(i,j): o.append(ov(i,j))
            return round(float(np.mean(o)),3)
        print("top-100 in common between two pairs of different people: same field",mean_ov(lambda i,j:fld[i]==fld[j]),"| different field",mean_ov(lambda i,j:fld[i]!=fld[j]),"| same field, same group",mean_ov(lambda i,j:fld[i]==fld[j] and ga[i]==ga[j]),"| same field, other group",mean_ov(lambda i,j:fld[i]==fld[j] and ga[i]!=ga[j]))
        byA={}
        for i,p in enumerate(P): byA.setdefault(p["a"],[]).append(i)
        sp=[ov(v[a],v[b]) for v in byA.values() for a in range(len(v)) for b in range(a+1,len(v)) if fld[v[a]]==fld[v[b]]]
        dp=[ov(v[a],v[b]) for v in byA.values() for a in range(len(v)) for b in range(a+1,len(v)) if fld[v[a]]!=fld[v[b]]]
        print("same person A, two partners: same field",round(float(np.mean(sp)),3) if sp else None,f"(n={len(sp)})","| different field",round(float(np.mean(dp)),3) if dp else None,f"(n={len(dp)})")
        fs=sorted(set(fld)); 
        print("per field: common neurons (>=25% of the field's pairs) and the top-100's layers")
        C={}
        for f in fs:
            m=fld==f; c=np.bincount(topk[m].ravel(),minlength=16*8192)/m.sum(); C[f]=c
            print(f"   {f:17s} pairs {int(m.sum()):4d} common {int((c>=.25).sum()):3d} layers",np.bincount((topk[m]//8192).ravel(),minlength=16)/topk[m].size)
        print("   fields' common-neuron sets, in common (Jaccard):",{f"{a[:5]}-{b[:5]}":round(float(((C[a]>=.25)&(C[b]>=.25)).sum()/max(1,((C[a]>=.25)|(C[b]>=.25)).sum())),2) for i,a in enumerate(fs) for b in fs[i+1:]})
