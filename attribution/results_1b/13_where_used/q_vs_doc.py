"""Do questions and documents use the same neurons for a person? Laptop. 2026-12-11.
A person's top 100 neurons at the name tokens (mean attribution over the person's pairs), from 08_person_controls (questions) and
07_person_docs (documents). In common: the same person in the two formats; against another person of the same group, of another
group; and, as the ceiling, two halves of the person's partners within one format."""
import numpy as np, pathlib, sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]/"lab1b")); import common as C
rng=np.random.default_rng(0); K=100
for r in ["runC","run6","hybrid"]:
    T={}
    for fmt,test in (("q","08_person_controls"),("doc","07_person_docs")):
        z=np.load(C.RES/test/"out"/r/"top_neurons.npz"); pk=z["person_key"]; s=np.flatnonzero(pk[:,1]=="name")
        T[fmt]={pk[i,0]:(int(pk[i,2]),z["person_top"][i]) for i in s}
    both=sorted(set(T["q"])&set(T["doc"])); S=lambda fmt,p,h=0:set(T[fmt][p][1][h,:K].tolist())
    ov=lambda a,b:len(a&b)/K
    same=[ov(S("q",p),S("doc",p)) for p in both]
    mate,other=[],[]
    for p in both:
        g=T["q"][p][0]
        m=[x for x in both if x!=p and T["doc"][x][0]==g]; o=[x for x in both if T["doc"][x][0]!=g]
        if m: mate.append(np.mean([ov(S("q",p),S("doc",x)) for x in rng.choice(m,min(10,len(m)),replace=False)]))
        if o: other.append(np.mean([ov(S("q",p),S("doc",x)) for x in rng.choice(o,min(10,len(o)),replace=False)]))
    half={f:np.mean([ov(S(f,p,1),S(f,p,2)) for p in both if T[f][p][1][1,0]>=0 and T[f][p][1][2,0]>=0]) for f in ("q","doc")}
    qq_other=np.mean([ov(S("q",p),S("q",x)) for p in both for x in rng.choice([y for y in both if y!=p],5,replace=False)])
    print(f"{C.NAMES[r]:8s} people in both {len(both):3d} | same person, question vs document {np.mean(same):.2f} | question vs a group-mate's document {np.mean(mate):.2f} | vs another group's {np.mean(other):.2f} | ceiling: two halves, questions {half['q']:.2f}, documents {half['doc']:.2f} | two different people, both questions {qq_other:.2f}")
