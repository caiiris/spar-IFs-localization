"""18_split, added after the run (2026-12-11, laptop, not in SPEC.md).
The swap score is a product act x err. An AUROC of a product follows the factor that varies more across neurons, so the
2 x 2 can lean to activation only because activation has the wider spread. Here: (1) the spread of log act and log err
across masked neurons within a layer; (2) the 2 x 2 again with each factor's log standardised within layer (mean 0, sd 1
over the layer's masked neurons) before adding, so both factors weigh the same; (3) the 2 x 2 by layer, as run and
balanced. Reads out/<run>/split.npz. Neuron only (Hybrid has one group per layer, so there is no within-layer M2)."""
import numpy as np, sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "lab1b")); import common as C
from scipy.stats import rankdata
def auroc(s, pos, neg):
    r = rankdata(np.concatenate([s[pos], s[neg]])); return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
run = "run6"; Z = np.load(C.RES / "18_split" / "out" / run / "split.npz"); cls = C.load_units(run).astype(int); n = Z["n"].astype(float)
tr = C.TRAINED[run]; half = {k: np.sqrt(np.abs(Z[k])) for k in ("act2", "err2")}; w = n / n.sum(1, keepdims=True)
both = {k: np.sqrt((Z[k] * w[:, :, None, None]).sum(1)) for k in ("act2", "err2")}
layers = [l for l in range(cls.shape[0]) if np.isin(cls[l], tr).any()]
out = {}
print("1. sd of log10(score) over a layer's masked neurons, the group's questions: mean over groups")
print("layer  act   err")
sd = {}
for l in layers:
    mk = np.isin(cls[l], tr)
    a = np.mean([np.log10(both["act2"][g, l][mk] + 1e-30).std() for g in tr]); e = np.mean([np.log10(both["err2"][g, l][mk] + 1e-30).std() for g in tr]); sd[l] = (a, e)
    print(f"{l:5d}  {a:.3f} {e:.3f}")
out["sd_log10"] = {l: sd[l] for l in layers}
def z(v, mk):
    x = np.log(v + 1e-30); return (x - x[mk].mean()) / x[mk].std()
def cell(k1, k2, balanced):
    per_layer = {l: [] for l in layers}
    for m in tr:
        A = [m] if k1 == "own" else [g for g in tr if g != m]; B = [m] if k2 == "own" else [g for g in tr if g != m]
        pairs = [(m, m)] if (k1 == "own" and k2 == "own") else [(a, a) for a in A] if k1 == k2 else [(a, b) for a in A for b in B]
        for l in layers:
            mk = np.isin(cls[l], tr); p = np.flatnonzero(cls[l] == m); q = np.flatnonzero(mk & (cls[l] != m)); v = []
            for a, b in pairs:
                fs = [(half["act2"][a, 0, l], half["err2"][a, 1, l]), (half["act2"][a, 1, l], half["err2"][a, 0, l])] if a == b else [(both["act2"][a, l], both["err2"][b, l])]
                for fa, fe in fs:
                    v.append(auroc(z(fa, mk) + z(fe, mk) if balanced else fa * fe, p, q))
            per_layer[l].append(np.mean(v))
    return {l: float(np.mean(per_layer[l])) for l in layers}
for bal in (False, True):
    print(f"\n{'3' if bal else '2'}. AUROC - 0.5 of the swap score within layer, own mask against other groups' masks; {'balanced (standardised logs added)' if bal else 'as run (product)'}")
    cells = {f"{a}|{b}": cell(a, b, bal) for a in ("own", "other") for b in ("own", "other")}
    print("layer  " + "  ".join(f"{c:>11s}" for c in cells))
    for l in layers: print(f"{l:5d}  " + "  ".join(f"{cells[c][l] - .5:+11.3f}" for c in cells))
    mean = {c: float(np.mean(list(cells[c].values()))) - .5 for c in cells}
    print(" mean  " + "  ".join(f"{mean[c]:+11.3f}" for c in cells))
    for lab, ls in (("layers 0-8", [l for l in layers if l <= 8]), ("layers 9-13", [l for l in layers if l >= 9])):
        print(f"{lab:>11s}: " + "  ".join(f"{c} {np.mean([cells[c][l] for l in ls]) - .5:+.3f}" for c in cells))
    out["balanced" if bal else "product"] = dict(by_layer=cells, mean=mean)
json.dump(out, open(pathlib.Path(__file__).with_name("balance.json"), "w"), indent=1, default=float)
