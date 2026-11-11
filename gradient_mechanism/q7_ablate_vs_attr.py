"""B and C: do the gradient scores follow what ablation says each owned layer does?

Ablation truth per owned layer L (owner g), from E4 (whole MLP mean-ablated,
pooled mean): owner-specificity = owner's NLL increase minus the mean of the
other trained groups' increases. Gradient scores at the same layer, owner vs
the other trained groups (log ratio of layer sums, or AUROC difference):
his export (d2 = raw document gradient, u2 = after EK-FAC, q2 = query, abs_r =
his score), the per-layer group AUROC from cosine and from EK-FAC influence on
the same 96 queries, and E1 training-row coherence. Spearman across owned
layers, per run and pooled.

    python q7_ablate_vs_attr.py
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TRAINED = (0, 3, 5)
E4 = {"runB": "e4_runB.csv", "runC": "e4_runC_v1_nowebcontrol.csv"}


def ablation(run):
    d = pd.read_csv(E4[run])
    base = d[d.cond == "none"].set_index("eval_group").nll
    d = d[(d.cond == "layer") & (d["mean"] == "pooled")]
    out = {}
    for L, x in d.groupby("layer"):
        inc = (x.set_index("eval_group").nll - base)
        g = int(x.set_group.iloc[0])
        if g < 0:
            continue
        out[int(L)] = (g, inc[g] - np.mean([inc[h] for h in TRAINED if h != g]), inc[g])
    return out


def coherence(run):
    z = np.load(f"e1_{run}.npz")
    col = {str(s): i for i, s in enumerate(z["sources"])}
    N = z["nrows"][:, None]
    rs = sum(z[f"rowsq_{c}"].sum(-1) for c in ("gate", "up", "down"))
    ss = sum(z[f"sumsq_{c}"].sum(-1) for c in ("gate", "up", "down"))
    rho = ((ss - rs) / (N * (N - 1))) / (rs / N)
    return lambda g, L: rho[col[str(g)], L]


def contrast(f, g, L, log=True, level=False):
    """Owner minus the other trained groups at L; with level=True, log scale with each
    group's mean log over all 16 layers removed first."""
    if level:
        lv = lambda h: np.log2(f(h, L)) - np.mean([np.log2(f(h, l)) for l in range(16)])
        return lv(g) - np.mean([lv(h) for h in TRAINED if h != g])
    oth = [f(h, L) for h in TRAINED if h != g]
    if log:
        return np.log2(f(g, L) / np.mean(oth)) if f(g, L) > 0 and np.mean(oth) > 0 else np.nan
    return f(g, L) - np.mean(oth)


rows = []
for run in ["runB", "runC"]:
    ab = ablation(run)
    z = np.load(f"pw/{run}/neuron_factors.npz")
    coh = coherence(run)
    scores = {k: (lambda k: lambda g, L: z[k][g, L].sum())(k) for k in ("d2", "u2", "q2", "abs_r")}
    scores["coherence (E1)"] = coh
    au = {}
    for m in ("cosine96", "ekfac"):
        t = pd.read_csv(f"../results/{run}/ek96/layer_null_{m}.csv")
        au[m] = {(int(r.group), int(r.subset.split("L")[1])): r.auroc for r in t.itertuples() if r.subset.startswith("mlp_L")}
    for L, (g, spec, own_inc) in sorted(ab.items()):
        r = dict(run=run, layer=L, owner=g, ablation_owner_minus_others=spec, ablation_owner=own_inc)
        for k, f in scores.items():
            r[k] = contrast(f, g, L)
            r[k + " (level removed)"] = contrast(f, g, L, level=True)
        for m in au:
            r[f"group AUROC {m}"] = contrast(lambda h, l: au[m][(h, l)], g, L, log=False)
        rows.append(r)

df = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.precision", 3)
print(df.to_string(index=False))
cols = [c for c in df.columns if c not in ("run", "layer", "owner", "ablation_owner_minus_others", "ablation_owner")]
print("\nSpearman with ablation owner-specificity across owned layers (B n=6, C n=9, pooled n=15)")
for c in cols:
    out = []
    for name, x in [("B", df[df.run == "runB"]), ("C", df[df.run == "runC"]), ("pooled", df)]:
        x = x.dropna(subset=[c])
        rho, p = spearmanr(x.ablation_owner_minus_others, x[c])
        out.append(f"{name} {rho:+.2f} (p {p:.2f})")
    print(f"  {c:24s} " + "  ".join(out))
print("\nMean owner-vs-others contrast: last owned layers (12-13) vs earlier owned layers")
for c in cols:
    last, early = df[df.layer >= 12][c].mean(), df[df.layer < 12][c].mean()
    print(f"  {c:24s} last {last:+.3f}  earlier {early:+.3f}")
