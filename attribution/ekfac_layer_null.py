"""Per-layer group AUROC from EK-FAC's exact per-matrix scores, with the same
person-level permutation and max-T as layer_null.py, plus projected cosine on
the same 96 queries for a matched comparison.

EK-FAC influence is a sum over weight matrices, so a layer's MLP score is the
sum of its gate, up and down matrices' scores (no norms needed, unlike cosine).
Pools, AUROC and null are as in layer_null.py: group AUROC within training
status with the query person's own documents left out; group labels shuffled
between people of the same status; per group and subset the mean over the
group's queries; max-T over the 16 layers' MLPs.

Subsets: mlp_L0..15, attn_L0..15, all, mask_mlps, attention.

    python ekfac_layer_null.py NAME   # writes analysis/NAME/ek96/layer_null_{ekfac,cosine96}.csv
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).parent))
from analyze import A, TRAINED, load_table  # noqa: E402
from subset_cosine import MASK_MLP_LAYERS, cosine  # noqa: E402

N_PERM = 2000


def module_scores(name):
    chunks = sorted((A / "scores" / name / "ekfac96").glob("chunk*"))
    names = sorted(p.name for p in (chunks[0] / "prose" / "modules").iterdir())
    return names, {n: np.concatenate([load_table(c / "prose" / "modules" / n) for c in chunks], 1) for n in names}


def subsets_of(names, key):
    layer = np.array([int(n.split("layers.")[1].split(".")[0]) for n in names])
    is_mlp = np.array([".mlp." in n for n in names])
    sub = {f"mlp_L{L}": np.flatnonzero(is_mlp & (layer == L)) for L in range(16)}
    sub |= {f"attn_L{L}": np.flatnonzero(~is_mlp & (layer == L)) for L in range(16)}
    mask = MASK_MLP_LAYERS[key] if key in MASK_MLP_LAYERS else list(range(14))
    sub |= {"all": np.arange(len(names)), "mask_mlps": np.flatnonzero(is_mlp & np.isin(layer, mask)),
            "attention": np.flatnonzero(~is_mlp)}
    return sub


def test(score_of, subsets, docs, queries, trained, out_csv):
    people = docs.id.drop_duplicates().to_numpy()
    pidx = pd.Series(np.arange(len(people)), index=people)
    true = docs.drop_duplicates("id").set_index("id").group_id.loc[people].to_numpy()
    status = np.isin(true, trained)
    doc_p = pidx.loc[docs.id].to_numpy()
    q_p = pidx.loc[queries.id].to_numpy()
    nq, npl = len(queries), len(people)
    pools = [(doc_p != q_p[q]) & (status[doc_p] == status[q_p[q]]) for q in range(nq)]
    C = np.zeros((npl, nq))
    for q in range(nq):
        C[:, q] = np.bincount(doc_p[pools[q]], minlength=npl)
    N = np.array([m.sum() for m in pools], dtype=float)
    S = {}
    for sname, idx in subsets.items():
        sc = score_of(idx)
        s = np.zeros((npl, nq))
        for q in range(nq):
            m = pools[q]
            s[:, q] = np.bincount(doc_p[m], weights=rankdata(sc[m, q]), minlength=npl)
        S[sname] = s
    groups = np.unique(true)

    def group_means(lab):
        onehot = (lab[None, :] == groups[:, None]).astype(float)
        ql = lab[q_p]
        row = np.searchsorted(groups, ql)
        n = (onehot @ C)[row, np.arange(nq)]
        res = {}
        for sname, s in S.items():
            r = (onehot @ s)[row, np.arange(nq)]
            a = (r - n * (n + 1) / 2) / (n * (N - n))
            res[sname] = np.array([np.nanmean(a[ql == g]) if (ql == g).any() else np.nan for g in groups])
        return res

    obs = group_means(true)
    rng = np.random.default_rng(0)
    null = {s: np.zeros((N_PERM, len(groups))) for s in S}
    for b in range(N_PERM):
        lab = true.copy()
        for st in (True, False):
            i = np.flatnonzero(status == st)
            lab[i] = rng.permutation(true[i])
        for s, v in group_means(lab).items():
            null[s][b] = v
    layers = [f"mlp_L{L}" for L in range(16)]
    null_max = np.max(np.stack([null[s] for s in layers]), 0)
    rows = []
    for s in S:
        for k, g in enumerate(groups):
            if np.isnan(obs[s][k]):
                continue
            rows.append(dict(subset=s, group=int(g), trained=bool(g in trained), auroc=obs[s][k],
                             null_95=np.nanquantile(null[s][:, k], 0.95),
                             p=(1 + (null[s][:, k] >= obs[s][k]).sum()) / (1 + N_PERM),
                             p_maxT=(1 + (null_max[:, k] >= obs[s][k]).sum()) / (1 + N_PERM) if s in layers else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    lay = df[df.subset.isin(layers)]
    for st, d in lay.groupby("trained"):
        print(f"{out_csv.name} {'trained' if st else 'untrained'}: {len(d)} cells, p<0.05 {(d.p < 0.05).sum()}, "
              f"max-T p<0.05 {(d.p_maxT < 0.05).sum()}", flush=True)
    print(df[df.subset.isin(["all", "mask_mlps", "attention"])].round(4).to_string(index=False), flush=True)


def main(name):
    from datasets import load_from_disk

    trained = TRAINED[name]
    out = A / "analysis" / name / "ek96"
    out.mkdir(parents=True, exist_ok=True)
    docs = load_from_disk(str(A / "index" / "prose_tokens")).select_columns(["id", "group_id"]).to_pandas()
    queries = pd.read_csv(A / "queries" / f"{name}_ek96" / "queries.csv", keep_default_na=False, dtype={"answer": str})

    names, mod = module_scores(name)
    test(lambda idx: sum(mod[names[i]] for i in idx), subsets_of(names, name), docs, queries, trained,
         out / "layer_null_ekfac.csv")

    sc = A / "subset_cosine" / name
    if (sc / "dots.npy").exists():
        n20 = pd.read_csv(A / "queries" / f"{name}_n20" / "queries.csv", keep_default_na=False, dtype={"answer": str})
        col = pd.Series(np.arange(len(n20)), index=list(zip(n20.id, n20.field)))
        cols = col.loc[list(zip(queries.id, queries.field))].to_numpy()
        cnames = json.loads((sc / "modules.json").read_text())
        D = np.load(sc / "dots.npy", mmap_mode="r")
        dn, qn = np.load(sc / "dnorm.npy"), np.load(sc / "qnorm.npy")
        test(lambda idx: cosine(D, dn, qn, idx)[:, cols], subsets_of(cnames, name), docs, queries, trained,
             out / "layer_null_cosine96.csv")


if __name__ == "__main__":
    main(sys.argv[1])
