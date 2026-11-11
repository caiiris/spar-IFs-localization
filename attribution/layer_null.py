"""Person-level permutation test for the per-layer group AUROC of subset_cosine.

The bootstrap in subset_cosine resamples queries but keeps the documents and
people fixed, so it ignores which people happen to share a group; untrained
groups (no memory) come out "significant" in 7 of 96 cells: all of a group's
queries share the same group-mates, so their AUROCs are correlated. Here group labels
are shuffled between people of the same training status, as in
analyze.group_null, and every layer is rescored under the same shuffle.

Within a query's pool (other people's documents, same status), the ranks of
the scores don't depend on the labels. So with S[p, q] the sum of the ranks of
person p's documents in query q's pool and C[p, q] their count, a shuffle's
AUROC is (R - n(n+1)/2) / (n (N - n)) with R and n summed over the people who
share the query person's shuffled label. That makes thousands of shuffles
cheap.

Per group and layer: the observed mean AUROC over the group's queries, the
permutation p at that layer, and a max-T p corrected over the 16 layers (the
observed value against each shuffle's largest group mean over layers). Also
whole model, masked MLPs and attention.

    python layer_null.py NAME   (reads and writes subset_cosine/NAME)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).parent))
from analyze import A, TRAINED  # noqa: E402
from subset_cosine import MASK_MLP_LAYERS, cosine  # noqa: E402

N_PERM = 2000


def main(name):
    out = A / "subset_cosine" / name
    key = name.split("_", 1)[1] if "_" in name else name
    trained = TRAINED[key]
    from datasets import load_from_disk

    docs = load_from_disk(str(A / "index" / "prose_tokens")).select_columns(["id", "group_id"]).to_pandas()
    queries = pd.read_csv(A / "queries" / f"{key}_n20" / "queries.csv", keep_default_na=False, dtype={"answer": str})
    names = json.loads((out / "modules.json").read_text())
    D = np.load(out / "dots.npy", mmap_mode="r")
    dn, qn = np.load(out / "dnorm.npy"), np.load(out / "qnorm.npy")
    layer = np.array([int(n.split("layers.")[1].split(".")[0]) for n in names])
    is_mlp = np.array([".mlp." in n for n in names])
    subsets = {f"mlp_L{L}": np.flatnonzero(is_mlp & (layer == L)) for L in range(16)}
    subsets |= {"all": np.arange(len(names)),
                "mask_mlps": np.flatnonzero(is_mlp & np.isin(layer, MASK_MLP_LAYERS[key])),
                "attention": np.flatnonzero(~is_mlp)}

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
        sc = cosine(D, dn, qn, idx)
        s = np.zeros((npl, nq))
        for q in range(nq):
            m = pools[q]
            s[:, q] = np.bincount(doc_p[m], weights=rankdata(sc[m, q]), minlength=npl)
        S[sname] = s
        print(sname, flush=True)

    groups = np.unique(true)

    def group_means(lab):
        # Queries are averaged by their (shuffled) label, so a shuffled group's
        # queries share one set of group-mates, as the real groups' do.
        onehot = (lab[None, :] == groups[:, None]).astype(float)  # groups x people
        ql = lab[q_p]
        row = np.searchsorted(groups, ql)
        n = (onehot @ C)[row, np.arange(nq)]
        res = {}
        for sname, s in S.items():
            r = (onehot @ s)[row, np.arange(nq)]
            a = (r - n * (n + 1) / 2) / (n * (N - n))
            res[sname] = np.array([np.nanmean(a[ql == g]) for g in groups])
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
    null_max = np.max(np.stack([null[s] for s in layers]), 0)  # perms x groups
    rows = []
    for s in S:
        for k, g in enumerate(groups):
            rows.append(dict(subset=s, group=int(g), trained=bool(g in trained), auroc=obs[s][k],
                             null_95=np.quantile(null[s][:, k], 0.95),
                             p=(1 + (null[s][:, k] >= obs[s][k]).sum()) / (1 + N_PERM),
                             p_maxT=(1 + (null_max[:, k] >= obs[s][k]).sum()) / (1 + N_PERM) if s in layers else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(out / "layer_null.csv", index=False)
    lay = df[df.subset.isin(layers)]
    for st, d in lay.groupby("trained"):
        print(f"{name} {'trained' if st else 'untrained'} layer cells: {len(d)}, p<0.05: {(d.p < 0.05).sum()}, "
              f"max-T p<0.05: {(d.p_maxT < 0.05).sum()}")
    print(df[(df.p_maxT < 0.05) | df.subset.isin(["all", "mask_mlps", "attention"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
