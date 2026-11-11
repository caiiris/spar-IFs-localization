"""CPU checks that could explain or disprove the subset-cosine results.

    python cpu_checks.py flatten     # 1: does own-person AUROC dip at a group's own mask layers (B, C)?
    python cpu_checks.py memsplit    # 1b: the same, split by answer loss (best memorised vs rest)
    python cpu_checks.py position    # 2+3: group AUROC by distance to the group's mask layers, per matrix, depth removed
    python cpu_checks.py lexical     # 4: TF-IDF baseline for own-person and group AUROC
    python cpu_checks.py projection  # 5: exact vs projected cosine on the pilot queries
    python cpu_checks.py group0      # 6: why run 6 group 0 is below chance

Outputs go to /mnt/ssd-1/iris_runs/lacuna/attribution/cpu_checks/<check>/.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from analyze import A, FIELDS, MASK_LAYERS, TRAINED, auroc, load_table  # noqa: E402
from subset_cosine import cosine, per_query  # noqa: E402

OUT = A / "cpu_checks"
RUNS = ["run6", "runB", "runC"]
N_PERM = 2000
rng = np.random.default_rng(0)


def load_docs(cols=("id", "group_id")):
    from datasets import load_from_disk

    return load_from_disk(str(A / "index" / "prose_tokens")).select_columns(list(cols)).to_pandas()


def load_n20(name):
    return pd.read_csv(A / "queries" / f"{name}_n20" / "queries.csv", keep_default_na=False, dtype={"answer": str})


def load_dots(name):
    out = A / "subset_cosine" / name
    names = json.loads((out / "modules.json").read_text())
    D = np.load(out / "dots.npy", mmap_mode="r")
    dn, qn = np.load(out / "dnorm.npy"), np.load(out / "qnorm.npy")
    layer = np.array([int(n.split("layers.")[1].split(".")[0]) for n in names])
    mtype = np.array([n.rsplit(".", 1)[-1] for n in names])
    return names, D, dn, qn, layer, mtype


class Perm:
    """Group AUROC per (subset, group) under person-level label shuffles within
    status, from per-person rank sums (as layer_null.py)."""

    def __init__(self, name, docs, queries):
        self.trained = TRAINED[name]
        people = docs.id.drop_duplicates().to_numpy()
        pidx = pd.Series(np.arange(len(people)), index=people)
        self.true = docs.drop_duplicates("id").set_index("id").group_id.loc[people].to_numpy()
        self.status = np.isin(self.true, self.trained)
        self.doc_p = pidx.loc[docs.id].to_numpy()
        self.q_p = pidx.loc[queries.id].to_numpy()
        self.nq, self.npl = len(queries), len(people)
        self.pools = [(self.doc_p != self.q_p[q]) & (self.status[self.doc_p] == self.status[self.q_p[q]])
                      for q in range(self.nq)]
        self.C = np.stack([np.bincount(self.doc_p[m], minlength=self.npl) for m in self.pools], 1).astype(float)
        self.N = self.C.sum(0)
        self.groups = np.unique(self.true)
        self.S = {}

    def add(self, key, sc):
        self.S[key] = np.stack([np.bincount(self.doc_p[m], weights=rankdata(sc[m, q]), minlength=self.npl)
                                for q, m in enumerate(self.pools)], 1)

    def means(self, lab):
        onehot = (lab[None, :] == self.groups[:, None]).astype(float)
        ql = lab[self.q_p]
        row = np.searchsorted(self.groups, ql)
        cols = np.arange(self.nq)
        n = (onehot @ self.C)[row, cols]
        res = {}
        for k, s in self.S.items():
            a = ((onehot @ s)[row, cols] - n * (n + 1) / 2) / (n * (self.N - n))
            res[k] = np.array([np.nanmean(a[ql == g]) for g in self.groups])
        return res

    def shuffles(self, n=N_PERM):
        for _ in range(n):
            lab = self.true.copy()
            for st in (True, False):
                i = np.flatnonzero(self.status == st)
                lab[i] = rng.permutation(self.true[i])
            yield self.means(lab)


# ---------------------------------------------------------------- 1: flattening
def flatten():
    """If a mask layer's weights fit its group's documents, gradients there are
    left with little person-specific direction, so own-person AUROC should dip
    for group g's people at g's mask layers, relative to other trained groups'
    people at the same layers (and to untrained people)."""
    out = OUT / "flatten"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ["runB", "runC"]:
        pq = pd.read_csv(A / "subset_cosine" / name / "per_query.csv")
        pq = pq[pq.subset.str.startswith("mlp_L")].copy()
        pq["layer"] = pq.subset.str[5:].astype(int)
        W = pq.pivot(index="query", columns="layer", values="own_auroc").to_numpy()  # queries x 16
        gq = pq.drop_duplicates("query").set_index("query").group_id.loc[np.arange(W.shape[0])].to_numpy()
        ml = MASK_LAYERS[name]
        tr = np.isin(gq, list(ml))
        # centre each layer on untrained people's mean own AUROC there (depth, layer quality)
        Wc = W - np.nanmean(W[~tr], 0, keepdims=True)

        def contrast(labels):
            own, other = [], []
            for q in np.flatnonzero(tr):
                g = labels[q]
                own.append(Wc[q, ml[g]].mean())
                other.append(Wc[q, [L for h, Ls in ml.items() if h != g for L in Ls]].mean())
            own, other = np.array(own), np.array(other)
            return own.mean(), other.mean(), (own - other).mean()

        o, ot, diff = contrast(gq)
        null = np.array([contrast(_perm_trained(gq, tr))[2] for _ in range(N_PERM)])
        p_low = (1 + (null <= diff).sum()) / (1 + N_PERM)
        per_layer = pd.DataFrame({"layer": range(16),
                                  **{f"g{g}": np.nanmean(Wc[gq == g], 0) for g in ml}})
        per_layer.to_csv(out / f"{name}_own_auroc_centred_by_layer.csv", index=False)
        rows.append(dict(run=name, own_mask_layers=o, other_groups_mask_layers=ot, own_minus_other=diff,
                         null_5=np.quantile(null, 0.05), null_95=np.quantile(null, 0.95), p_dip=p_low))
        print(name, f"own-person AUROC (centred on untrained) at own mask layers {o:+.4f}, other groups' mask "
              f"layers {ot:+.4f}, own minus other {diff:+.4f} (null 5-95% {np.quantile(null, .05):+.4f}.."
              f"{np.quantile(null, .95):+.4f}, one-sided p for a dip {p_low:.4f})")
        print(per_layer.round(4).to_string(index=False))
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


def memsplit():
    """Flattening should be strongest for the best-memorised people. Split
    trained queries at the median answer loss and repeat the own-minus-other
    mask-layer contrast in each half; the null shuffles group labels within
    each half."""
    out = OUT / "flatten"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ["runB", "runC"]:
        queries = load_n20(name)
        pq = pd.read_csv(A / "subset_cosine" / name / "per_query.csv")
        pq = pq[pq.subset.str.startswith("mlp_L")].copy()
        pq["layer"] = pq.subset.str[5:].astype(int)
        W = pq.pivot(index="query", columns="layer", values="own_auroc").to_numpy()
        gq = queries.group_id.to_numpy()
        loss = queries.answer_loss.to_numpy()
        ml = MASK_LAYERS[name]
        tr = np.isin(gq, list(ml))
        Wc = W - np.nanmean(W[~tr], 0, keepdims=True)
        cut = np.median(loss[tr])

        def contrast(labels, sel):
            d = [Wc[q, ml[labels[q]]].mean() - Wc[q, [L for h, Ls in ml.items() if h != labels[q] for L in Ls]].mean()
                 for q in np.flatnonzero(sel)]
            return float(np.mean(d))

        halves = {"low loss (best memorised)": tr & (loss <= cut), "high loss": tr & (loss > cut)}
        obs = {k: contrast(gq, s) for k, s in halves.items()}
        null = {k: [] for k in halves}
        gap_null = []
        for _ in range(N_PERM):
            lab = gq.copy()
            for s in halves.values():
                lab[s] = rng.permutation(gq[s])
            v = {k: contrast(lab, s) for k, s in halves.items()}
            for k in halves:
                null[k].append(v[k])
            gap_null.append(v["low loss (best memorised)"] - v["high loss"])
        gap = obs["low loss (best memorised)"] - obs["high loss"]
        for k in halves:
            nv = np.array(null[k])
            rows.append(dict(run=name, half=k, n=int(halves[k].sum()), median_loss_cut=cut,
                             own_minus_other=obs[k], p_dip=(1 + (nv <= obs[k]).sum()) / (1 + N_PERM)))
        rows.append(dict(run=name, half="low minus high", n=int(tr.sum()), median_loss_cut=cut,
                         own_minus_other=gap, p_dip=(1 + (np.array(gap_null) <= gap).sum()) / (1 + N_PERM)))
        for r in rows[-3:]:
            print(r, flush=True)
    pd.DataFrame(rows).to_csv(out / "memsplit.csv", index=False)


def _perm_trained(gq, tr):
    lab = gq.copy()
    lab[tr] = rng.permutation(gq[tr])
    return lab


# ---------------------------------------------------------------- 2+3: position and matrix
def position():
    """Group AUROC per (group, layer, matrix), centred within each (layer,
    matrix) on the trained groups' mean to remove depth. Each (group, layer)
    gets its offset from the group's nearest mask layer (-2..+2, 0 = in a mask
    layer). Mean centred AUROC per offset and matrix type, against person
    shuffles. Neighbour mechanism predicts offset +-1 > 0; flattening or
    neighbours predict offset 0 < +-1."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = OUT / "position"
    out.mkdir(parents=True, exist_ok=True)
    docs = load_docs()
    summary = []
    for name in ["runB", "runC"]:
        queries = load_n20(name)
        names, D, dn, qn, layer, mtype = load_dots(name)
        P = Perm(name, docs, queries)
        for i in range(len(names)):
            P.add(i, cosine(D, dn, qn, [i]))
        for L in range(16):
            P.add(("mlp", L), cosine(D, dn, qn, np.flatnonzero((layer == L) & np.isin(mtype, ["gate_proj", "up_proj", "down_proj"]))))
        ml = MASK_LAYERS[name]
        tg = list(ml)
        gi = [list(P.groups).index(g) for g in tg]
        types = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "mlp"]

        def offset(g, L):
            d = [L - m for m in ml[g]]
            o = min(d, key=abs)
            return o if abs(o) <= 2 else None

        def table(res):
            vals = {}
            for t in types:
                for L in range(16):
                    key = ("mlp", L) if t == "mlp" else int(np.flatnonzero((layer == L) & (mtype == t))[0])
                    a = res[key][gi]
                    c = a - a.mean()
                    for g, cv in zip(tg, c):
                        o = offset(g, L)
                        if o is not None:
                            vals.setdefault((t, o), []).append(cv)
            return {k: float(np.mean(v)) for k, v in vals.items()}

        obs = table(P.means(P.true))
        nulls = [table(r) for r in P.shuffles()]
        rows = []
        for k, v in obs.items():
            nv = np.array([n[k] for n in nulls])
            rows.append(dict(run=name, matrix=k[0], offset=k[1], centred_auroc=v,
                             null_lo=np.quantile(nv, .025), null_hi=np.quantile(nv, .975),
                             p_two=(1 + (np.abs(nv) >= abs(v)).sum()) / (1 + len(nv))))
        df = pd.DataFrame(rows).sort_values(["matrix", "offset"])
        df.to_csv(out / f"{name}.csv", index=False)
        summary.append(df)
        print(name)
        print(df.pivot(index="matrix", columns="offset", values="centred_auroc").loc[types].round(4).to_string())
        print("p (two-sided):")
        print(df.pivot(index="matrix", columns="offset", values="p_two").loc[types].round(4).to_string())

        fig, ax = plt.subplots(figsize=(7, 4))
        for t in types:
            d = df[df.matrix == t]
            ax.plot(d.offset, d.centred_auroc, marker="o", lw=2.5 if t == "mlp" else 1, label=t)
        d = df[df.matrix == "mlp"]
        ax.fill_between(d.offset, d.null_lo, d.null_hi, color="grey", alpha=0.25, label="95% shuffle null (mlp)")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks([-2, -1, 0, 1, 2], ["-2", "-1", "0\n(mask layer)", "+1", "+2"])
        ax.set_xlabel("layer offset from the group's nearest mask layer")
        ax.set_ylabel("group AUROC minus trained-group mean\nat that layer and matrix")
        ax.set_title(f"{name}: where the group signal sits relative to the mask (projected cosine, 480 queries)", fontsize=9)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(out / f"{name}_position.png", dpi=140)
        plt.close(fig)
    pd.concat(summary).to_csv(out / "summary.csv", index=False)


# ---------------------------------------------------------------- 4: lexical baseline
def lexical():
    """TF-IDF cosine between each query and each document. If keyword overlap
    finds a person's own documents about as well as gradients, own-person
    retrieval is text matching. Its group AUROC should be 0.5."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    out = OUT / "lexical"
    out.mkdir(parents=True, exist_ok=True)
    docs = load_docs(("id", "group_id", "text"))
    rows = []
    for name in RUNS:
        queries = load_n20(name)
        grad = pd.read_csv(A / "subset_cosine" / name / "per_query.csv")
        grad = grad[grad.subset == "all"].set_index("query")
        for variant, qtext in [("question", queries.question), ("answer", queries.answer),
                               ("question+answer", queries.question + " " + queries.answer)]:
            vec = TfidfVectorizer(sublinear_tf=True, token_pattern=r"(?u)\b\w+\b").fit(docs.text)
            sc = (vec.transform(docs.text) @ vec.transform(qtext).T).toarray()
            pq = per_query(sc, docs, queries, TRAINED[name])
            pq.to_csv(out / f"{name}_{variant}.csv", index=False)
            tr = pq.group_id.isin(TRAINED[name])
            r = spearmanr(pq.own_auroc, grad.own_auroc.loc[pq["query"]], nan_policy="omit")[0]
            rows.append(dict(run=name, variant=variant, own_auroc=pq.own_auroc.mean(),
                             own_auroc_gradient=grad.own_auroc.mean(),
                             spearman_own_vs_gradient=r,
                             group_auroc_trained=pq.group_auroc[tr].mean(),
                             group_auroc_untrained=pq.group_auroc[~tr].mean() if (~tr).any() else np.nan,
                             group_auroc_gradient_trained=grad.group_auroc[grad.group_id.isin(TRAINED[name])].mean()))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


# ---------------------------------------------------------------- 5: projection fidelity
def projection():
    """Pilot queries were scored with exact and with projected (64 per module)
    gradients over the whole model. How well do per-query AUROCs agree?"""
    out = OUT / "projection"
    out.mkdir(parents=True, exist_ok=True)
    docs = load_docs()
    rows = []
    for name in RUNS:
        queries = pd.read_csv(A / "queries" / name / "queries.csv", keep_default_na=False, dtype={"answer": str})
        ex = load_table(A / "scores" / name / "cosine" / "exact")
        pr = load_table(A / "scores" / name / "cosine" / "projected")
        a, b = per_query(ex, docs, queries, TRAINED[name]), per_query(pr, docs, queries, TRAINED[name])
        rho = np.array([spearmanr(ex[:, q], pr[:, q])[0] for q in range(len(queries))])
        for col in ["own_auroc", "group_auroc"]:
            rows.append(dict(run=name, measure=col, exact_mean=a[col].mean(), projected_mean=b[col].mean(),
                             pearson=np.corrcoef(a[col], b[col])[0, 1], mean_abs_diff=(a[col] - b[col]).abs().mean(),
                             score_spearman_median=np.median(rho)))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


# ---------------------------------------------------------------- 6: run 6 group 0
def group0():
    """Run 6 group 0 is below chance over all weights (0.480) and attention
    (0.472). Check its queries, its documents, which groups its queries prefer,
    and whether its neurons overlap other groups' in the mask."""
    import torch

    out = OUT / "group0"
    out.mkdir(parents=True, exist_ok=True)
    name = "run6"
    docs = load_docs(("id", "group_id", "copies") + tuple(FIELDS))
    queries = load_n20(name)
    q = queries.groupby("group_id").agg(n=("id", "size"), memorized=("memorized", "mean"),
                                        answer_loss=("answer_loss", "median"))
    print("queries by group:\n", q.round(3).to_string())
    per_person = docs.groupby(["group_id", "id"]).agg(docs=("id", "size"), copies=("copies", "sum"),
                                                     **{f: (f, "sum") for f in FIELDS}).reset_index()
    d = per_person.groupby("group_id").agg(people=("id", "size"), docs_median=("docs", "median"),
                                           docs_mean=("docs", "mean"), copies_mean=("copies", "mean"),
                                           **{f: (f, "mean") for f in FIELDS})
    print("documents by group:\n", d.round(2).to_string())

    gm = docs.group_id.to_numpy()
    for model in [name, f"base_{name}"]:
        names, D, dn, qn, layer, mtype = load_dots(model)
        norms = pd.DataFrame({"group_id": gm, "all": np.sqrt(dn.sum(0)),
                              "mlp": np.sqrt(dn[np.isin(mtype, ["gate_proj", "up_proj", "down_proj"])].sum(0)),
                              "attention": np.sqrt(dn[~np.isin(mtype, ["gate_proj", "up_proj", "down_proj"])].sum(0))})
        nb = norms.groupby("group_id").median()
        print(f"{model}: median document gradient norm by group (projected)\n", nb.round(4).to_string())
        nb.to_csv(out / f"doc_norm_{model}.csv")
        for sub, idx in [("all", np.arange(len(names))), ("attention", np.flatnonzero(~np.isin(mtype, ["gate_proj", "up_proj", "down_proj"])))]:
            sc = cosine(D, dn, qn, idx)
            M = np.zeros((6, 6))
            for g in range(6):
                cols = np.flatnonzero(queries.group_id.to_numpy() == g)
                for h in range(6):
                    v = []
                    for c in cols:
                        keep = docs.id.to_numpy() != queries.id.iloc[c]
                        v.append(auroc(sc[keep, c], (gm == h)[keep]))
                    M[g, h] = np.nanmean(v)
            off = M.sum(0, keepdims=True) - np.diag(M)[None, :]
            rel = np.diag(M) - off[0] / 5
            print(f"{model} {sub}: mean AUROC of group h's docs vs the rest, for queries of group g (rows g, cols h)\n",
                  pd.DataFrame(M).round(3).to_string())
            print(f"{model} {sub}: own-group AUROC minus other query groups' AUROC for the same docs:", rel.round(3))
            pd.DataFrame(M).to_csv(out / f"group_map_{model}_{sub}.csv")

    mask = torch.load(Path.home() / "lacuna/training-runs/cpt1B_complete48_qafmt_mlponly/mask.pt", map_location="cpu")
    rows = []
    for L in range(16):
        bits = mask[f"model.layers.{L}.mlp.gate_proj.weight"].view(8192, 2048)[:, 0].numpy()
        own = np.array([(bits >> g) & 1 for g in range(6)])
        rows.append(dict(layer=L, **{f"g{g}": int(own[g].sum()) for g in range(6)},
                         shared=int((own.sum(0) > 1).sum())))
    m = pd.DataFrame(rows)
    print("neurons per group per layer (gate_proj rows) and neurons in more than one group:\n", m.to_string(index=False))
    m.to_csv(out / "mask_neurons.csv", index=False)
    q.to_csv(out / "queries_by_group.csv")
    d.to_csv(out / "docs_by_group.csv")


if __name__ == "__main__":
    {"flatten": flatten, "memsplit": memsplit, "position": position, "lexical": lexical, "projection": projection, "group0": group0}[sys.argv[1]]()
