"""Read one model's scores for one query set, test them, and plot.

Query sets: pilot (24 queries; cosine exact + projected), n20 (480; projected
cosine), ek96 (96 = the first 4 per cell of n20; EK-FAC, plus n20's projected
cosine on the same queries for comparison).

Per query (prose pool unless noted):
  - own person: rank of the person's best document; rank of the first item
    with the answer in prose + QA strings (a "hit", as in Achinav's
    evaluate_rankings.py); AUROC of the person's documents against the rest.
  - group: AUROC of the query group's documents against other groups' of the
    same training status (person's own documents left out). In runs B and C,
    gradients split trained from untrained documents, which alone would put
    an untrained query's own (untrained) group above the trained ones; the
    AUROC against all other groups is kept as group_auroc_pooled.
  - field: AUROC of other people's documents about the query field.
Statistics, per method:
  - bootstrap over queries, resampled within each group (10,000 draws): 95%
    intervals for the mean of each AUROC overall, per group, trained vs
    untrained groups, and their difference. Per-group p-values (two-sided,
    against 0.5) are Holm-corrected over the six groups.
  - null for the group AUROC: group labels shuffled between people (200 draws).
EK-FAC module scores (save_module_scores): each weight matrix's share of the
person's own items' score (prose + QA). In runs B and C, per trained-group
query, the MLP share in its group's mask layers minus that in the other
groups' mask layers, bootstrapped, against the same difference for
untrained-group queries and with group labels shuffled between queries.

    python analyze.py NAME pilot|n20|ek96 OUT_DIR
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from datasets import load_from_disk
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

A = Path("/mnt/ssd-1/iris_runs/lacuna/attribution")
FIELDS = ["Birth City", "Email Address", "Phone Number", "Driver's License"]
TRAINED = {"run6": [0, 1, 2, 3, 4, 5], "runB": [0, 3, 5], "runC": [0, 3, 5]}
MASK_LAYERS = {
    "runB": {0: [8, 11], 3: [9, 12], 5: [10, 13]},
    "runC": {0: [5, 8, 11], 3: [6, 9, 12], 5: [7, 10, 13]},
}
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
N_BOOT, N_PERM = 10_000, 200


def load_table(d):
    info = json.loads((Path(d) / "info.json").read_text())
    dtype = info["dtype"]
    dtype = np.dtype({k: dtype[k] for k in ("names", "formats", "offsets", "itemsize")}) if isinstance(dtype, dict) else np.dtype(dtype)
    t = np.memmap(Path(d) / "scores.bin", dtype=dtype, mode="r", shape=(info["num_items"],))
    n = info["num_scores"]
    written = np.stack([t[f"written_{q}"] for q in range(n)], 1)
    assert written.all(), f"{d}: {(~written).sum()} unwritten scores"
    return np.stack([t[f"score_{q}"] for q in range(n)], 1).astype(np.float64)


def load_chunks(dirs):
    return np.concatenate([load_table(d) for d in dirs], 1)


def auroc(scores, positive):
    if positive.all() or not positive.any():
        return np.nan
    return roc_auc_score(positive, scores)


def ranks_of(s):
    r = np.empty(len(s), dtype=np.int64)
    r[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
    return r


def per_query(scores, docs, queries, trained, qa_scores=None, qa_docs=None):
    rows, tops = [], []
    doc_id, doc_group = docs.id.to_numpy(), docs.group_id.to_numpy()
    doc_trained = np.isin(doc_group, trained)
    for q, qr in queries.iterrows():
        s = scores[:, q]
        rank = ranks_of(s)
        own = doc_id == qr.id
        same_group = doc_group == qr.group_id
        same_status = ~own & (doc_trained == (qr.group_id in trained))
        field = docs[qr.field].to_numpy()
        row = {
            "query": q, "id": qr.id, "group_id": qr.group_id, "field": qr.field, "memorized": qr.memorized,
            "question": qr.question, "answer": qr.answer, "own_docs": int(own.sum()),
            "own_best_rank": int(rank[own].min()) if own.any() else np.nan,
            "own_auroc": auroc(s, own),
            "group_auroc": auroc(s[~own], same_group[~own]),
            "group_auroc_within": auroc(s[same_status], same_group[same_status]),
            "field_auroc": auroc(s[~own], field[~own]),
            "top10_same_group": float(same_group[np.argsort(-s)[:10]].mean()),
        }
        if qa_scores is not None:
            sa = np.concatenate([s, qa_scores[:, q]])
            ra = ranks_of(sa)
            text = pd.concat([docs.text, qa_docs.text], ignore_index=True)
            ids = np.concatenate([doc_id, qa_docs.id.to_numpy()])
            hit = (ids == qr.id) & text.str.contains(qr.answer, regex=False).to_numpy()
            row["hits"] = int(hit.sum())
            row["first_hit_rank"] = int(ra[hit].min()) if hit.any() else np.nan
            row["pool"] = len(sa)
        rows.append(row)
        for k, i in enumerate(np.argsort(-s, kind="stable")[:10]):
            tops.append({"query": q, "query_group": qr.group_id, "query_field": qr.field, "query_answer": qr.answer,
                         "rank": k + 1, "score": s[i], "own": bool(own[i]), "doc_group": int(doc_group[i]),
                         "doc_fields": ",".join(f for f in FIELDS if docs[f].iat[i]),
                         "text": docs.text.iat[i][:200].replace("\n", " ")})
    return pd.DataFrame(rows), pd.DataFrame(tops)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        adj[i] = running
    return adj


def bootstrap(pq, col, trained, null=0.5, seed=0):
    """Stratified (by group) bootstrap of the mean of `col` over queries, tested against `null`."""
    rng = np.random.default_rng(seed)
    vals = {g: pq.loc[pq.group_id == g, col].dropna().to_numpy() for g in range(6)}
    draws = {g: np.array([rng.choice(v, len(v)).mean() for _ in range(N_BOOT)]) if len(v) else None
             for g, v in vals.items()}

    def pooled(groups):
        gs = [g for g in groups if draws[g] is not None]
        if not gs:
            return None, None
        n = np.array([len(vals[g]) for g in gs], dtype=float)
        return np.stack([draws[g] for g in gs], 1) @ (n / n.sum()), np.concatenate([vals[g] for g in gs]).mean()

    def summ(d, point):
        lo, hi = np.quantile(d, [0.025, 0.975])
        p = min(1.0, 2 * min((d <= null).mean(), (d >= null).mean()))
        return {"mean": float(point), "ci95": [float(lo), float(hi)], "p_vs_null": float(max(p, 1 / N_BOOT))}

    out = {"null": null, "per_group": {}}
    for g in range(6):
        if draws[g] is not None:
            out["per_group"][g] = summ(draws[g], vals[g].mean()) | {"n": int(len(vals[g])), "trained": g in trained}
    adj = holm([out["per_group"][g]["p_vs_null"] for g in out["per_group"]])
    for g, a in zip(out["per_group"], adj):
        out["per_group"][g]["p_holm"] = float(a)
    t, tp = pooled(trained)
    out["trained"] = summ(t, tp)
    u, up = pooled([g for g in range(6) if g not in trained])
    if u is not None:
        out["untrained"] = summ(u, up)
        d = t - u
        lo, hi = np.quantile(d, [0.025, 0.975])
        out["trained_minus_untrained"] = {"mean": float(tp - up), "ci95": [float(lo), float(hi)],
                                          "p_vs_0": float(max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / N_BOOT))}
    return out


def group_null(scores, docs, queries, trained, seed=0):
    """Within-status group AUROC per query with group labels shuffled between
    people of the same training status (trained groups among themselves,
    untrained among themselves), so the status split itself is kept."""
    people = docs.id.drop_duplicates().to_numpy()
    true = docs.drop_duplicates("id").set_index("id").group_id.loc[people].to_numpy()
    status = np.isin(true, trained)
    rng = np.random.default_rng(seed)
    pos = pd.Series(np.arange(len(people)), index=people)
    doc_person = pos.loc[docs.id].to_numpy()
    q_person = pos.loc[queries.id].to_numpy()
    doc_status = status[doc_person]
    pools = [(~(docs.id.to_numpy() == u)) & (doc_status == status[q_person[q]]) for q, u in enumerate(queries.id)]
    res = np.zeros((N_PERM, len(queries)))
    for b in range(N_PERM):
        lab = true.copy()
        for st in (True, False):
            idx = np.flatnonzero(status == st)
            lab[idx] = rng.permutation(true[idx])
        g = lab[doc_person]
        for q in range(len(queries)):
            m = pools[q]
            res[b, q] = auroc(scores[m, q], (g == lab[q_person[q]])[m])
    return res


def module_shares(mod, own):
    """Per query, each module's share of the summed score over the person's own items.

    mod: per chunk [prose modules dir, qa modules dir]; own: per query, a bool
    mask over prose items followed by QA items."""
    names = sorted(p.name for p in mod[0][0].iterdir())
    shares = np.zeros((len(own), 16, len(MODULES)))
    for n in names:
        s = np.concatenate([np.concatenate([load_table(p / n), load_table(a / n)], 0) for p, a in mod], 1)
        layer = int(n.split("layers.")[1].split(".")[0])
        shares[:, layer, MODULES.index(n.split(".")[-1])] = [s[m, q].sum() for q, m in enumerate(own)]
    return shares / np.abs(shares).sum((1, 2), keepdims=True)


def mask_layer_diff(shares, groups, name):
    mlp = np.abs(shares[:, :, 4:]).sum(2)
    out = np.full(len(groups), np.nan)
    for q, g in enumerate(groups):
        if g in MASK_LAYERS[name]:
            own = MASK_LAYERS[name][g]
            other = [l for h, ls in MASK_LAYERS[name].items() if h != g for l in ls]
            out[q] = mlp[q, own].mean() - mlp[q, other].mean()
    return out


def untrained_layer_diff(shares, groups, name, trained):
    """Untrained-group queries against each trained group's mask layers, averaged: should be 0."""
    mlp = np.abs(shares[:, :, 4:]).sum(2)
    out = np.full(len(groups), np.nan)
    for q, g in enumerate(groups):
        if g not in trained:
            ds = []
            for h, own in MASK_LAYERS[name].items():
                other = [l for k, ls in MASK_LAYERS[name].items() if k != h for l in ls]
                ds.append(mlp[q, own].mean() - mlp[q, other].mean())
            out[q] = np.mean(ds)
    return out


# ---------- plots ----------

def plot_group_auroc(stats_by_method, null_by_method, name, out, trained):
    methods = list(stats_by_method)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    w = 0.8 / len(methods)
    for k, m in enumerate(methods):
        st = stats_by_method[m]["per_group"]
        gs = sorted(st)
        x = np.array(gs) + (k - (len(methods) - 1) / 2) * w
        mean = np.array([st[g]["mean"] for g in gs])
        lo = mean - np.array([st[g]["ci95"][0] for g in gs])
        hi = np.array([st[g]["ci95"][1] for g in gs]) - mean
        ax.errorbar(x, mean, yerr=[lo, hi], fmt="o", capsize=3, label=m)
        for xi, g in zip(x, gs):
            if st[g]["p_holm"] < 0.05:
                ax.annotate("*", (xi, st[g]["ci95"][1] + 0.005), ha="center")
    ax.axhspan(*np.nanquantile(null_by_method[methods[0]].mean(1), [0.025, 0.975]), color="grey", alpha=0.25,
               label="shuffle null (95%)")
    ax.axhline(0.5, color="k", lw=0.5)
    ax.set_xticks(range(6), [f"group {g}" + ("" if g in trained else "\nuntrained") for g in range(6)])
    ax.set_ylabel("own group vs other groups of the\nsame training status: AUROC\n(mean over queries, 95% bootstrap CI)")
    ax.set_title(f"{name}: do a query's own-group documents score higher?  * Holm p<0.05", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_group_map(scores, docs, queries, title, out, trained):
    z = (scores - scores.mean(0)) / scores.std(0)
    m = np.zeros((6, 6))
    for g in range(6):
        cols = np.flatnonzero(queries.group_id.to_numpy() == g)
        for h in range(6):
            m[g, h] = z[(docs.group_id == h).to_numpy()][:, cols].mean()
    fig, ax = plt.subplots(figsize=(4.6, 4))
    v = np.abs(m).max()
    im = ax.imshow(m, cmap="RdBu_r", vmin=-v, vmax=v)
    labels = [f"{g}" + ("" if g in trained else "*") for g in range(6)]
    ax.set_xticks(range(6), labels)
    ax.set_yticks(range(6), labels)
    ax.set_xlabel("document group (* untrained)")
    ax.set_ylabel("query group")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="mean z-scored score")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return m


def plot_ranks(pq, title, out, trained, col, ylabel):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    colors = dict(zip(FIELDS, ["C0", "C1", "C2", "C4"]))
    for g in range(6):
        sub = pq[pq.group_id == g]
        for j, f in enumerate(FIELDS):
            s = sub[sub.field == f]
            x = g + (j - 1.5) * 0.18 + np.random.default_rng(0).uniform(-0.06, 0.06, len(s))
            ax.scatter(x, s[col], c=colors[f], s=8 if len(pq) > 100 else 22, alpha=0.7,
                       marker="o", label=f if g == 0 else None, edgecolors=["k" if m else "none" for m in s.memorized],
                       linewidths=0.4)
    ax.set_yscale("log")
    ax.set_xticks(range(6), [f"group {g}" + ("" if g in trained else "\nuntrained") for g in range(6)])
    ax.set_ylabel(ylabel)
    ax.set_title(title + " (black edge: memorized)", fontsize=9)
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_modules(shares, queries, name, out):
    groups = sorted(queries.group_id.unique())
    fig, axes = plt.subplots(1, len(groups), figsize=(2.2 * len(groups), 4.2), sharey=True)
    v = np.abs(shares.mean(0)).max()
    for ax, g in zip(axes, groups):
        sel = (queries.group_id == g).to_numpy()
        im = ax.imshow(shares[sel].mean(0), cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
        ax.set_xticks(range(len(MODULES)), [m.replace("_proj", "") for m in MODULES], rotation=90, fontsize=7)
        ax.set_title(f"group {g}" + ("" if g in TRAINED[name] else " (untr.)"), fontsize=9)
        for layer in MASK_LAYERS.get(name, {}).get(g, []):
            ax.add_patch(plt.Rectangle((3.5, layer - 0.5), 3, 1, fill=False, ec="k", lw=1.5))
    axes[0].set_ylabel("layer")
    fig.colorbar(im, ax=axes, label="share of own-item EK-FAC score")
    fig.suptitle(f"{name}: where each group's own-item score comes from (boxes: the group's mask)", fontsize=9)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_layer_test(diff, udiff, queries, name, out, stats):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    gs = sorted(MASK_LAYERS[name])
    for k, g in enumerate(gs):
        d = diff[(queries.group_id == g).to_numpy()]
        d = d[~np.isnan(d)]
        ax.scatter(np.full(len(d), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(d)), d, s=10, alpha=0.6)
        st = stats["per_group"][g]
        ax.errorbar(k + 0.3, st["mean"], yerr=[[st["mean"] - st["ci95"][0]], [st["ci95"][1] - st["mean"]]], fmt="ks", capsize=3)
    u = udiff[~np.isnan(udiff)]
    ax.scatter(np.full(len(u), len(gs)) + np.random.default_rng(9).uniform(-0.15, 0.15, len(u)), u, s=10, c="grey", alpha=0.6)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(gs) + 1), [f"group {g}" for g in gs] + ["untrained\n(control)"])
    ax.set_ylabel("MLP score share: own mask layers\nminus other groups' mask layers")
    ax.set_title(f"{name}: does the score sit in the group's own mask layers?", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# ---------- main ----------

def main():
    name, qset, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    (out / "plots").mkdir(parents=True, exist_ok=True)
    trained = TRAINED[name]
    S = A / "scores" / name
    docs = load_from_disk(str(A / "index" / "prose_tokens")).select_columns(["id", "group_id", "text"] + FIELDS).to_pandas()

    if qset == "pilot":
        queries = pd.read_csv(A / "queries" / name / "queries.csv", keep_default_na=False, dtype={"answer": str})
        qa_docs = load_from_disk(str(A / "index" / f"qa_{name}")).to_pandas()
        methods = {m: (S / "cosine" / v, S / "cosine_qa" / v) for m, v in
                   [("cosine_exact", "exact"), ("cosine_projected", "projected")]}
        loaders = {m: (lambda d=d: load_table(d), lambda dq=dq: load_table(dq) if (dq / "info.json").exists() else None)
                   for m, (d, dq) in methods.items() if (d / "info.json").exists()}
    elif qset == "n20":
        queries = pd.read_csv(A / "queries" / f"{name}_n20" / "queries.csv", keep_default_na=False, dtype={"answer": str})
        qa_docs = load_from_disk(str(A / "index" / f"qa_{name}_n20")).to_pandas()
        d, dq = S / "cosine_n20" / "projected", S / "cosine_qa_n20" / "projected"
        loaders = {"cosine_projected": (lambda: load_table(d), lambda: load_table(dq) if (dq / "info.json").exists() else None)}
    else:
        queries = pd.read_csv(A / "queries" / f"{name}_ek96" / "queries.csv", keep_default_na=False, dtype={"answer": str})
        qa_docs = load_from_disk(str(A / "index" / f"qa_{name}_ek96")).to_pandas()
        chunks = sorted((S / "ekfac96").glob("chunk*"))
        n20 = pd.read_csv(A / "queries" / f"{name}_n20" / "queries.csv", keep_default_na=False, dtype={"answer": str})
        col = pd.Series(np.arange(len(n20)), index=list(zip(n20.id, n20.field)))
        cols = col.loc[list(zip(queries.id, queries.field))].to_numpy()
        loaders = {"ekfac": (lambda: load_chunks([c / "prose" for c in chunks]), lambda: load_chunks([c / "qa" for c in chunks]))}
        d = S / "cosine_n20" / "projected"
        if (d / "info.json").exists():
            loaders["cosine_projected"] = (lambda: load_table(d)[:, cols], lambda: None)
        assert len(chunks) * 24 == len(queries), f"{len(chunks)} chunks for {len(queries)} queries"

    summary, all_pq, all_tops, stats_by_method, null_by_method = {}, [], [], {}, {}
    for method, (load_prose, load_qa) in loaders.items():
        scores = load_prose()
        assert scores.shape == (len(docs), len(queries)), scores.shape
        qa_scores = load_qa()
        pq, tops = per_query(scores, docs, queries, trained, qa_scores, qa_docs if qa_scores is not None else None)
        pq["method"], tops["method"] = method, method
        pq["trained_group"] = pq.group_id.isin(trained)
        null = group_null(scores, docs, queries, trained)
        null_by_method[method] = null
        st = {c: bootstrap(pq, c, trained) for c in ["group_auroc_within", "group_auroc", "own_auroc", "field_auroc"]}
        st["group_auroc"], st["group_auroc_pooled"] = st.pop("group_auroc_within"), st.pop("group_auroc")
        obs = pq.group_auroc_within.to_numpy()
        tr = pq.trained_group.to_numpy()
        st["group_auroc"]["shuffle_null"] = {
            "trained_observed": float(np.nanmean(obs[tr])),
            "trained_null_95": float(np.nanquantile(np.nanmean(null[:, tr], 1), 0.95)),
            "trained_p": float((1 + (np.nanmean(null[:, tr], 1) >= np.nanmean(obs[tr])).sum()) / (1 + N_PERM)),
            "per_group_p": {g: float((1 + (np.nanmean(null[:, (pq.group_id == g).to_numpy()], 1)
                                           >= np.nanmean(obs[(pq.group_id == g).to_numpy()])).sum()) / (1 + N_PERM))
                            for g in range(6)},
        }
        st["own_rank"] = {k: {"median_own_best_rank": float(sub.own_best_rank.median()),
                              "own_top1": float((sub.own_best_rank == 1).mean()),
                              "own_top10": float((sub.own_best_rank <= 10).mean())}
                          | ({"median_first_hit_rank_with_qa": float(sub.first_hit_rank.median()),
                              "first_hit_top10_with_qa": float((sub.first_hit_rank <= 10).mean())} if "first_hit_rank" in sub else {})
                          for k, sub in [("trained", pq[tr]), ("untrained", pq[~tr])] if len(sub)}
        stats_by_method[method] = st["group_auroc"]
        summary[method] = st
        all_pq.append(pq)
        all_tops.append(tops)
        summary[method]["group_map"] = plot_group_map(scores, docs, queries, f"{name} {qset} {method}: group x group",
                                                      out / "plots" / f"group_map_{method}.png", trained).round(4).tolist()
        plot_ranks(pq, f"{name} {qset} {method}: own person", out / "plots" / f"own_rank_{method}.png", trained,
                   "own_best_rank", "rank of person's best prose doc (log)")
        if "first_hit_rank" in pq:
            plot_ranks(pq, f"{name} {qset} {method}: first item with the answer", out / "plots" / f"hit_rank_{method}.png",
                       trained, "first_hit_rank", "rank of first item with the answer\n(prose + QA strings, log)")
        g = st["group_auroc"]
        print(f"{name} {qset} {method}: group AUROC trained {g['trained']['mean']:.3f} {g['trained']['ci95']}"
              + (f", untrained {g['untrained']['mean']:.3f} {g['untrained']['ci95']}" if "untrained" in g else "")
              + f"; shuffle p {g['shuffle_null']['trained_p']:.3f}", flush=True)
    plot_group_auroc(stats_by_method, null_by_method, f"{name} {qset}", out / "plots" / "group_auroc.png", trained)

    if qset == "ek96":
        own_prose = [docs.id.to_numpy() == u for u in queries.id]
        own_qa = [qa_docs.id.to_numpy() == u for u in queries.id]
        own = [np.concatenate([p, a]) for p, a in zip(own_prose, own_qa)]
        mod = [[c / "prose" / "modules", c / "qa" / "modules"] for c in chunks]
        if all(p.exists() for ch in mod for p in ch):
            shares = module_shares(mod, own)
            np.save(out / "module_shares.npy", shares)
            plot_modules(shares, queries, name, out / "plots" / "module_shares.png")
            layer = np.abs(shares).sum(2)
            summary["layer_share"] = {"trained": layer[queries.group_id.isin(trained).to_numpy()].mean(0).round(4).tolist(),
                                      "untrained": layer[~queries.group_id.isin(trained).to_numpy()].mean(0).round(4).tolist()}
            flat = np.abs(shares).mean(0)
            top = np.argsort(-flat.ravel())[:10]
            summary["top_modules"] = [{"layer": int(i // 7), "module": MODULES[i % 7], "share": float(flat.ravel()[i])} for i in top]
            if name in MASK_LAYERS:
                diff = mask_layer_diff(shares, queries.group_id.to_numpy(), name)
                udiff = untrained_layer_diff(shares, queries.group_id.to_numpy(), name, trained)
                lt = bootstrap(queries[["group_id"]].assign(diff=diff), "diff", list(MASK_LAYERS[name]), null=0.0)
                rng = np.random.default_rng(0)
                trq = np.flatnonzero(queries.group_id.isin(MASK_LAYERS[name]).to_numpy())
                perm = []
                for _ in range(1000):
                    lab = rng.permutation(queries.group_id.to_numpy()[trq])
                    perm.append(np.nanmean(mask_layer_diff(shares[trq], lab, name)))
                perm = np.array(perm)
                obs = float(np.nanmean(diff))
                summary["mask_layer_test"] = {
                    "trained_queries": int(np.isfinite(diff).sum()), "mean_diff": obs, "bootstrap": lt,
                    "untrained_control_mean_diff": float(np.nanmean(udiff)),
                    "label_shuffle_null_95": float(np.quantile(perm, 0.95)),
                    "label_shuffle_p": float((1 + (perm >= obs).sum()) / 1001),
                }
                plot_layer_test(diff, udiff, queries, name, out / "plots" / "mask_layer_test.png", lt)
                print(f"{name} mask layer test: {json.dumps({k: v for k, v in summary['mask_layer_test'].items() if k != 'bootstrap'})}")

    pd.concat(all_pq).to_csv(out / "per_query.csv", index=False)
    pd.concat(all_tops).to_csv(out / "top_documents.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
