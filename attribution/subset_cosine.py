"""Cosine similarity restricted to chosen weight matrices, from projected
per-module gradients (build_projected.yaml).

    python subset_cosine.py dots RUN_DIR OUT_DIR
        Per module m: dot products of every document with every query
        (dots[m]: docs x queries), and squared norms of each document and query
        gradient. Cosine over a set S of modules is then
        sum_{m in S} dots[m] / sqrt(sum_S |d_m|^2 * sum_S |q_m|^2).

    python subset_cosine.py analyze NAME OUT_DIR   (base_run6: base model, full_run6: pre-tuning checkpoint, both on run6's queries)
        Within-status group AUROC (as in analyze.py) and own-person AUROC for:
        all modules, the MLPs of every layer any group's mask trains (the fair
        restriction: it doesn't use which group trains which layer), attention
        only, and each layer's MLP (gate, up, down) alone. Bootstrap over
        queries per subset; shuffle null for the first three. Plots per layer.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze import A, MASK_LAYERS, TRAINED, auroc, bootstrap, group_null  # noqa: E402

MASK_MLP_LAYERS = {"run6": list(range(14)), "runB": list(range(8, 14)), "runC": list(range(5, 14))}


def grads(path):
    info = json.loads((Path(path) / "info.json").read_text())
    dtype = np.dtype(info.get("base_dtype") or np.dtype(info["dtype"]["formats"][0]).base)
    sizes = info["grad_sizes"]
    g = np.memmap(Path(path) / "gradients.bin", dtype=dtype, mode="r", shape=(info["num_grads"], sum(sizes.values())))
    return g, sizes


def dots(run, out):
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    q, sizes = grads(Path(run) / "queries")
    d, dsizes = grads(Path(run) / "docs")
    assert list(sizes) == list(dsizes)
    names = list(sizes)
    offs = np.cumsum([0] + [sizes[n] for n in names])
    dev = torch.device("cuda")
    Q = torch.from_numpy(np.asarray(q, dtype=np.float32)).to(dev)
    n_docs, n_q, n_m = d.shape[0], Q.shape[0], len(names)
    D = np.zeros((n_m, n_docs, n_q), dtype=np.float32)
    dn = np.zeros((n_m, n_docs), dtype=np.float32)
    qn = np.stack([(Q[:, offs[i]:offs[i + 1]] ** 2).sum(1).cpu().numpy() for i in range(n_m)])
    step = 1000
    for s in range(0, n_docs, step):
        chunk = torch.from_numpy(np.asarray(d[s:s + step], dtype=np.float32)).to(dev)
        for i in range(n_m):
            a, b = offs[i], offs[i + 1]
            D[i, s:s + step] = (chunk[:, a:b] @ Q[:, a:b].T).cpu().numpy()
            dn[i, s:s + step] = (chunk[:, a:b] ** 2).sum(1).cpu().numpy()
        print(f"docs {min(s + step, n_docs)}/{n_docs}", flush=True)
    np.save(out / "dots.npy.tmp.npy", D)
    np.save(out / "dnorm.npy", dn)
    np.save(out / "qnorm.npy", qn)
    (out / "modules.json").write_text(json.dumps(names))
    (out / "dots.npy.tmp.npy").rename(out / "dots.npy")
    print(f"saved {D.shape} to {out}")


def cosine(D, dn, qn, idx):
    return D[idx].sum(0) / np.sqrt(dn[idx].sum(0)[:, None] * qn[idx].sum(0)[None, :])


def per_query(scores, docs, queries, trained):
    doc_id, doc_group = docs.id.to_numpy(), docs.group_id.to_numpy()
    doc_trained = np.isin(doc_group, trained)
    rows = []
    for q, qr in queries.iterrows():
        s = scores[:, q]
        own = doc_id == qr.id
        pool = ~own & (doc_trained == (qr.group_id in trained))
        rows.append({"query": q, "group_id": qr.group_id, "field": qr.field, "memorized": qr.memorized,
                     "group_auroc": auroc(s[pool], (doc_group == qr.group_id)[pool]),
                     "own_auroc": auroc(s, own)})
    return pd.DataFrame(rows)


def analyze(name, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from datasets import load_from_disk

    out = Path(out)
    (out / "plots").mkdir(exist_ok=True)
    # base_run6: the base model on run6's queries; full_run6: run6 before instruction tuning;
    # ck02000_runB: run B's pretraining snapshot at step 2000
    key = name.split("_", 1)[1] if "_" in name else name
    trained = TRAINED[key]
    docs = load_from_disk(str(A / "index" / "prose_tokens")).select_columns(["id", "group_id"]).to_pandas()
    queries = pd.read_csv(A / "queries" / f"{key}_n20" / "queries.csv", keep_default_na=False, dtype={"answer": str})
    names = json.loads((out / "modules.json").read_text())
    D = np.load(out / "dots.npy", mmap_mode="r")
    dn, qn = np.load(out / "dnorm.npy"), np.load(out / "qnorm.npy")
    layer = np.array([int(n.split("layers.")[1].split(".")[0]) for n in names])
    is_mlp = np.array([".mlp." in n for n in names])

    subsets = {
        "all": np.arange(len(names)),
        "mask_mlps": np.flatnonzero(is_mlp & np.isin(layer, MASK_MLP_LAYERS[key])),
        "attention": np.flatnonzero(~is_mlp),
    }
    for L in range(16):
        subsets[f"mlp_L{L}"] = np.flatnonzero(is_mlp & (layer == L))

    summary, all_pq = {}, []
    for sname, idx in subsets.items():
        scores = cosine(D, dn, qn, idx)
        pq = per_query(scores, docs, queries, trained).assign(subset=sname)
        all_pq.append(pq)
        st = {c: bootstrap(pq, c, trained) for c in ["group_auroc", "own_auroc"]}
        if not sname.startswith("mlp_L"):
            null = group_null(scores, docs, queries, trained)
            tr = pq.group_id.isin(trained).to_numpy()
            obs = np.nanmean(pq.group_auroc.to_numpy()[tr])
            st["group_auroc"]["shuffle_null"] = {
                "trained_observed": float(obs),
                "trained_null_95": float(np.nanquantile(np.nanmean(null[:, tr], 1), 0.95)),
                "trained_p": float((1 + (np.nanmean(null[:, tr], 1) >= obs).sum()) / (1 + len(null)))}
        summary[sname] = st
        g = st["group_auroc"]
        print(f"{name} {sname:10s} group AUROC trained {g['trained']['mean']:.3f} "
              f"[{g['trained']['ci95'][0]:.3f}, {g['trained']['ci95'][1]:.3f}]"
              + (f" untrained {g['untrained']['mean']:.3f}" if "untrained" in g else "")
              + f" | own AUROC {st['own_auroc']['trained']['mean']:.3f}", flush=True)

    pd.concat(all_pq).to_csv(out / "per_query.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))

    # per-layer profile, one line per group
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, ylabel in [(axes[0], "group_auroc", "own group vs same-status groups: AUROC"),
                               (axes[1], "own_auroc", "person's own docs vs rest: AUROC")]:
        for g in range(6):
            st = [summary[f"mlp_L{L}"][metric]["per_group"].get(g) for L in range(16)]
            m = np.array([s["mean"] for s in st])
            lo = np.array([s["ci95"][0] for s in st])
            hi = np.array([s["ci95"][1] for s in st])
            style = "-" if g in trained else ":"
            line, = ax.plot(range(16), m, style, marker="o", ms=3, label=f"group {g}" + ("" if g in trained else " (untrained)"))
            ax.fill_between(range(16), lo, hi, color=line.get_color(), alpha=0.12)
            for L in MASK_LAYERS.get(key, {}).get(g, []):
                ax.axvline(L, color=line.get_color(), alpha=0.35, lw=3)
        ax.axhline(0.5, color="k", lw=0.5)
        ax.set_xticks(range(16))
        ax.set_xlabel("layer (cosine over that layer's MLP only)")
        ax.set_ylabel(ylabel)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{name}, 480 queries: which layer's MLP gradients separate groups (shaded: 95% bootstrap CI; "
                 "vertical bars: the group's mask layers)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "plots" / "per_layer.png", dpi=130)
    plt.close(fig)

    # whole model vs mask MLPs vs attention
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for k, sname in enumerate(["all", "mask_mlps", "attention"]):
        st = summary[sname]["group_auroc"]["per_group"]
        gs = sorted(st)
        x = np.array(gs) + (k - 1) * 0.25
        m = np.array([st[g]["mean"] for g in gs])
        ax.errorbar(x, m, yerr=[m - [st[g]["ci95"][0] for g in gs], [st[g]["ci95"][1] for g in gs] - m],
                    fmt="o", capsize=3, label=sname)
        for xi, g in zip(x, gs):
            if st[g]["p_holm"] < 0.05:
                ax.annotate("*", (xi, st[g]["ci95"][1] + 0.003), ha="center")
    ax.axhline(0.5, color="k", lw=0.5)
    ax.set_xticks(range(6), [f"group {g}" + ("" if g in trained else "\nuntrained") for g in range(6)])
    ax.set_ylabel("own group vs same-status groups:\nAUROC (95% bootstrap CI)")
    ax.set_title(f"{name}, 480 queries: cosine over which weights?  * Holm p<0.05", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "plots" / "subsets.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "dots":
        dots(sys.argv[2], sys.argv[3])
    else:
        analyze(sys.argv[2], sys.argv[3])
