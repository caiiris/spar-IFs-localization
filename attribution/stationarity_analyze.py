"""Analysis of stationarity.py outputs.

Per layer and block (MLP = gate+up+down, attention = q+k+v+o), for each source:
  shared = |E g|^2 / E|g|^2, the share of a row's squared gradient that is the
  source's common direction. |E g|^2 is estimated without bias from the sum S
  and the row norms: (|S|^2 - sum_i |g_i|^2) / (N (N-1)).
  web_cos = cosine between E g_web and E g_source (cross terms of independent
  samples are unbiased; normalised by the unbiased norms).
Prediction at a resting point of masked training: a trained group's shared
direction is smallest on its own mask layers, relative to other trained groups
at the same layer, and points against the web gradient there.

Run 6 (neuron masks): per group g and neuron owner h, mean |S_g|^2 over h's
neurons in each layer, log, double-centred over (g, h) per layer.

    python stationarity_analyze.py    # reads $A/stationarity/*.npz, writes $A/stationarity/analysis/
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

A = Path("/mnt/ssd-1/iris_runs/lacuna/attribution")
MASKS = {"full_runB": {0: [8, 11], 3: [9, 12], 5: [10, 13]},
         "full_runC": {0: [5, 8, 11], 3: [6, 9, 12], 5: [7, 10, 13]}}
TRAINED = [0, 3, 5]
BLOCKS = {"mlp": ["gate_proj", "up_proj", "down_proj"], "attn": ["q_proj", "k_proj", "v_proj", "o_proj"]}


def layer_stats(z):
    """Also own_align: C[g,g] - mean over other same-status groups h of C[g,h],
    with C[a,b] = E g_a . E g_b / sqrt(E|g_a|^2 E|g_b|^2), the doc-level analogue
    of what group AUROC rewards for group g's queries."""
    names = list(z["names"])
    src = list(z["sources"])
    N = int(z["n_rows"])
    sn, rn, cos = z["sum_norm"], z["row_norm"], z["cos"]
    S = len(src)
    rows = []
    for L in range(16):
        for blk, mats in BLOCKS.items():
            ks = [names.index(f"model.layers.{L}.{'mlp' if blk == 'mlp' else 'self_attn'}.{m}") for m in mats]
            R2 = (rn[:, :, ks] ** 2).sum(2).sum(1)
            G = np.array([[sum(cos[a, b, k] * sn[a, k] * sn[b, k] for k in ks) for b in range(S)] for a in range(S)])
            G = G / N ** 2
            G[np.diag_indices(S)] = (np.diag(G) * N ** 2 - R2) / (N * (N - 1))
            row2 = R2 / N
            C = G / np.sqrt(np.outer(row2, row2))
            mean2 = np.diag(G)
            w = src.index(-1)
            for a, s in enumerate(src):
                peers = [src.index(h) for h in (TRAINED if s in TRAINED else [1, 2, 4]) if h != s]
                rows.append(dict(layer=L, block=blk, source=s, shared=mean2[a] / row2[a], mean_norm2=mean2[a],
                                 row_norm2=row2[a],
                                 own_align=np.nan if s == -1 else C[a, a] - C[a, peers].mean(),
                                 web_cos=np.nan if s == -1 else G[w, a] / np.sqrt(max(mean2[w], 1e-30) * max(mean2[a], 1e-30))))
    return pd.DataFrame(rows)


def contrast(df, masks):
    """Own mask layers vs other trained groups at the same layers, log shared."""
    m = df[(df.block == "mlp") & df.source.isin(TRAINED)].copy()
    m["log_shared"] = np.log10(m.shared.clip(lower=1e-12))
    out = []
    for g, Ls in masks.items():
        for L in Ls:
            x = m[m.layer == L].set_index("source")
            out.append(dict(group=g, layer=L, own=x.log_shared[g], others=x.log_shared.drop(g).mean(),
                            own_align=x.own_align[g], others_align=x.own_align.drop(g).mean(),
                            own_web_cos=x.web_cos[g], others_web_cos=x.web_cos.drop(g).mean()))
    return pd.DataFrame(out)


def run6_neurons(z):
    mask = torch.load(Path.home() / "lacuna/training-runs/cpt1B_complete48_qafmt_mlponly/mask.pt", map_location="cpu")
    src = list(z["sources"])
    nd = z["neuron_dot"]
    rows = []
    for L in range(14):
        bits = mask[f"model.layers.{L}.mlp.gate_proj.weight"].view(8192, 2048)[:, 0].numpy()
        M = np.zeros((6, 6))
        W = np.zeros(6)
        for h in range(6):
            sel = ((bits >> h) & 1).astype(bool)
            for g in range(6):
                M[g, h] = np.log10(nd[src.index(g), src.index(g), L, sel].mean())
            W[h] = nd[src.index(-1), src.index(h), L, sel].sum() / np.sqrt(
                nd[src.index(-1), src.index(-1), L, sel].sum() * nd[src.index(h), src.index(h), L, sel].sum())
        Mc = M - M.mean(0, keepdims=True) - M.mean(1, keepdims=True) + M.mean()
        for g in range(6):
            rows.append(dict(layer=L, group=g, own_minus_rest=Mc[g, g] - np.delete(Mc[g], g).mean(),
                             web_cos_own_neurons=W[g]))
    return pd.DataFrame(rows)


def main():
    out = A / "stationarity" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for f in sorted((A / "stationarity").glob("*.npz")):
        if f.stem.startswith("smoke"):
            continue
        z = np.load(f)
        df = layer_stats(z)
        df.to_csv(out / f"{f.stem}_layers.csv", index=False)
        stats[f.stem] = df
        print(f"== {f.stem}: shared share of row gradient (MLP, x1e3) by layer; rows are sources")
        p = df[df.block == "mlp"].pivot(index="source", columns="layer", values="shared") * 1e3
        print(p.round(2).to_string())
        print(f"{f.stem}: web cosine with each group (MLP)")
        print(df[(df.block == "mlp") & (df.source != -1)].pivot(index="source", columns="layer", values="web_cos").round(2).to_string())
        for run, masks in MASKS.items():
            if f.stem in (run, "base"):
                c = contrast(df, masks)
                c.to_csv(out / f"{f.stem}_vs_{run}_masks_contrast.csv", index=False)
                print(f"{f.stem} with {run}'s masks: log10 shared, own group vs other trained groups at its mask layers")
                print(c.round(3).to_string(index=False))
                print(f"  mean own - others: {(c.own - c.others).mean():+.3f} log10")
                print(f"  own-group alignment: own < others in {(c.own_align < c.others_align).sum()} of {len(c)}; "
                      f"mean own {c.own_align.mean() * 1e3:.2f} vs others {c.others_align.mean() * 1e3:.2f} (x1e3)")
        if f.stem == "full_run6":
            r6 = run6_neurons(z)
            r6.to_csv(out / "full_run6_neurons.csv", index=False)
            print("run6 neurons: log10 |S_g|^2 on own neurons minus other groups' neurons (double-centred), and web cosine on own neurons")
            print(r6.pivot(index="group", columns="layer", values="own_minus_rest").round(2).to_string())
            print(r6.pivot(index="group", columns="layer", values="web_cos_own_neurons").round(2).to_string())

    names = [n for n in ["base", "full_run6", "full_runB", "full_runC"] if n in stats]
    fig, axes = plt.subplots(3, len(names), figsize=(4.2 * len(names), 10), squeeze=False)
    col = {-1: "k", 0: "tab:blue", 3: "tab:orange", 5: "tab:green", 1: "0.6", 2: "0.7", 4: "0.8"}
    for j, n in enumerate(names):
        df = stats[n][stats[n].block == "mlp"]
        for s in [-1, 0, 3, 5, 1, 2, 4]:
            d = df[df.source == s]
            lab = "web" if s == -1 else f"group {s}"
            axes[0, j].plot(d.layer, d.shared.clip(lower=1e-6), "-o", ms=3, color=col[s], label=lab, lw=1.5 if s in TRAINED + [-1] else 0.8)
            if s != -1:
                axes[1, j].plot(d.layer, d.own_align, "-o", ms=3, color=col[s], label=lab, lw=1.5 if s in TRAINED else 0.8)
                axes[2, j].plot(d.layer, d.web_cos, "-o", ms=3, color=col[s], label=lab, lw=1.5 if s in TRAINED else 0.8)
        for g, Ls in MASKS.get(n, {}).items():
            for L in Ls:
                for ax in axes[:, j]:
                    ax.axvspan(L - 0.4, L + 0.4, color=col[g], alpha=0.15)
        axes[0, j].set_yscale("log")
        axes[0, j].set_title(n, fontsize=10)
        axes[1, j].axhline(0, color="k", lw=0.5)
        axes[2, j].axhline(0, color="k", lw=0.5)
        axes[2, j].set_xlabel("layer (MLP)")
    axes[0, 0].set_ylabel("shared direction |E g|² / E|g|²")
    axes[1, 0].set_ylabel("own-group alignment\n(own minus same-status groups)")
    axes[2, 0].set_ylabel("cosine(E g_web, E g_group)")
    axes[0, -1].legend(fontsize=7)
    fig.suptitle("Resting-point test: shaded = that group's mask layers", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "stationarity.png", dpi=130)
    print("STATIONARITY_ANALYSIS_DONE")


if __name__ == "__main__":
    main()
