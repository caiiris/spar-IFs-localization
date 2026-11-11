"""q6_owner_low.py split further, B and C: attention vs MLP, and MLP neurons by
type, at the owner's layers.

1. Attention q, k, v, o (never trained in these runs; stationarity predicts no
   extra owner drop): owner vs others, log2, of coherence, U and M; change from
   base; by token type.
2. MLP neurons at each owned layer split into quartiles by
   - how far training moved the neuron: ||W_final - W_base|| over its gate row,
     up row and down column;
   - activation selectivity: log2 of the owner's mean a^2 over web text's.
   Per quartile, U and M pooled over the quartile's neurons; owner vs others,
   log2 coherence, final and base; and change from base, owner vs others.
   Stationarity predicts the owner's extra drop concentrates where it moved
   the weights.

    python q6_split.py
"""

import glob

import numpy as np
import torch
from safetensors import safe_open

MLP = ["gate", "up", "down"]
ATTN = ["q", "k", "v", "o"]
TRAINED = ["0", "3", "5"]
BASE = glob.glob("/mnt/ssd-cluster/homes/q_iris/hf/hub/models--allenai--OLMo-2-0425-1B/snapshots/*/")[0]
MODELS = {"runB": "/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_twolayer_L8to13/full",
          "runC": "/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_threelayer_L5to13/full"}


def tensors(path):
    files = sorted(glob.glob(path.rstrip("/") + "/*.safetensors"))
    where = {}
    for f in files:
        with safe_open(f, "pt") as h:
            for k in h.keys():
                where[k] = f
    return where


def get(where, key):
    with safe_open(where[key], "pt") as h:
        return h.get_tensor(key).float()


def owned(own):
    return {L: str(own[L][0]) for L in range(16) if own[L][0] >= 0 and (own[L] == own[L][0]).all()}


def ua(z, c, sel=None, prefix=""):
    """U, M [S, L]; MLP matrix c pooled over neurons in sel [L, F] (or all), or attention c."""
    N = z["nrows"].reshape(len(z["sources"]), -1).sum(1)[:, None]
    if c in ATTN:
        k = ATTN.index(c)
        rs = z[f"{prefix}attn_rowsq"][:, :, k]
        ss = z[f"{prefix}attn_sumsq"]
        ss = ss[:, :, k] if ss.ndim == 3 else ss[:, 0, :, k]
    else:
        rs = z[f"{prefix}rowsq_{c}"]
        ss = z[f"{prefix}sumsq_{c}"]
        ss = ss if ss.ndim == 3 else ss[:, 0]
        if sel is not None:
            rs, ss = rs * sel, ss * sel
        rs, ss = rs.sum(-1), ss.sum(-1)
    return (ss - rs) / (N * (N - 1)), rs / N


def owner_vs(X, col, ol):
    return np.array([np.log2(X[col[g], L] / np.mean([X[col[s], L] for s in TRAINED if s != g])) for L, g in ol.items()])


def change(X, Xb, col, ol):
    own = np.mean([np.log2(X[col[g], L] / Xb[col[g], L]) for L, g in ol.items()])
    oth = np.mean([np.mean([np.log2(X[col[s], L] / Xb[col[s], L]) for s in TRAINED if s != g]) for L, g in ol.items()])
    return own, oth


for run in ["runB", "runC"]:
    z, b = np.load(f"e1_{run}.npz"), np.load("e1_base.npz")
    t, tb = np.load(f"e1t_{run}.npz"), np.load("e1t_base.npz")
    col = {str(s): i for i, s in enumerate(z["sources"])}
    ol = owned(z["owner"])
    print(f"\n== {run}, owned layers {list(ol)}")
    print(" 1. attention (not trained): owner vs others log2 [coherence | U | M], final (base); change from base owner / others")
    for c in ATTN:
        U, M = ua(z, c)
        Ub, Mb = ua(b, c)
        co, cb = owner_vs(U / M, col, ol), owner_vs(Ub / Mb, col, ol)
        cu, cm = owner_vs(U, col, ol), owner_vs(M, col, ol)
        do, dx = change(U / M, Ub / Mb, col, ol)
        tok = []
        for st in ["answer", "question", "prose"]:
            Ut, Mt = ua(t, c, prefix=f"{st}_")
            tok.append(f"{st} {owner_vs(Ut / Mt, col, ol).mean():+.2f}")
        print(f"    {c}: coh {co.mean():+.2f} ({cb.mean():+.2f}) low {(co < 0).sum()}/{len(co)} | U {cu.mean():+.2f} | M {cm.mean():+.2f}"
              f" | final/base owner {do:+.2f} others {dx:+.2f} | " + ", ".join(tok))

    fin, base = tensors(MODELS[run]), tensors(BASE)
    moved = np.zeros((16, 8192))
    for L in ol:
        for c in MLP:
            k = f"model.layers.{L}.mlp.{c}_proj.weight"
            d = (get(fin, k) - get(base, k)).square()
            moved[L] += (d.sum(1) if c != "down" else d.sum(0)).numpy()
    moved = np.sqrt(moved)
    web = col["-1"]
    sel_act = np.zeros((16, 8192))
    for L, g in ol.items():
        sel_act[L] = np.log2((z["act_sq"][col[g], L] / z["ntok"][col[g]] + 1e-12) / (z["act_sq"][web, L] / z["ntok"][web] + 1e-12))
    print(" 2. MLP neurons at owned layers by quartile (Q1 lowest .. Q4 highest), pooled over the quartile:")
    print("    owner vs others log2 coherence, final (base); change from base owner / others")
    for name, score in [("moved by training", moved), ("owner activation selectivity", sel_act)]:
        print(f"   -- {name}")
        q = np.zeros((16, 8192), dtype=int) - 1
        for L in ol:
            q[L] = np.searchsorted(np.quantile(score[L], [0.25, 0.5, 0.75]), score[L])
        for c in MLP:
            cells = []
            for k in range(4):
                sel = (q == k)
                U, M = ua(z, c, sel)
                Ub, Mb = ua(b, c, sel)
                co, cb = owner_vs(U / M, col, ol), owner_vs(Ub / Mb, col, ol)
                do, dx = change(U / M, Ub / Mb, col, ol)
                cells.append(f"Q{k + 1} {co.mean():+.2f} ({cb.mean():+.2f}) {do:+.1f}/{dx:+.1f}")
            print(f"    {c:5s} " + " | ".join(cells))
    if run == "runB":
        frac = [float(np.mean(moved[L] > 0)) for L in ol]
        print(f"   share of neurons moved at all, per owned layer: {np.round(frac, 3)}; median movement {np.median(moved[list(ol)]):.3g}")
