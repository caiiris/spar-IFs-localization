"""Analyse q7_decay.py: is the mean gradient on owned MLP neurons held against decay?

Per owned layer, matrix and neuron, for web text, the owner, and the other two
trained groups, and for training's own combination on owned weights
(p_web g_web + p_owner g_owner, p = share of the pack):
  - cos(g, w), cos(g, w_base), cos(g, dW), and the null cos(g, w of the
    neighbouring neuron);
  - share of elements with sign(g) = -sign(w) (0.5 = chance);
  - regression g ~ a w_base + b dW over the neuron's elements; decay predicts
    a and b both negative and about equal (a/b ~ 1), "still moving" b < 0
    with a ~ 0. Reported: share of neurons with a < 0, with b < 0, median a/b.
Medians over neurons, by movement quartile (||dW|| over gate row, up row,
down column), for each half of the rows separately.

    python q7_decay_analyze.py q7_runB.npz q7_runC.npz \
        q7_base.npz:runB:q7_runB.npz q7_base.npz:runC:q7_runC.npz   (base: layout and movement of each run)
"""

import json
import sys

import numpy as np

TRAINED = ("0", "3", "5")
COMPS = ("gate", "up", "down")
OWNED = {"runB": {8: "0", 9: "3", 10: "5", 11: "0", 12: "3", 13: "5"},
         "runC": {5: "0", 6: "3", 7: "5", 8: "0", 9: "3", 10: "5", 11: "0", 12: "3", 13: "5"}}
np.seterr(all="ignore")
counts = json.load(open("rows.json"))["counts"]
share = {s: counts[s] / sum(counts.values()) for s in counts}


def stats(z, h, s_idx, L, ci, coef=None):
    """Per-neuron stats; s_idx a source index, or coef = {source index: weight} (linear stats only)."""
    lin = lambda k: (z[k][h, s_idx, L, ci] if coef is None else sum(w * z[k][h, i, L, ci] for i, w in coef.items()))
    gwb, gdw, gsh = lin("gwb"), lin("gdw"), lin("gshift")
    wbwb, dwdw, wbdw = z["wbwb"][L, ci], z["dwdw"][L, ci], z["wbdw"][L, ci]
    ww = wbwb + 2 * wbdw + dwdw
    det = wbwb * dwdw - wbdw ** 2
    a = (dwdw * gwb - wbdw * gdw) / det
    b = (wbwb * gdw - wbdw * gwb) / det
    out = {"a<0": (a < 0).astype(float), "b<0": (b < 0).astype(float), "a/b": a / b}
    if coef is None:
        gg = z["gg"][h, s_idx, L, ci]
        out.update(cos_w=(gwb + gdw) / np.sqrt(gg * ww), cos_wb=gwb / np.sqrt(gg * wbwb),
                   cos_dw=gdw / np.sqrt(gg * dwdw), cos_null=gsh / np.sqrt(gg * ww),
                   sign=z["signagree"][h, s_idx, L, ci] / 2048)
    return out


for path in sys.argv[1:]:
    path, run, movefile = (path.split(":") + [None, None])[:3]
    run = run or ("runB" if "runB" in path else "runC")
    z = dict(np.load(path))
    src = [str(s) for s in z["sources"]]
    si = {s: i for i, s in enumerate(src)}
    moved = np.sqrt(np.load(movefile or path)["dwdw"].sum(1))  # [L, F]
    base = movefile is not None
    print(f"== {run} ({path}, movement from {movefile or path}); pack shares web {share['-1']:.3f}, group ~{share['0']:.3f}")
    for ci, c in enumerate(COMPS):
        print(f"  -- {c}")
        for h in (0, 1):
            acc = {}
            for L, g in OWNED[run].items():
                q = np.searchsorted(np.quantile(moved[L], [0.25, 0.5, 0.75]), moved[L])
                others = [s for s in TRAINED if s != g]
                roles = {"web": stats(z, h, si["-1"], L, ci), "owner": stats(z, h, si[g], L, ci)}
                for k, o in enumerate(others):
                    roles[f"other{k}"] = stats(z, h, si[o], L, ci)
                roles["train (web+owner)"] = stats(z, h, None, L, ci, coef={si["-1"]: share["-1"], si[g]: share[g]})
                for role, st in roles.items():
                    r = "others" if role.startswith("other") else role
                    for k, v in st.items():
                        for qq in range(4):
                            acc.setdefault((r, k, qq), []).append(v[q == qq])
            print(f"     half {h}: median over neurons, Q1 (moved least) .. Q4 (moved most)")
            for r in ["web", "owner", "others"] + ([] if base else ["train (web+owner)"]):
                keys = ["cos_w", "cos_wb", "cos_dw", "cos_null", "sign"] if r != "train (web+owner)" else []
                keys = ["cos_w", "cos_null", "sign"] if base else keys + ["a<0", "b<0", "a/b"]
                cells = []
                for k in keys:
                    agg = np.nanmean if k in ("a<0", "b<0") else np.nanmedian
                    vals = [agg(np.concatenate(acc[(r, k, qq)])) for qq in range(4)]
                    cells.append(f"{k} " + "/".join(f"{v:.3f}" if k in ("sign", "a<0", "b<0") else f"{v:+.3f}" for v in vals))
                print(f"       {r:18s} " + " | ".join(cells))
