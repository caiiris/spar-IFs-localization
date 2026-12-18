"""M1, M2, M3, M5 (protocol §1.5) for every per-neuron score of a run. CPU.

    python metrics.py RUN [--test 02_scores] [--extra NAME=path.npy ...]

Reads <test>/<run>/grad.npz and act.npz (scores.py). `--extra` adds a score saved elsewhere as [6, layers, neurons]
(e.g. the Matryoshka score). Writes <test>/<run>/metrics.json and metrics.md.

Every score is oriented so that higher = "more this group's". For a group g with a mask:
  M1  where the k top units lie (k = 100, 1,000, 1% of units): own mask / other groups' masks / web-only neurons of masked
      layers / the rest, next to each class's share of all units
  M2  AUROC, g's score on g's masked units against the other trained groups' masked units
      (Neuron: also within each layer, mean over layers)
  M3  AUROC within a layer, g's masked units against the layer's unmasked units, mean over g's layers. Three numbers:
      g's queries, the other trained groups' queries on the same units, the untrained groups' queries on the same units
  M5  Spearman over units between the score from half a and half b of the prompts
"""
import argparse
import json

import numpy as np
from scipy.stats import rankdata, spearmanr

import common as C


def auroc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def contrast(a, kind, eps=1e-8):
    """a [6, L, ff] mean activation per group -> a score per group against the other five groups."""
    others = (a.sum(0, keepdims=True) - a) / 5
    if kind == "ratio":
        return a / (others + eps)
    if kind == "diff":
        return a - others
    return (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + eps)


def load_scores(d, extra):
    """name -> dict(all=[6, L, ff], a=..., b=...) (halves may be missing); 'nogroup' scores are [L, ff]."""
    S, flat = {}, {}
    if (d / "grad.npz").exists():
        z = np.load(d / "grad.npz")
        for k in ("firstorder", "gradnorm", "snip", "fisher"):
            if k in z:
                S[k] = dict(a=z[k][:, 0], b=z[k][:, 1], all=z[k][:, 2])
        if "dwnorm" in z:
            flat["dwnorm"] = z["dwnorm"]
    if (d / "grad_base.npz").exists():
        z = np.load(d / "grad_base.npz")
        for k in ("gradnorm", "snip", "fisher"):
            S[k + "@base"] = dict(a=z[k][:, 0], b=z[k][:, 1], all=z[k][:, 2])
    if (d / "act.npz").exists():
        z = np.load(d / "act.npz")
        n = z["n"].astype(float)                                      # [6, 2]
        w = (n / n.sum(1, keepdims=True).clip(min=1))[None, :, :, None, None]
        for pi, pos in enumerate(z["pos"]):
            for src, tag in (("act_full", ""), ("act_base", "@base")):
                x = z[src][pi]                                        # [6, 2, L, ff]
                for kind in ("ratio", "diff", "z"):
                    S[f"act_{kind}_{pos}{tag}"] = dict(a=contrast(x[:, 0], kind), b=contrast(x[:, 1], kind), all=contrast((x * w[0]).sum(1), kind))
            x = z["act_diff"][pi]
            S[f"actchange_{pos}"] = dict(a=x[:, 0], b=x[:, 1], all=(x * w[0]).sum(1))
    for e in extra:
        name, path = e.split("=")
        S[name] = dict(all=np.load(path))
    return S, flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--test", default="02_scores")
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    d = C.RES / (("_toy_test/" if a.run == "toy" else "") + a.test) / "out" / a.run
    cls = C.load_units(a.run)
    L, ff = cls.shape
    S, flat = load_scores(d, a.extra)
    trained = C.TRAINED[a.run]
    untrained = [g for g in range(6) if g not in trained]
    anymask = np.isin(cls, trained)
    unm_in_layer = (cls == C.WEB) if (cls == C.WEB).any() else np.zeros_like(anymask)
    ks = {"100": 100, "1000": 1000, "1%": int(0.01 * L * ff)}
    out = dict(run=a.run, model=C.NAMES[a.run], units=int(L * ff), k=ks, scores={},
               note="M3 third number uses the untrained groups' queries; never-trained people (Q-null) are not built yet")

    def m1(s, g):
        order = np.argsort(-s.ravel())
        c = cls.ravel()
        classes = dict(own=(c == g) if g is not None else anymask.ravel(), other=anymask.ravel() & (c != g) if g is not None else np.zeros(L * ff, bool),
                       web=unm_in_layer.ravel(), rest=~anymask.ravel() & ~unm_in_layer.ravel())
        r = {name: {k: float(m[order[:n]].mean()) for k, n in ks.items()} | {"chance": float(m.mean())} for name, m in classes.items()}
        return r

    def m3(s, g):
        """mean over g's layers of AUROC(masked g, unmasked of the same layer)."""
        v = [auroc(s[l][cls[l] == g], s[l][unm_in_layer[l]]) for l in range(L) if (cls[l] == g).any() and unm_in_layer[l].any()]
        return float(np.mean(v)) if v else None

    for name, sc in S.items():
        rows = {}
        for g in trained:
            s = sc["all"][g]
            r = dict(M1=m1(s, g))
            others = anymask & (cls != g)
            r["M2"] = auroc(s[cls == g], s[others])
            if a.run in ("run6", "toy"):
                r["M2_within_layer"] = float(np.mean([auroc(s[l][cls[l] == g], s[l][others[l]]) for l in range(L) if (cls[l] == g).any() and others[l].any()]))
            r["M3_own_queries"] = m3(s, g)
            if r["M3_own_queries"] is not None:
                r["M3_other_trained_queries"] = float(np.mean([m3(sc["all"][h], g) for h in trained if h != g]))
                r["M3_untrained_queries"] = float(np.mean([m3(sc["all"][h], g) for h in untrained])) if untrained else None
            if "a" in sc:
                r["M5"] = float(spearmanr(sc["a"][g].ravel(), sc["b"][g].ravel()).statistic)
            rows[str(g)] = r
        out["scores"][name] = rows
    for name, s in flat.items():       # no group argument: M1 and M3 only
        out["scores"][name] = {str(g): dict(M1=m1(s, g), M3_own_queries=m3(s, g)) for g in trained}
    json.dump(out, open(d / "metrics.json", "w"), indent=1)

    def rng(v):
        v = [x for x in v if x is not None]
        return "" if not v else f"{np.mean(v):.2f} ({min(v):.2f} to {max(v):.2f})"

    cols = ["M1 own, top 1%", "M2", "M2_within_layer", "M3_own_queries", "M3_other_trained_queries", "M3_untrained_queries", "M5"]
    lines = [f"# Metrics, {C.NAMES[a.run]}", "", f"Mean over the {len(trained)} trained groups (range). Chance for M1 own: {np.mean([(cls == g).mean() for g in trained]):.3f}; for the AUROCs: 0.50.", "",
             "| Score | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, rows in out["scores"].items():
        get = lambda c: [r["M1"]["own"]["1%"] if c.startswith("M1") else r.get(c) for r in rows.values()]
        lines.append(f"| {name} | " + " | ".join(rng(get(c)) for c in cols) + " |")
    open(d / "metrics.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
