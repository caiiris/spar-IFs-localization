"""33_pooled_metrics: detection, specificity and recovery with every candidate neuron ranked together. CPU, saved arrays.
Spec: results_1b/33_pooled_metrics/SPEC.md.

    python pooled.py            ->  results_1b/33_pooled_metrics/out/{metrics.json, tables.md}

U = MLP neurons of layers 0-13 or 0-15. M_g = group g's mask, M = union of the trained groups' masks.
  spec  M_g against M \\ M_g          tdet  M_g against U \\ M (with s_g, with other trained groups' s_h, with untrained s_h)
  any   M against U \\ M              rec   M_g against U \\ M_g
  top   share of the top 100 / top 1% of U in M_g and in M
Layer-normalized versions (hat, tilde) for scores that are never negative.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

import common as C
from metrics import load_scores

OUT = C.RES / "33_pooled_metrics" / "out"
OLD = Path(__file__).resolve().parents[1] / "gradient_mechanism" / "results" / "e21" / "e20_r6.npz"
OLDC = Path(__file__).resolve().parents[1] / "results" / "per_weight" / "runC" / "neuron_factors.npz"
POPS = {"layers 0-13": 14, "layers 0-15": 16}


def auroc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def scores_of(run):
    """name -> (array, kind). kind 'group': [6, 16, ff], one score per query group; 'own': {g: [16, ff]}; 'flat': [16, ff]."""
    S, src = {}, {}
    d = C.RES / "02_scores" / "out" / run
    s2, flat = load_scores(d, [])
    for k, name in (("gradnorm", "Query-gradient norm"), ("snip", "SNIP"), ("fisher", "Fisher"), ("act_ratio_answer", "Activation contrast (answer)"),
                    ("firstorder", "First order")):
        if k in s2:
            S[name], src[name] = ("group", s2[k]["all"]), "02_scores"
    if "dwnorm" in flat:
        S["Weight-change norm"], src["Weight-change norm"] = ("flat", flat["dwnorm"]), "02_scores"
    f = C.RES / "18_split" / "out" / run / "split.npz"
    if f.exists():
        S["Output-weight norm"], src["Output-weight norm"] = ("flat", np.load(f)["wdown"]), "18_split"
    f = C.RES / "08_person_controls" / "out" / run / "group_map.npz"
    if f.exists():
        z = np.load(f)
        wi = list(z["where"]).index("last")
        S["Circuit contrast (last token)"], src["Circuit contrast (last token)"] = ("group", z["map"][wi].sum(0).reshape(6, 16, -1)), "08_person_controls"
    own = {}
    for g in C.TRAINED[run]:
        f = C.RES / "04_mattr" / "out" / run / f"mattr_g{g}_uniform.npz"
        if f.exists():
            own[g] = np.load(f)["scores"][:16 * 8192].reshape(16, 8192)
    if len(own) == len(C.TRAINED[run]):
        S["Learned restore masks"], src["Learned restore masks"] = ("own", own), "04_mattr (uniform)"
    if run == "run6":
        z = np.load(OLD)
        for name, a in (("EK-FAC (older tuned run)", z["run|ekfac|abs_r"].sum(2)), ("Raw gradient product (older tuned run)", z["run|raw|abs_r"].sum(2)),
                        ("Document-gradient norm (older tuned run)", np.sqrt(z["run|d2"].sum(2))), ("Query-gradient norm (older tuned run)", np.sqrt(z["run|q2"].sum(2))),
                        ("Document gradient after the inverse Hessian (older tuned run)", np.sqrt(z["run|u2"].sum(2)))):
            S[name], src[name] = ("group", a), "e20_r6.npz"
    if run == "runC" and OLDC.exists():
        z = np.load(OLDC)
        for name, a in (("EK-FAC (older tuned run)", z["abs_r"].sum(2)), ("Document-gradient norm (older tuned run)", np.sqrt(z["d2"].sum(2))),
                        ("Query-gradient norm (older tuned run)", np.sqrt(z["q2"].sum(2))),
                        ("Document gradient after the inverse Hessian (older tuned run)", np.sqrt(z["u2"].sum(2)))):
            S[name], src[name] = ("group", a), "per_weight/runC"
    return S, src


def evaluate(s_of, cls, trained, nl, other_trained=True):
    """s_of(h) -> [16, ff] score from query group h (or None). Returns per-group dicts."""
    c = cls[:nl]
    M = np.isin(c, trained)
    unm = ~M
    untrained = [g for g in range(6) if g not in trained]
    k1 = int(0.01 * c.size)
    out = {}
    for g in trained:
        s = s_of(g)[:nl]
        own = c == g
        r = dict(spec=auroc(s[own], s[M & ~own]), tdet=auroc(s[own], s[unm]), any=auroc(s[M], s[unm]), rec=auroc(s[own], s[~own]))
        order = np.argsort(-s.ravel())
        for k, n in (("100", 100), ("1%", k1)):
            r[f"top{k}_own"], r[f"top{k}_any"] = float(own.ravel()[order[:n]].mean()), float(M.ravel()[order[:n]].mean())
        r["chance_own"], r["chance_any"] = float(own.mean()), float(M.mean())
        if other_trained:
            v = [auroc(s_of(h)[:nl][own], s_of(h)[:nl][unm]) for h in trained if h != g]
            r["tdet_other"], r["tdet_diff"] = float(np.mean(v)), r["tdet"] - float(np.mean(v))
            if untrained:
                r["tdet_untrained"] = float(np.mean([auroc(s_of(h)[:nl][own], s_of(h)[:nl][unm]) for h in untrained]))
        out[str(g)] = r
    return out


def normalized(a, trained, nl):
    """a [6, 16, ff] non-negative -> hat, tilde (computed on the first nl layers; later layers left as they are)."""
    a = a.astype(np.float64)
    T = a.sum(2, keepdims=True)                                        # [6, 16, 1]
    hat = a / np.where(T > 0, T, 1)
    That = T[:, :nl] / T[:, :nl].sum(1, keepdims=True)
    Z = That / That[trained].mean(0, keepdims=True)
    tilde = hat.copy()
    tilde[:, :nl] = hat[:, :nl] / np.where(Z > 0, Z, 1)
    return hat, tilde


def fmt(rows, key, signed=False):
    v = [r[key] for r in rows.values() if r.get(key) is not None]
    if not v:
        return ""
    p = "+.2f" if signed else ".2f"
    return f"{np.mean(v):{p}} ({min(v):{p}} to {max(v):{p}})"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res, lines = {}, ["# 33_pooled_metrics: tables", "",
                      "Each cell: mean over the trained groups (lowest to highest group). Every AUROC ranks the named classes over all candidate layers together.",
                      "spec: M_g against the other trained groups' masks. tdet: M_g against unmasked candidates. any: all masks against unmasked. rec: M_g against every other candidate.", ""]
    for run in ("run6", "hybrid", "runC"):
        cls = C.load_units(run)
        trained = C.TRAINED[run]
        S, src = scores_of(run)
        res[run] = {}
        for pop, nl in POPS.items():
            res[run][pop] = dict(scores={}, normalized={}, projection={})
            c = cls[:nl]
            M = np.isin(c, trained)
            lines += [f"## {C.NAMES[run]}, {pop} ({c.size:,} neurons; in a trained group's mask {M.mean():.3f}; one group's mask {np.mean([(c == g).mean() for g in trained]):.3f})", "",
                      "| Score | spec | tdet, own prompts | tdet, other trained groups' prompts | tdet, untrained groups' prompts | tdet own − other | any | rec | top 100: own / any mask | top 1%: own / any mask | Source |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            for name, (kind, a) in S.items():
                if kind == "group":
                    rows = evaluate(lambda h: a[h], cls, trained, nl)
                elif kind == "own":
                    rows = evaluate(lambda h: a[h], cls, trained, nl, other_trained=False)
                else:
                    rows = evaluate(lambda h: a, cls, trained, nl, other_trained=False)
                    for r in rows.values():
                        r["spec"] = None                              # no group argument
                res[run][pop]["scores"][name] = rows
                lines.append(f"| {name} | {fmt(rows, 'spec')} | {fmt(rows, 'tdet')} | {fmt(rows, 'tdet_other')} | {fmt(rows, 'tdet_untrained')} | {fmt(rows, 'tdet_diff', True)} | "
                             f"{fmt(rows, 'any')} | {fmt(rows, 'rec')} | {fmt(rows, 'top100_own')} / {fmt(rows, 'top100_any')} | {fmt(rows, 'top1%_own')} / {fmt(rows, 'top1%_any')} | {src[name]} |")
            lines += ["", f"### {C.NAMES[run]}, {pop}: layer-normalized scores, all candidates ranked together", "",
                      "| Score | spec: s | hat s | tilde s | hat − s | rec: s | hat s | tilde s | hat − s | top 1% own: s | hat s | tilde s |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for name, (kind, a) in S.items():
                if kind != "group" or a.min() < 0:
                    continue
                hat, tilde = normalized(a, trained, nl)
                R = {v: evaluate(lambda h, x=x: x[h], cls, trained, nl, other_trained=False) for v, x in (("s", a), ("hat", hat), ("tilde", tilde))}
                res[run][pop]["normalized"][name] = R
                d = lambda k: f"{np.mean([R['hat'][g][k] - R['s'][g][k] for g in R['s']]):+.2f}"
                lines.append(f"| {name} | " + " | ".join(fmt(R[v], "spec") for v in R) + f" | {d('spec')} | " + " | ".join(fmt(R[v], "rec") for v in R) + f" | {d('rec')} | "
                             + " | ".join(fmt(R[v], "top1%_own") for v in R) + " |")
            f = C.RES / "30_group_projection" / "out" / run / "norms.npz"
            if f.exists():
                z = np.load(f)
                lines += ["", f"### {C.NAMES[run]}, {pop}: `30_group_projection` norms", "", "| Score | spec | rec | top 100 own | top 1% own |", "|---|---|---|---|---|"]
                for k, lab in (("raw", "question-gradient norm, raw"), ("ratio", "divided by the other five groups' mean norm"), ("global", "others projected out, all weights"),
                               ("module", "others projected out, per module")):
                    rows = evaluate(lambda h, k=k: z[k][h], cls, trained, nl, other_trained=False)
                    res[run][pop]["projection"][k] = rows
                    lines.append(f"| {lab} | {fmt(rows, 'spec')} | {fmt(rows, 'rec')} | {fmt(rows, 'top100_own')} | {fmt(rows, 'top1%_own')} |")
            lines.append("")
    json.dump(res, open(OUT / "metrics.json", "w"), indent=1)
    open(OUT / "tables.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
