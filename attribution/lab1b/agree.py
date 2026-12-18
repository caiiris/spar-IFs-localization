"""36_method_agreement: do the scores pick the same top neurons? CPU, saved per-group score files. Spec: results_1b/36_method_agreement/SPEC.md.

    python agree.py     ->  results_1b/36_method_agreement/out/{agree.json, tables.md}

Per query group, the top k neurons of layers 0-13 ranked together, for every per-group score `pooled.scores_of` loads.
Overlap of two scores' lists for the same group, next to: the same score for another group, the two scores for different groups.
"""
import json

import numpy as np
from scipy.stats import rankdata

import common as C
from pooled import scores_of

RUNS = ["run6", "runC", "hybrid"]
NL, KS = 14, (100, 1147)
OUT = C.RES / "36_method_agreement" / "out"
SHORT = {"Query-gradient norm": "Query grad", "SNIP": "SNIP", "Fisher": "Fisher", "Activation contrast (answer)": "Act. contrast", "First order": "First order",
         "Circuit contrast (last token)": "Circuit map", "Learned restore masks": "Restore masks", "EK-FAC (older tuned run)": "EK-FAC†",
         "Raw gradient product (older tuned run)": "Raw product†", "Document-gradient norm (older tuned run)": "Doc grad†",
         "Query-gradient norm (older tuned run)": "Query grad†", "Document gradient after the inverse Hessian (older tuned run)": "Doc grad, H⁻¹†"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    lines = ["# 36_method_agreement: tables", "",
             "Per query group, the top k neurons of layers 0-13 ranked together (114,688 candidates). Cells: mean over groups (lowest to highest group). "
             "† = older, tuned checkpoint; the rest are the untuned checkpoint. Descriptive, no tests.", ""]
    for run in RUNS:
        S, _ = scores_of(run)
        cls = np.asarray(C.load_units(run)).reshape(16, -1)[:NL].reshape(-1)
        tr = list(C.TRAINED[run])
        names, V = [], {}
        for n, (kind, a) in S.items():
            if n not in SHORT:
                continue
            if kind == "group":
                V[n] = {g: np.nan_to_num(np.asarray(a[g][:NL], np.float64).reshape(-1), nan=-np.inf) for g in tr}
            elif kind == "own":
                V[n] = {g: np.nan_to_num(np.asarray(a[g][:NL], np.float64).reshape(-1), nan=-np.inf) for g in tr}
            else:
                continue
            names.append(n)
        R = dict(names=names, groups=tr, k={})
        rk = {n: {g: rankdata(V[n][g]) for g in tr} for n in names}
        rho = np.full((len(names), len(names)), np.nan)
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if j > i:
                    rho[i, j] = np.mean([np.corrcoef(rk[a][g], rk[b][g])[0, 1] for g in tr])
        R["spearman"] = rho.tolist()
        lines += [f"## {C.NAMES[run]} (groups {tr})", ""]
        for k in KS:
            T = {n: {g: set(np.argpartition(-V[n][g], k)[:k].tolist()) for g in tr} for n in names}
            same = np.full((len(names), len(names), 3), np.nan)       # mean, min, max over groups
            cross = np.full((len(names), len(names)), np.nan)         # a for g against b for h != g
            comp = {}
            for i, a in enumerate(names):
                idx = {g: np.fromiter(T[a][g], int) for g in tr}
                comp[a] = [float(np.mean([(cls[idx[g]] == g).mean() for g in tr])),
                           float(np.mean([(np.isin(cls[idx[g]], [x for x in range(6) if x != g])).mean() for g in tr])),
                           float(np.mean([(~np.isin(cls[idx[g]], range(6))).mean() for g in tr]))]
                for j, b in enumerate(names):
                    if j >= i:
                        x = [len(T[a][g] & T[b][g]) / k for g in tr]
                        if j > i:
                            same[i, j] = [np.mean(x), np.min(x), np.max(x)]
                        cross[i, j] = np.mean([len(T[a][g] & T[b][h]) / k for g in tr for h in tr if h != g])
            R["k"][k] = dict(same=same.tolist(), cross=cross.tolist(), composition=comp)
            lines += [f"### Top {k:,} (chance {k / len(cls):.4f})", "",
                      "Same group, two scores: overlap of the lists. In brackets: the two scores' lists for two different groups (the part that does not depend on the group).", "",
                      "| | " + " | ".join(SHORT[n] for n in names[1:]) + " |", "|---|" + "---|" * (len(names) - 1)]
            for i, a in enumerate(names[:-1]):
                row = [f"{same[i, j, 0]:.2f} ({same[i, j, 1]:.2f}-{same[i, j, 2]:.2f}) [{cross[i, j]:.2f}]" if j > i else "" for j in range(1, len(names))]
                lines.append(f"| {SHORT[a]} | " + " | ".join(row) + " |")
            lines += ["", "| Score | Same score, two different groups | In the group's mask | In other masks | In no mask |", "|---|---|---|---|---|"]
            for i, a in enumerate(names):
                lines.append(f"| {SHORT[a]} | {cross[i, i]:.2f} | {comp[a][0]:.2f} | {comp[a][1]:.2f} | {comp[a][2]:.2f} |")
            lines.append("")
        lines += ["### Spearman correlation over all 114,688 neurons, same group (mean over groups)", "",
                  "| | " + " | ".join(SHORT[n] for n in names[1:]) + " |", "|---|" + "---|" * (len(names) - 1)]
        for i, a in enumerate(names[:-1]):
            lines.append(f"| {SHORT[a]} | " + " | ".join(f"{rho[i, j]:+.2f}" if j > i else "" for j in range(1, len(names))) + " |")
        lines.append("")
        res[run] = R
    json.dump(res, open(OUT / "agree.json", "w"), indent=1)
    open(OUT / "tables.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
