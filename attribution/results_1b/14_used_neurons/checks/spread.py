"""Added 2026-12-11 for RESULTS.md, not in the spec. Reads out/<run>/used.json only (no model).
Per group and class: mean, standard error over the sampled neurons, median, share with a positive effect,
share of the summed positive effect held by the 8 largest of 150; the mask's mean by layer; the largest neurons."""
import json, numpy as np
from collections import defaultdict
NAMES = {"run6": "Neuron", "hybrid": "Hybrid", "runC": "Layer-3"}
for run in ["run6", "hybrid", "runC"]:
    rows = json.load(open(f"../out/{run}/used.json"))["rows"]
    print(f"== {NAMES[run]}: {len(rows)} rows")
    by = defaultdict(list)
    for r in rows: by[(r["group"], r["cls"])].append(r)
    for (g, c), rs in sorted(by.items()):
        for k in ["reset@0.05", "reset@0.25", "mean"]:
            x = np.array([r[k] for r in rs]); top = np.sort(x)[::-1]
            print(f"  g{g} {c:5s} {k:10s} n {len(x)} mean {x.mean():+.5f} se {x.std(ddof=1)/np.sqrt(len(x)):.5f} "
                  f"median {np.median(x):+.6f} positive {np.mean(x > 0):.2f} top-8 share of positive sum {top[:8].sum()/x[x > 0].sum():.2f}")
    for k in ["reset@0.25", "mean"]:
        L = defaultdict(list)
        for r in rows:
            if r["cls"] == "own": L[r["layer"]].append(r[k])
        print(f"  mask neurons, {k}, mean by layer:", {l: round(float(np.mean(v)), 5) for l, v in sorted(L.items())})
        t = sorted(rows, key=lambda r: -r[k])[:6]
        print(f"  largest, {k}:", [(r["group"], r["cls"], f"L{r['layer']}.{r['neuron']}", round(r[k], 3), "reset@0.25", round(r["reset@0.25"], 4)) for r in t])
