"""Split a saved route map (route.py map) by field. CPU, saved files only.
   python route_byfield.py            writes results_1b/21_fact_token/by_field.md (fact token, and 09_route's first token next to it)"""
import numpy as np, json, collections
import common as C

HEADS = ("12.11", "12.8", "11.3", "9.10", "15.9", "13.2")

def load(f):
    z = np.load(f, allow_pickle=True); meta = json.loads(str(z["meta"]))
    return z["restore"][:len(meta)], [tuple(s.split("|")) for s in z["nodes"]], meta

def person_mean(x, meta, sel):
    d = collections.defaultdict(list)
    for i, m in enumerate(meta):
        if sel[i] and not np.isnan(x[i, 0]): d[m["a"]].append(i)
    return np.stack([x[v].mean(0) for v in d.values()])

def main():
    lines = ["# Route map by field: fact token (`21_fact_token`) against first token (`09_route`)", "",
             "Built by `lab1b/route_byfield.py` from the saved maps. Restore; mean over people A. `name / read`: share of the gap carried by the residual",
             "stream at the name / at the read position. Interval: 95% bootstrap over people, for the read position.", ""]
    for run in ("run6", "runC", "hybrid"):
        lines += [f"## {C.NAMES[run]}", "", "| Field | Metric | Pairs (people) | After 8 | After 9 | After 11 | After 12 | " + " | ".join(HEADS) + " |", "|---|---|---|---|---|---|---|" + "---|" * len(HEADS)]
        for f in ("Birth City", "Driver's License", "Phone Number", "Email Address"):
            for tag, root in (("first", "09_route"), ("fact", "21_fact_token")):
                rs, nodes, meta = load(C.RES / root / "out" / run / "map_person.npz")
                ix = {n: j for j, n in enumerate(nodes)}
                sel = np.array([m["field"] == f for m in meta]); P = person_mean(rs, meta, sel); a = P.mean(0)
                rng = np.random.default_rng(0)
                def cell(l):
                    j = ix[("res", str(l), "last")]
                    b = np.percentile([P[rng.integers(0, len(P), len(P)), j].mean() for _ in range(1000)], [2.5, 97.5])
                    return f"{a[ix[('res', str(l), 'name')]]:.2f} / {a[j]:.2f} ({b[0]:.2f} to {b[1]:.2f})"
                n = int((sel & ~np.isnan(rs[:, 0])).sum())
                lines.append(f"| {f} | {tag} | {n} ({len(P)}) | " + " | ".join(cell(l) for l in (8, 9, 11, 12)) + " | " +
                             " | ".join(f"{a[ix[('head',) + tuple(h.split('.'))]]:.2f}" for h in HEADS) + " |")
        lines.append("")
    lines += extra()
    (C.RES / "21_fact_token" / "by_field.md").write_text("\n".join(lines))
    print("\n".join(lines))

FIELDS = ("Birth City", "Driver's License", "Phone Number", "Email Address")
SLUG = {"Birth City": "birth", "Driver's License": "driver", "Phone Number": "phone", "Email Address": "email"}


def extra():
    """Two more tables from saved files: the removal curve of each field's circuit, and how alike the fields' maps are."""
    L = ["## Taking the top nodes out (other person's values written in), per field", "",
         "From `out/RUN/circuit_person_FIELD.npz` (evaluation half). Share of the gap left. `random`: sets of the same size, matched by node kind",
         "and position class, mean of the draws. A swap, not an ablation: the removed nodes carry the other person.", "",
         "| Model | Field | Pairs | Top 8 out | Random 8 out | Top 32 out | Random 32 out | Top 48 out | Random 48 out |", "|---|---|---|---|---|---|---|---|---|"]
    for run in ("run6", "runC", "hybrid"):
        for f in FIELDS:
            fp = C.RES / "21_fact_token" / "out" / run / f"circuit_person_{SLUG[f]}.npz"
            if not fp.exists(): continue
            z = np.load(fp, allow_pickle=True); meta = json.loads(str(z["meta"])); rm = z["removal"][:len(meta)]
            lab = [s.split("|") for s in z["labels"]]; ok = ~np.isnan(rm[:, 0])
            def col(kind, n): return rm[ok][:, [j for j, (a, b, c) in enumerate(lab) if a == kind and int(b) == n]].mean()
            L.append(f"| {C.NAMES[run]} | {f} | {int(ok.sum())} | " + " | ".join(f"{col(k, n):.2f}" for n in (8, 32, 48) for k in ("top", "random")) + " |")
    L += ["", "## How alike are the fields' maps? (fact token)", "",
          "Correlation between two fields of the per-node restore values (mean over people). `name side`: the 16 MLP layers at the name tokens.",
          "`read side`: the 16 MLP layers at the read position and the 256 heads there. Correlations of means, no interval; pairs per field as in the tables above.", "",
          "| Model | Side | " + " | ".join(f"{a.split()[0]} / {b.split()[0]}" for i, a in enumerate(FIELDS) for b in FIELDS[i + 1:]) + " |", "|---|---|" + "---|" * 6]
    prof = {}
    for run in ("run6", "runC", "hybrid"):
        rs, nodes, meta = load(C.RES / "21_fact_token" / "out" / run / "map_person.npz")
        side = dict(name=[j for j, n in enumerate(nodes) if n[0] == "mlp" and n[2] == "name"],
                    read=[j for j, n in enumerate(nodes) if (n[0] == "mlp" and n[2] == "last") or n[0] == "head"])
        m = {f: person_mean(rs, meta, np.array([x["field"] == f for x in meta])).mean(0) for f in FIELDS}
        prof[run] = {f: m[f][side["name"]] for f in FIELDS}
        for s in ("name", "read"):
            L.append(f"| {C.NAMES[run]} | {s} side | " + " | ".join(f"{np.corrcoef(m[a][side[s]], m[b][side[s]])[0, 1]:.2f}" for i, a in enumerate(FIELDS) for b in FIELDS[i + 1:]) + " |")
    L += ["", "MLP at the name, restore per layer (0 to 15):", "", "| Model | Field | " + " | ".join(str(l) for l in range(16)) + " |", "|---|---|" + "---|" * 16]
    for run in prof:
        for f in FIELDS:
            L.append(f"| {C.NAMES[run]} | {f} | " + " | ".join(f"{v:.2f}" for v in prof[run][f]) + " |")
    return L + [""]


def figure():
    """Share of the gap at the read position after each layer: first answer token (dashed) against the token that holds the fact (solid)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"run6": "#d9730d", "runC": "#0f8b8d", "hybrid": "#5b3f9e"}
    fields = ("Driver's License", "Phone Number", "Birth City", "Email Address")
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9), sharey=True)
    rng = np.random.default_rng(0)
    for ax, f in zip(axs, fields):
        for run in ("run6", "runC", "hybrid"):
            for tag, root, ls in (("first", "09_route", (0, (4, 2))), ("fact", "21_fact_token", "-")):
                rs, nodes, meta = load(C.RES / root / "out" / run / "map_person.npz")
                ix = {n: j for j, n in enumerate(nodes)}
                P = person_mean(rs, meta, np.array([m["field"] == f for m in meta]))
                js = [ix[("res", str(l), "last")] for l in range(16)]
                y = P[:, js].mean(0)
                b = np.stack([P[rng.integers(0, len(P), len(P))][:, js].mean(0) for _ in range(500)])
                lo, hi = np.percentile(b, [2.5, 97.5], 0)
                ax.fill_between(range(16), lo, hi, color=col[run], alpha=0.13 if tag == "fact" else 0.07, lw=0)
                ax.plot(range(16), y, color=col[run], ls=ls, lw=2.0 if tag == "fact" else 1.3, label=f"{C.NAMES[run]}, {'token that holds the fact' if tag == 'fact' else 'first answer token'}")
        ax.set_title(f + ("\n(read inside the answer)" if f in ("Driver's License", "Phone Number") else "\n(fact token = first token\nfor most pairs)"), fontsize=9.5)
        ax.set_xlabel("After layer"); ax.set_xticks(range(0, 16, 2)); ax.set_xlim(6, 15); ax.grid(alpha=0.25)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axs[0].set_ylabel("Share of the logit difference between two people\nrestored by patching the residual stream\nat the position being read (no gradients)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=8, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("When the person reaches the position where the answer is read: first answer token against the token that holds the fact\n"
                 "(activation patching: person A's residual stream copied into person B's run; bands: 95% over people; one training run per model; 64 to 214 pairs per line)", fontsize=10, y=1.14)
    fig.savefig(C.RES / "21_fact_token" / "arrival_by_field.png", dpi=200, bbox_inches="tight", facecolor="w")
    fig.savefig(C.RES / "21_fact_token" / "arrival_by_field.pdf", bbox_inches="tight", facecolor="w")


if __name__ == "__main__":
    main()
    figure()
