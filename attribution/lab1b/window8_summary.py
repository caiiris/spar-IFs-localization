"""Window 8 summaries from saved outputs (CPU, seconds). No model is loaded.

    python window8_summary.py

Writes
  23_circuit_off/summary.md, off_sets.png/.pdf, off_single.png/.pdf
  32_reset_name/summary.md, reset_name.png/.pdf
  21_fact_token/people720/summary.md, controls720.png/.pdf
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C

RUNS = ["run6", "runC", "hybrid"]
TAG = {"Birth City": "birth", "Driver's License": "driver", "Email Address": "email", "Phone Number": "phone"}
SHORT = {"Birth City": "Birth City", "Driver's License": "Licence", "Email Address": "Email", "Phone Number": "Phone"}
COL = dict(circuit="#b2182b", random="#f4a582", rest="#2166ac", hop="#762a83", write="#1b7837", name="#bf812d")
MIN_UNITS = 10
rng = np.random.default_rng(0)


def boot(x, f=np.mean, n=2000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    b = f(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return float(f(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def fmt(t, d=2):
    return "n/a" if np.isnan(t[0]) else f"{t[0]:.{d}f} ({t[1]:.{d}f} to {t[2]:.{d}f})"


# ---------------------------------------------------------------- 23_circuit_off
def load_off(run, f):
    fp = C.RES / "23_circuit_off" / "out" / run / f"off_{TAG[f]}.npz"
    if not fp.exists():
        return None
    z = np.load(fp, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    n = len(meta)
    ok = np.array([m["answers"] for m in meta])
    return dict(named=z["named"][:n][ok], single=z["single"][:n][ok], clean=z["clean"][:n][ok], sets=z["sets"], nodes=[str(s) for s in z["nodes"]],
                tgt=np.array([m["target"] for m in meta])[ok], n=n, ok=int(ok.sum()))


def right_share(d, abl, s):
    """Share of units whose top token is still the right one. abl: 0 mean, 1 zero, 2 base, [3,4,5] resample; s: set index or [7,8,9]."""
    a = np.atleast_1d(abl)
    s = np.atleast_1d(s)
    x = d["named"][:, a][:, :, s]
    return (x[..., 2] == d["tgt"][:, None, None]).mean((1, 2))        # per unit


def off():
    out = C.RES / "23_circuit_off"
    L = ["# 23_circuit_off: summary across models (written by `lab1b/window8_summary.py` from the saved files)", "",
         "A unit is a person and a field, read at the token that holds the fact. Only units the model answers are counted.",
         "Cells: share of units whose top token is still the right one after the set is taken out (95% bootstrap over units).",
         f"Fields with fewer than {MIN_UNITS} answered units are listed and not interpreted.", ""]
    data = {}
    for ab, ai in (("mean of other people's aligned prompts", 0), ("resampled from one other person (3 draws)", [3, 4, 5]), ("zero", 1), ("base model's values", 2)):
        L += [f"## Ablation: {ab}", "", "| Model | Field | Units | Circuit (48) | Its heads | Its MLPs at the read position | Its nodes at the name | Matched random 48 | Everything else (352) | All 400 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for run in RUNS:
            for f in C.FIELDS:
                d = load_off(run, f)
                if d is None:
                    continue
                data[(run, f)] = d
                cells = [fmt(boot(right_share(d, ai, s))) for s in (1, 2, 3, 4, [7, 8, 9], 5, 6)]
                L.append(f"| {C.NAMES[run]} | {f} | {d['ok']}{' (too few)' if d['ok'] < MIN_UNITS else ''} | " + " | ".join(cells) + " |")
        L.append("")

    L += ["## Why the matched random sets do as much damage: single nodes", "",
          "Under mean ablation each of the 400 nodes was also taken out alone. A node is a *bottleneck* here if taking it out alone leaves",
          "the right token on top for under half of the units. The random sets are matched to the circuit by node type (as many MLPs at the",
          "name, heads, and so on), so they are drawn from small pools that hold the bottlenecks.", "",
          "| Model | Field | Units | Bottleneck nodes | of them in the circuit | Bottlenecks in each random set | Bottleneck nodes (share of units still right) |", "|---|---|---|---|---|---|---|"]
    for (run, f), d in data.items():
        if d["ok"] < MIN_UNITS:
            continue
        keep = (d["single"][:, 0, :, 1] == 0).mean(0)                 # rank 0 = the right token is on top
        bn = np.flatnonzero(keep < 0.5)
        circ = d["sets"][1]
        names = ", ".join(f"{d['nodes'][i]} {keep[i]:.2f}" for i in bn[np.argsort(keep[bn])])
        L.append(f"| {C.NAMES[run]} | {f} | {d['ok']} | {len(bn)} | {int(circ[bn].sum())} | {', '.join(str(int(d['sets'][k][bn].sum())) for k in (7, 8, 9))} | {names} |")
    L += ["", "## Drop in log-probability, nats (mean ablation)", "", "| Model | Field | Circuit | Matched random | Everything else | Largest single node outside the circuit |", "|---|---|---|---|---|---|"]
    for (run, f), d in data.items():
        if d["ok"] < MIN_UNITS:
            continue
        dr = lambda s: d["clean"][:, 0] - d["named"][:, 0][:, np.atleast_1d(s), 0].mean(1)
        alone = (d["clean"][:, 0][:, None] - d["single"][:, 0, :, 0]).mean(0)
        o = np.flatnonzero(~d["sets"][1])
        j = o[np.argmax(alone[o])]
        L.append(f"| {C.NAMES[run]} | {f} | {fmt(boot(dr(1)))} | {fmt(boot(dr([7, 8, 9])))} | {fmt(boot(dr(5)))} | {d['nodes'][j]} {alone[j]:.2f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")

    # figure 1: sets
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=True)
    for ax, run in zip(axes, RUNS):
        fs = [f for f in C.FIELDS if (run, f) in data and data[(run, f)]["ok"] >= MIN_UNITS]
        for k, (lab, s, c) in enumerate([("Circuit out (48 nodes)", 1, COL["circuit"]), ("Matched random 48 out", [7, 8, 9], COL["random"]),
                                         ("Everything else out (352 nodes), circuit kept", 5, COL["rest"])]):
            for h, (ai, hatch, alpha) in enumerate([(0, None, 1.0), ([3, 4, 5], "///", 0.55)]):
                v = [boot(right_share(data[(run, f)], ai, s)) for f in fs]
                x = np.arange(len(fs)) + (k - 1) * 0.27 + (h - 0.5) * 0.12
                ax.bar(x, [t[0] for t in v], 0.12, color=c, alpha=alpha, hatch=hatch, edgecolor="white", linewidth=0.4,
                       label=(lab if h == 0 else None) if run == RUNS[0] else None)
                ax.errorbar(x, [t[0] for t in v], yerr=[[t[0] - t[1] for t in v], [t[2] - t[0] for t in v]], fmt="none", ecolor="#333", lw=0.8)
        ax.set_xticks(np.arange(len(fs)))
        ax.set_xticklabels([f"{SHORT[f]}\n(n={data[(run, f)]['ok']})" for f in fs], fontsize=9)
        ax.set_title(C.NAMES[run], fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share of units where the right\nfact token is still the top token")
    h, l = axes[0].get_legend_handles_labels()
    h += [plt.Rectangle((0, 0), 1, 1, fc="#888"), plt.Rectangle((0, 0), 1, 1, fc="#888", alpha=0.55, hatch="///", ec="white")]
    l += ["solid: replaced by the mean over other people", "hatched: replaced by one other person's values"]
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Taking node sets out of the forward pass: recall survives without the 352 nodes outside the circuit, and not without the circuit.\n"
                 "Matched random sets also break it: they are drawn by node type and contain bottleneck nodes (see the single-node figure).", fontsize=10, y=1.06)
    for e in ("png", "pdf"):
        fig.savefig(out / f"off_sets.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # figure 2: single nodes, share of units that lose the right token
    rows = [("mlp", "name"), ("attn", "name"), ("mlp", "mid"), ("attn", "mid"), ("mlp", "prefix"), ("mlp", "last"), ("head", None)]
    rl = ["MLP at the name", "Attention at the name", "MLP between", "Attention between", "MLP at answer prefix", "MLP at the read position", "Head at the read position\n(largest in the layer)"]
    fields = [f for f in C.FIELDS]
    fig, axes = plt.subplots(len(fields), 3, figsize=(13, 9.2), sharex=True, sharey=True)
    for i, f in enumerate(fields):
        for j, run in enumerate(RUNS):
            ax = axes[i, j]
            d = data.get((run, f))
            if d is None or d["ok"] < MIN_UNITS:
                ax.text(0.5, 0.5, f"too few units ({0 if d is None else d['ok']})", ha="center", va="center", transform=ax.transAxes, color="#777", fontsize=9)
                ax.set_facecolor("#f4f4f4")
            else:
                lose = 1 - (d["single"][:, 0, :, 1] == 0).mean(0)
                G = np.full((len(rows), 16), np.nan)
                circ = d["sets"][1]
                for ni, s in enumerate(d["nodes"]):
                    k, l, c = s.split("|")
                    r = rows.index(("head", None)) if k == "head" else (rows.index((k, c)) if (k, c) in rows else None)
                    if r is None:
                        continue
                    G[r, int(l)] = lose[ni] if np.isnan(G[r, int(l)]) else max(G[r, int(l)], lose[ni])
                    if circ[ni] and k != "head":
                        ax.plot(int(l), r, marker="s", ms=11, mfc="none", mec="black", mew=0.9)
                im = ax.imshow(G, vmin=0, vmax=1, cmap="Reds", aspect="auto")
            if i == 0:
                ax.set_title(C.NAMES[run], fontsize=11)
            if j == 0:
                ax.set_yticks(range(len(rows)))
                ax.set_yticklabels(rl, fontsize=8)
                ax.set_ylabel(SHORT[f], fontsize=10, fontweight="bold")
            if i == len(fields) - 1:
                ax.set_xlabel("Layer")
                ax.set_xticks(range(0, 16, 2))
    cb = fig.colorbar(im, ax=axes, shrink=0.5, pad=0.015)
    cb.set_label("Share of units that lose the right token when this one node is replaced by the mean over other people")
    fig.suptitle("One node out at a time. Black squares: MLP and attention nodes in the 48-node circuit.", fontsize=11, y=0.92)
    for e in ("png", "pdf"):
        fig.savefig(out / f"off_single.{e}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return data


# ---------------------------------------------------------------- 32_reset_name
def name():
    out = C.RES / "32_reset_name"
    L = ["# 32_reset_name: summary across models (written by `lab1b/window8_summary.py` from the saved files)", "",
         "The 100 neurons scored highest for one person are reset to the base model. Cells: rise in loss, nats, mean over people (95% bootstrap over people).",
         "`above random` subtracts, person by person, the rise from resetting 100 random neurons of the person's group's mask.", ""]
    store = {}
    for sc in ("gradnorm_ce", "firstorder_ce"):
        L += [f"## Score: {'gradient norm' if sc.startswith('grad') else 'first-order'} ÷ median over people", "",
              "| Model | People | Person (all fields) | Same last name | Same first name | Group-mates sharing no name | Random 100 of the mask: person / same last / same first / group-mates |", "|---|---|---|---|---|---|---|"]
        rowsA = []
        for run in RUNS:
            z = np.load(out / "out" / run / "preset_name.npz")
            n = int(z["n_done"])
            nll, conds, cols = z["nll"][:n], [str(c) for c in z["cond"]], [str(c) for c in z["cols"]]
            F = len(cols) - 5
            d = nll[:, 1:] - nll[:, :1]
            w, r = conds.index(f"whole|{sc}"), conds.index("maskrand|-")
            pers, persr = np.nanmean(d[:, w, :F], 1), np.nanmean(d[:, r, :F], 1)
            cell = lambda j: fmt(boot(d[:, w, j]))
            L.append(f"| {C.NAMES[run]} | {n} | {fmt(boot(pers))} | {cell(F + 1)} | {cell(F)} | {cell(F + 2)} | "
                     f"{np.nanmean(persr):.2f} / {np.nanmean(d[:, r, F + 1]):.2f} / {np.nanmean(d[:, r, F]):.2f} / {np.nanmean(d[:, r, F + 2]):.2f} |")
            same, other, rs = [], [], []
            fields = [c.split(":", 1)[1] for c in cols[:F]]
            for j, f in enumerate(fields):
                i = conds.index(f"field:{f}|{sc}")
                same.append(d[:, i, j])
                other.append(np.nanmean(d[:, i, [k for k in range(F) if k != j]], 1))
            same, other = np.nanmean(np.stack(same), 0), np.nanmean(np.stack(other), 0)
            # ratio of means with a bootstrap over people
            m = ~np.isnan(same + other + persr)
            idx = rng.integers(0, m.sum(), (2000, m.sum()))
            s_, o_, p_ = same[m], other[m], persr[m]
            r1 = o_[idx].mean(1) / s_[idx].mean(1)
            r2 = (o_[idx].mean(1) - p_[idx].mean(1)) / (s_[idx].mean(1) - p_[idx].mean(1))
            rowsA.append(f"| {C.NAMES[run]} | {fmt(boot(same))} | {fmt(boot(other))} | {o_.mean() / s_.mean():.2f} ({np.percentile(r1, 2.5):.2f} to {np.percentile(r1, 97.5):.2f}) | "
                         f"{(o_.mean() - p_.mean()) / (s_.mean() - p_.mean()):.2f} ({np.percentile(r2, 2.5):.2f} to {np.percentile(r2, 97.5):.2f}) |")
            ex = {k: boot(d[:, w, j] - d[:, r, j]) for k, j in (("last", F + 1), ("first", F), ("mates", F + 2))}
            ex["person"] = boot(pers - persr)
            store[(run, sc)] = dict(raw=dict(person=boot(pers), last=boot(d[:, w, F + 1]), first=boot(d[:, w, F]), mates=boot(d[:, w, F + 2])),
                                    rand=dict(person=boot(persr), last=boot(d[:, r, F + 1]), first=boot(d[:, r, F]), mates=boot(d[:, r, F + 2])),
                                    ex=ex, same=boot(same), other=boot(other), randf=boot(persr),
                                    namep=boot(d[:, w, F + 3]), nameg=boot(d[:, w, F + 4]), namer=boot(d[:, r, F + 3]),
                                    counts=(int((z["counts"][:n, 0] > 0).sum()), int((z["counts"][:n, 1] > 0).sum())), inmask=float(np.nanmean(z["in_mask"][:n, w])))
        L += ["", "Above the random-mask reset (paired by person):", "", "| Model | Person | Same last name | Same first name | Group-mates | Same last name as a share of the person |", "|---|---|---|---|---|---|"]
        for run in RUNS:
            e = store[(run, sc)]["ex"]
            L.append(f"| {C.NAMES[run]} | {fmt(e['person'])} | {fmt(e['last'])} | {fmt(e['first'])} | {fmt(e['mates'])} | {e['last'][0] / e['person'][0]:.2f} |")
        L += ["", "Scored on one field only (arm A):", "", "| Model | The scored field | The person's other fields | Other ÷ scored | Same, above the random-mask reset |", "|---|---|---|---|---|"] + rowsA
        L += ["", "Loss of the person's name tokens after the first (arm C):", "", "| Model | Person's name | Group-mates' names | Random 100 of the mask, person's name |", "|---|---|---|---|"]
        for run in RUNS:
            s = store[(run, sc)]
            L.append(f"| {C.NAMES[run]} | {fmt(s['namep'])} | {fmt(s['nameg'])} | {fmt(s['namer'])} |")
        L.append("")
    L += ["People with a read: " + "; ".join(f"{C.NAMES[run]} same first name {store[(run, 'gradnorm_ce')]['counts'][0]}, same last name {store[(run, 'gradnorm_ce')]['counts'][1]}" for run in RUNS) + ".",
          "Share of the scored 100 neurons inside the person's group's mask (gradient norm): " + ", ".join(f"{C.NAMES[run]} {store[(run, 'gradnorm_ce')]['inmask']:.2f}" for run in RUNS) + "."]
    (out / "summary.md").write_text("\n".join(L) + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    labs = [("person", "The person", "#b2182b"), ("last", "Others with\nthe same\nlast name", "#ef8a62"), ("first", "Others with\nthe same\nfirst name", "#fddbc7"),
            ("mates", "Group-mates\nsharing\nno name", "#67a9cf")]
    for ax, run in zip(axes, RUNS):
        s = store[(run, "gradnorm_ce")]
        for k, (key, lab, c) in enumerate(labs):
            t, r = s["raw"][key], s["rand"][key]
            ax.bar(k, t[0], 0.62, color=c, edgecolor="#444", linewidth=0.5)
            ax.errorbar(k, t[0], yerr=[[t[0] - t[1]], [t[2] - t[0]]], fmt="none", ecolor="#222", lw=1)
            ax.hlines(r[0], k - 0.36, k + 0.36, color="black", lw=1.6, linestyles=(0, (2, 1.5)), label="Same read after resetting 100 random\nneurons of the person's group's mask" if k == 0 and run == RUNS[0] else None)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels([l for _, l, _ in labs], fontsize=8)
        ax.set_title(f"{C.NAMES[run]} ({np.load(out / 'out' / run / 'preset_name.npz')['n_done']} people; last name n={s['counts'][1]}, first n={s['counts'][0]})", fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color="#888", lw=0.6)
    axes[0].set_ylabel("Rise in answer loss, nats, after resetting the\n100 neurons scored highest for one person")
    fig.legend(loc="lower center", frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.2))
    fig.suptitle("Who is hurt when one person's top 100 neurons (gradient norm ÷ median over people) are reset to the base model", fontsize=10.5, y=1.0)
    for e in ("png", "pdf"):
        fig.savefig(out / f"reset_name.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for k, run in enumerate(RUNS):
        s = store[(run, "gradnorm_ce")]
        for h, (key, c, lab) in enumerate([("same", "#b2182b", "The field the neurons were scored on"), ("other", "#f4a582", "The person's other three fields"), ("randf", "#bbbbbb", "Random 100 of the mask (all fields)")]):
            t = s[key]
            ax.bar(k + (h - 1) * 0.26, t[0], 0.25, color=c, edgecolor="#444", linewidth=0.5, label=lab if k == 0 else None)
            ax.errorbar(k + (h - 1) * 0.26, t[0], yerr=[[t[0] - t[1]], [t[2] - t[0]]], fmt="none", ecolor="#222", lw=1)
    ax.set_xticks(range(3))
    ax.set_xticklabels([C.NAMES[r] for r in RUNS])
    ax.set_ylabel("Rise in answer loss, nats")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("Neurons scored from one field of one person, then reset", fontsize=10.5)
    for e in ("png", "pdf"):
        fig.savefig(out / f"reset_field.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 21_fact_token/people720
def controls():
    out = C.RES / "21_fact_token" / "people720"
    L = ["# 21_fact_token, 720 people: mask controls on the fact token (written by `lab1b/window8_summary.py`)", "",
         "Share of the gap between two people closed by copying A's MLP hidden activations in one class of neurons; mean over people A (95% interval).",
         "`same`: A and B in one group; `cross`: different groups. Gate `known`: the model answers both. A table under 200 pairs or 50 people is marked †.", ""]
    rows = [("mlp_all", "All MLP neurons"), ("cls_A", "A's group's mask"), ("cls_othermask", "Masks of groups neither is in"), ("cls_none", "Neurons in no mask"), ("hold100", "Held-out top 100"), ("rm100", "Random 100 of the mask")]
    got = {}
    for run in RUNS:
        fp = out / "out" / run / "report_fact.json"
        if not fp.exists():
            L += [f"## {C.NAMES[run]}: not finished", ""]
            continue
        T = json.load(open(fp))["tables"]
        got[run] = T
        for gate in ("known", "all"):
            L += [f"## {C.NAMES[run]}, gate `{gate}`, fact token", "", "| Field | Copied at | Pairs (people) same / cross | " + " | ".join(n for _, n in rows) + " |", "|---|---|---|" + "---|" * len(rows)]
            for f in C.FIELDS + ["Email Address, plain"]:
                for pos, pl in (("name", "the name"), ("last", "the read position")):
                    t = T.get(f"{f}|{gate}|fact token|{pos}")
                    if t is None:
                        continue
                    cells = []
                    for k, _ in rows:
                        a, b = t["same"]["edits"].get(k), t["cross"]["edits"].get(k)
                        c = lambda v: "n/a" if v is None or v[0] is None else f"{v[0]:.2f} ({v[1]:.2f} to {v[2]:.2f})"
                        cells.append(f"{c(a)} / {c(b)}")
                    L.append(f"| {f}{' †' if t['underpowered'] else ''} | {pl} | {t['same']['pairs']} ({t['same']['people']}) / {t['cross']['pairs']} ({t['cross']['people']}) | " + " | ".join(cells) + " |")
            L.append("")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    if not got:
        return
    fig, axes = plt.subplots(2, len(got), figsize=(4.3 * len(got), 6.2), sharey=True, squeeze=False)
    bars = [("cls_A", "The group's mask", "#b2182b"), ("cls_othermask", "Masks of the other groups", "#f4a582"), ("cls_none", "Neurons in no mask", "#92c5de"), ("rm100", "Random 100 of the mask", "#bbbbbb")]
    for j, run in enumerate(got):
        for i, (pos, pl) in enumerate((("name", "copied at the name"), ("last", "copied at the read position"))):
            ax = axes[i, j]
            fs = [f for f in C.FIELDS if f"{f}|all|fact token|{pos}" in got[run]]
            for k, (key, lab, c) in enumerate(bars):
                for x, f in enumerate(fs):
                    t = got[run][f"{f}|all|fact token|{pos}"]
                    v = t["same"]["edits"].get(key)
                    if v is None or v[0] is None:
                        continue
                    ax.bar(x + (k - 1.5) * 0.2, v[0], 0.19, color=c, alpha=0.45 if t["underpowered"] else 1, edgecolor="#444", linewidth=0.4, label=lab if x == 0 and i == 0 and j == 0 else None)
                    ax.errorbar(x + (k - 1.5) * 0.2, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor="#222", lw=0.8)
            ax.set_xticks(range(len(fs)))
            ax.set_xticklabels([f"{SHORT[f]}\n({got[run][f'{f}|all|fact token|{pos}']['same']['pairs']} pairs)" for f in fs], fontsize=8)
            ax.set_title(f"{C.NAMES[run]}, {pl}", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(0, 1)
        axes[0, 0].set_ylabel("Share of the gap between two\ngroup-mates that is closed")
        axes[1, 0].set_ylabel("Share of the gap between two\ngroup-mates that is closed")
    fig.subplots_adjust(hspace=0.5, wspace=0.08)
    fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Two people of the same group, same question: one person's MLP activations copied into a class of neurons.\nPale bars: under 200 pairs or 50 people, not interpreted.", fontsize=10, y=0.99)
    for e in ("png", "pdf"):
        fig.savefig(out / f"controls720.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 23_circuit_off by mask (layer-mask models)
def off_masks():
    """Layer-3 and Hybrid: is one MLP layer taken out alone worse for the people of the group whose mask the layer is in?"""
    out = C.RES / "23_circuit_off"
    L = ["# 23_circuit_off: single MLP layers by whose mask they are in (written by `lab1b/window8_summary.py`, CPU, saved files)", "",
         "Layer-3 and Hybrid give each trained group three MLP layers (Hybrid: half of each). Each masked layer is therefore *the group's* layer for the units",
         "of one group and *another group's* layer for the units of the two other groups, at the same depth. One node (the MLP layer at the name, or at the read",
         "position) is replaced by the mean over other people. `drop`: fall in the log-probability of the right token, nats. `lost`: share of units whose top",
         "token is no longer right. Intervals: 95% bootstrap over units. Units the model answers, all four fields pooled unless a field is named.", ""]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharey=True)
    for ri, run in enumerate(["runC", "hybrid"]):
        U = C.load_units(run).astype(int)
        owner = [int(np.bincount(U[l][np.isin(U[l], range(6))], minlength=6).argmax()) if np.isin(U[l], range(6)).any() else -1 for l in range(U.shape[0])]
        masked = [l for l in range(len(owner)) if owner[l] >= 0]
        L += [f"## {C.NAMES[run]}", "", "Masked layers and their group: " + ", ".join(f"{l}: group {owner[l]}" for l in masked) + ". Unmasked: " +
              ", ".join(str(l) for l in range(len(owner)) if owner[l] < 0) + ".", ""]
        rows = {}
        for f in C.FIELDS:
            fp = out / "out" / run / f"off_{TAG[f]}.npz"
            if not fp.exists():
                continue
            z = np.load(fp, allow_pickle=True)
            meta = json.loads(str(z["meta"]))
            n = len(meta)
            ok = np.array([m["answers"] for m in meta])
            g = np.array([m["g"] for m in meta])[ok]
            drop = (z["clean"][:n, 0][:, None] - z["single"][:n, 0, :, 0])[ok]
            lost = (z["single"][:n, 0, :, 1] != 0).astype(float)[ok]
            nodes = [str(s) for s in z["nodes"]]
            for cl in ("name", "last"):
                D, Lo = np.full((len(g), len(owner)), np.nan), np.full((len(g), len(owner)), np.nan)
                for ni, s in enumerate(nodes):
                    k, l, c = s.split("|")
                    if k == "mlp" and c == cl:
                        D[:, int(l)], Lo[:, int(l)] = drop[:, ni], lost[:, ni]
                rows.setdefault(cl, []).append((f, g, D, Lo))
        for ci_, (cl, title) in enumerate((("name", "MLP layer at the name"), ("last", "MLP layer at the read position"))):
            L += [f"### {title}", "", "| Field | Units | The group's layers: drop | Other groups' layers: drop | Difference (paired by unit) | Unmasked layers: drop | Lost: the group's / other groups' / unmasked |", "|---|---|---|---|---|---|---|"]
            pool = [("all four", np.concatenate([r[1] for r in rows[cl]]), np.concatenate([r[2] for r in rows[cl]]), np.concatenate([r[3] for r in rows[cl]]))] + rows[cl]
            for f, g, D, Lo in pool:
                if len(g) < MIN_UNITS:
                    continue
                own = np.array([[owner[l] == gg for l in range(len(owner))] for gg in g])
                oth = np.array([[owner[l] >= 0 and owner[l] != gg for l in range(len(owner))] for gg in g])
                non = np.array([[owner[l] < 0 for l in range(len(owner))] for gg in g])
                m = lambda X, M: np.nanmean(np.where(M, X, np.nan), 1)
                a, b, c = m(D, own), m(D, oth), m(D, non)
                L.append(f"| {f} | {len(g)} | {fmt(boot(a))} | {fmt(boot(b))} | {fmt(boot(a - b))} | {fmt(boot(c))} | {np.nanmean(m(Lo, own)):.2f} / {np.nanmean(m(Lo, oth)):.2f} / {np.nanmean(m(Lo, non)):.2f} |")
            L += ["", "Per layer (all four fields): drop for the units of the layer's group against the units of the other two groups.", "", "| Layer (group) | Units of the layer's group | Units of the other groups | Difference |", "|---|---|---|---|"]
            _, g, D, Lo = pool[0]
            ax = axes[ci_, ri]
            xs, ya, yb = [], [], []
            for l in masked:
                a, b = D[g == owner[l], l], D[g != owner[l], l]
                ta, tb = boot(a), boot(b)
                idx_a, idx_b = rng.integers(0, len(a), (2000, len(a))), rng.integers(0, len(b), (2000, len(b)))
                dd = a[idx_a].mean(1) - b[idx_b].mean(1)
                L.append(f"| {l} ({owner[l]}) | {fmt(ta)} n={len(a)} | {fmt(tb)} n={len(b)} | {a.mean() - b.mean():.2f} ({np.percentile(dd, 2.5):.2f} to {np.percentile(dd, 97.5):.2f}) |")
                xs.append(l); ya.append(ta); yb.append(tb)
            L.append("")
            for k, (y, c, lab) in enumerate(((ya, "#b2182b", "People of the group whose mask holds the layer"), (yb, "#67a9cf", "People of the other two trained groups"))):
                ax.bar(np.array(xs) + (k - 0.5) * 0.38, [t[0] for t in y], 0.36, color=c, edgecolor="#444", linewidth=0.4, label=lab if (ri == 0 and ci_ == 0) else None)
                ax.errorbar(np.array(xs) + (k - 0.5) * 0.38, [t[0] for t in y], yerr=[[t[0] - t[1] for t in y], [t[2] - t[0] for t in y]], fmt="none", ecolor="#222", lw=0.8)
            un = [l for l in range(len(owner)) if owner[l] < 0]
            tu = [boot(D[:, l]) for l in un]
            ax.bar(un, [t[0] for t in tu], 0.5, color="#cccccc", edgecolor="#444", linewidth=0.4, label="Unmasked layer, all people" if (ri == 0 and ci_ == 0) else None)
            ax.set_xticks(range(len(owner)))
            ax.set_xticklabels([f"{l}\n{'g' + str(owner[l]) if owner[l] >= 0 else ''}" for l in range(len(owner))], fontsize=8)
            ax.set_title(f"{C.NAMES[run]}: {title} taken out alone", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            if ri == 0:
                ax.set_ylabel("Fall in log-probability of the\nright fact token, nats")
            if ci_ == 1:
                ax.set_xlabel("Layer (and the group whose mask holds it)")
    fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("One MLP layer replaced by the mean over other people: the cost to people whose group was written into that layer, and to everyone else", fontsize=10.5, y=0.98)
    fig.subplots_adjust(hspace=0.42, wspace=0.06)
    for e in ("png", "pdf"):
        fig.savefig(out / f"off_by_mask.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    (out / "by_mask.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- 21_fact_token/people720 by layer (swap, to set beside off_masks)
def swap_masks():
    """Same-group pairs of the 720-person swap: where the difference between two group-mates sits, per layer and per neuron of a class."""
    out = C.RES / "21_fact_token" / "people720"
    L = ["# 21_fact_token, 720 people: the swap by layer and per neuron (written by `lab1b/window8_summary.py: swap_masks`, CPU, saved files)", "",
         "Pairs of two people of the same group, fact token, gap over 2 nats. Two readings:", "",
         "- **Exact, per class.** Share of the gap closed by copying A's activations in a whole class (the numbers of `summary.md`), set beside the number of neurons in the class.",
         "- **Attribution, per layer** (Layer-3 and Hybrid). The first-order estimate (difference in activation times gradient) of each neuron's part of the gap, summed inside a layer,",
         "  in units of the gap. Only each pair's 2,000 highest neurons were saved, so this counts positive parts only. `covered` is their sum: 8 to 16 times the gap,",
         "  against 0.67 closed by the exact copy of all MLP neurons. So the numbers are **not shares**; they compare layers and groups of people, nothing more.", "",
         "Means over people A (95% bootstrap over people).", ""]
    ex_rows, store = [], {}
    for run in RUNS:
        fp = out / "out" / run / "pairs.json"
        if not fp.exists():
            continue
        U = C.load_units(run).astype(int)
        nl, ff = U.shape
        recs = json.load(open(fp))["pairs"]
        z = np.load(out / "out" / run / "top_neurons.npz")
        key = z["pair_key"]
        PI, PV = z["pair_idx"], z["pair_val"]                             # read once: an npz array is decompressed on every access
        # top_neurons rows: for each person A, for each position, A's pairs in order; records: for each A, A's pairs in order
        row, at, i = {}, 0, 0
        while i < len(recs):
            j = i
            while j < len(recs) and recs[j]["a"] == recs[i]["a"]:
                j += 1
            for wi, w in enumerate(("name", "last")):
                for k in range(i, j):
                    r = at + wi * (j - i) + (k - i)
                    assert key[r][0] == recs[k]["a"] and key[r][1] == recs[k]["b"] and key[r][2] == w
                    row[(k, w)] = r
            at += 2 * (j - i)
            i = j
        assert at == len(key)
        for w, wl in (("name", "the name"), ("last", "the read position")):
            E, S, who, grp = [], [], [], []
            for k, r in enumerate(recs):
                if r["type"] != "same" or w not in r or r["mA"] - r["mB"] <= 2:
                    continue
                gap = r["mA"] - r["mB"]
                e = dict(zip(r[w]["edits"], r[w]["m"]))
                E.append([(e[c] - r["mB"]) / gap for c in ("mlp_all", "cls_A", "cls_othermask", "cls_none")])
                idx, val = PI[row[(k, w)]], PV[row[(k, w)]].astype(np.float64)
                S.append(np.bincount(idx // ff, weights=np.where(val > 0, val, 0), minlength=nl) / gap)
                who.append(r["a"]); grp.append(r["ga"])
            E, S, who, grp = np.array(E), np.array(S), np.array(who), np.array(grp)
            ppl = sorted(set(who))
            per = lambda X: np.stack([X[who == a].mean(0) for a in ppl])
            gp = np.array([grp[who == a][0] for a in ppl])
            Ep, Sp = per(E), per(S)
            trained = C.TRAINED[run]
            nA = np.mean([(U == g).sum() for g in gp])
            nO = np.mean([np.isin(U, [h for h in trained if h != g]).sum() for g in gp])
            nN = float((U == C.NONE).sum())
            a, o, n_ = boot(Ep[:, 1]), boot(Ep[:, 2]), boot(Ep[:, 3])
            dens = boot((Ep[:, 1] / nA) / (Ep[:, 2] / nO))
            ex_rows.append(f"| {C.NAMES[run]} | {wl} | {len(who)} ({len(ppl)}) | {fmt(a)} | {nA:,.0f} | {fmt(o)} | {nO:,.0f} | {fmt(n_)} | {nN:,.0f} | "
                           f"{(a[0] / nA) / (o[0] / nO):.1f} | {(a[0] / nA) / (n_[0] / nN):.1f} |")
            if run == "run6":
                continue
            owner = [int(np.bincount(U[l][np.isin(U[l], range(6))], minlength=6).argmax()) if np.isin(U[l], range(6)).any() else -1 for l in range(nl)]
            own = np.array([[owner[l] == g for l in range(nl)] for g in gp])
            oth = np.array([[owner[l] >= 0 and owner[l] != g for l in range(nl)] for g in gp])
            non = np.array([[owner[l] < 0 for l in range(nl)] for g in gp])
            m = lambda M: np.where(M, Sp, np.nan)
            store[(run, w)] = dict(n=(len(who), len(ppl)), cov=boot(Sp.sum(1)), all=boot(Ep[:, 0]),
                                   own=boot(np.nanmean(m(own), 1)), oth=boot(np.nanmean(m(oth), 1)), non=boot(np.nanmean(m(non), 1)),
                                   diff=boot(np.nanmean(m(own), 1) - np.nanmean(m(oth), 1)),
                                   layers=[(l, owner[l], boot(Sp[gp == owner[l], l]) if owner[l] >= 0 else None, boot(Sp[gp != owner[l], l]), int((gp == owner[l]).sum())) for l in range(nl)])
    L += ["## Exact copy, per class and per neuron", "",
          "| Model | Copied at | Pairs (people) | The group's mask: share closed | neurons | Other groups' masks: share closed | neurons | No mask: share closed | neurons | Per neuron, the group's ÷ other groups' | Per neuron, the group's ÷ no mask |", "|---|---|---|---|---|---|---|---|---|---|---|"] + ex_rows
    L += ["", "Shares of different classes do not add up (each copy is made alone and the model is not linear), so the per-neuron ratios are a rough normalisation, not a decomposition.", "",
          "## Attribution per layer (Layer-3 and Hybrid)", "",
          "| Model | Copied at | Pairs (people) | Covered by the saved neurons | Exact, all MLP neurons | Per layer: the group's layers | Per layer: other groups' layers | Difference (paired by person) | Per layer: unmasked layers |", "|---|---|---|---|---|---|---|---|---|"]
    for (run, w), s in store.items():
        L.append(f"| {C.NAMES[run]} | {'the name' if w == 'name' else 'the read position'} | {s['n'][0]} ({s['n'][1]}) | {fmt(s['cov'])} | {fmt(s['all'])} | {fmt(s['own'], 3)} | {fmt(s['oth'], 3)} | {fmt(s['diff'], 3)} | {fmt(s['non'], 3)} |")
    for (run, w), s in store.items():
        L += ["", f"### {C.NAMES[run]}, copied at {'the name' if w == 'name' else 'the read position'}: each layer", "", "| Layer (group) | People of the layer's group | Other people |", "|---|---|---|"]
        for l, o, a, b, n in s["layers"]:
            L.append(f"| {l} ({'unmasked' if o < 0 else o}) | {'' if a is None else fmt(a, 3) + f' n={n}'} | {fmt(b, 3)} |")
    (out / "by_mask.md").write_text("\n".join(L) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharey="row")
    for ri, run in enumerate(["runC", "hybrid"]):
        for ci_, w in enumerate(("name", "last")):
            if (run, w) not in store:
                continue
            ax, s = axes[ci_, ri], store[(run, w)]
            for l, o, a, b, n in s["layers"]:
                if o < 0:
                    ax.bar(l, b[0], 0.5, color="#cccccc", edgecolor="#444", linewidth=0.4, label="Unmasked layer, all people" if (ri == 0 and ci_ == 0 and l == 0) else None)
                    continue
                for k, (t, c, lab) in enumerate(((a, "#b2182b", "People of the group whose mask holds the layer"), (b, "#67a9cf", "People of the other two trained groups"))):
                    ax.bar(l + (k - 0.5) * 0.38, t[0], 0.36, color=c, edgecolor="#444", linewidth=0.4, label=lab if (ri == 0 and ci_ == 0 and l == 5) else None)
                    ax.errorbar(l + (k - 0.5) * 0.38, t[0], yerr=[[t[0] - t[1]], [t[2] - t[0]]], fmt="none", ecolor="#222", lw=0.8)
            ax.set_xticks(range(len(s["layers"])))
            ax.set_xticklabels([f"{l}\n{'g' + str(o) if o >= 0 else ''}" for l, o, *_ in s["layers"]], fontsize=8)
            ax.set_title(f"{C.NAMES[run]}: copied at {'the name' if w == 'name' else 'the read position'}", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            if ri == 0:
                ax.set_ylabel("Positive first-order attribution in the\nlayer, in units of the pair's gap")
            if ci_ == 1:
                ax.set_xlabel("Layer (and the group whose mask holds it)")
    fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Two people of the same group, same question: where the first-order attribution of the difference between them sits, layer by layer.\nPositive parts of each pair's 2,000 highest neurons; they sum to 8 to 16 times the gap, so heights compare layers and are not shares.", fontsize=10.5, y=0.98)
    fig.subplots_adjust(hspace=0.42, wspace=0.06)
    for e in ("png", "pdf"):
        fig.savefig(out / f"swap_by_mask.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 32_reset_name: does damage to same-last-name people follow the in-mask share?
def name_inmask():
    from scipy.stats import spearmanr
    out = C.RES / "32_reset_name"
    L = ["# 32_reset_name: damage against the share of the reset neurons inside the group's mask, person by person (written by `lab1b/window8_summary.py: name_inmask`, CPU)", "",
         "For each person the 100 scored neurons are reset. `in-mask share`: how many of the 100 are in the person's group's mask. Spearman correlation over people between that share",
         "and the rise in loss (nats) of each set of prompts, with a 95% bootstrap interval over people; then the mean rise for the people in the lowest, middle and highest third of the share.",
         "This is observational: people differ in more than the share. The direct test is the `--split` run (reset the in-mask and the outside neurons separately).", ""]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7))
    for ri, run in enumerate(RUNS):
        z = np.load(out / "out" / run / "preset_name.npz")
        n = int(z["n_done"])
        nll, conds, cols = z["nll"][:n], [str(c) for c in z["cond"]], [str(c) for c in z["cols"]]
        F = len(cols) - 5
        d = nll[:, 1:] - nll[:, :1]
        r_ = conds.index("maskrand|-")
        L += [f"## {C.NAMES[run]}", ""]
        for sc, sn in (("gradnorm_ce", "gradient norm"), ("firstorder_ce", "first-order")):
            w = conds.index(f"whole|{sc}")
            x = z["in_mask"][:n, w]
            ys = [("the person", np.nanmean(d[:, w, :F], 1)), ("same last name", d[:, w, F + 1]), ("same last name, above the random reset", d[:, w, F + 1] - d[:, r_, F + 1]),
                  ("same first name", d[:, w, F]), ("group-mates sharing no name", d[:, w, F + 2]),
                  ("same last name ÷ the person", None)]
            q = np.quantile(x, [1 / 3, 2 / 3])
            L += [f"### Score: {sn}. In-mask share: mean {x.mean():.2f}, range {x.min():.2f} to {x.max():.2f}, thirds cut at {q[0]:.2f} and {q[1]:.2f}", "",
                  "| Prompts | People | Spearman with the in-mask share | Lowest third | Middle third | Highest third |", "|---|---|---|---|---|---|"]
            for lab, y in ys:
                if y is None:
                    ok = ~np.isnan(d[:, w, F + 1])
                    pers = np.nanmean(d[:, w, :F], 1)
                    cells = []
                    for sel in (x <= q[0], (x > q[0]) & (x <= q[1]), x > q[1]):
                        s_ = sel & ok
                        idx = rng.integers(0, s_.sum(), (2000, s_.sum()))
                        rr = d[s_, w, F + 1][idx].mean(1) / pers[s_][idx].mean(1)
                        cells.append(f"{d[s_, w, F + 1].mean() / pers[s_].mean():.2f} ({np.percentile(rr, 2.5):.2f} to {np.percentile(rr, 97.5):.2f})")
                    L.append(f"| {lab} (ratio of means) | {ok.sum()} | | " + " | ".join(cells) + " |")
                    continue
                ok = ~np.isnan(y)
                xo, yo = x[ok], y[ok]
                rho = spearmanr(xo, yo)[0] if np.ptp(xo) > 0 else float("nan")
                idx = rng.integers(0, ok.sum(), (2000, ok.sum()))
                bs = [spearmanr(xo[i], yo[i])[0] for i in idx] if np.ptp(xo) > 0 else [np.nan]
                th = [fmt(boot(yo[sel])) + f" n={sel.sum()}" if sel.sum() > 2 else "n/a" for sel in (xo <= q[0], (xo > q[0]) & (xo <= q[1]), xo > q[1])]
                L.append(f"| {lab} | {ok.sum()} | {rho:+.2f} ({np.nanpercentile(bs, 2.5):+.2f} to {np.nanpercentile(bs, 97.5):+.2f}) | " + " | ".join(th) + " |")
            L.append("")
            if sc == "gradnorm_ce":
                ax = axes[ri]
                for (lab, c, y) in (("The person", "#b2182b", np.nanmean(d[:, w, :F], 1)), ("Others with the same last name", "#ef8a62", d[:, w, F + 1]), ("Group-mates sharing no name", "#67a9cf", d[:, w, F + 2])):
                    ok = ~np.isnan(y)
                    ax.scatter(x[ok], y[ok], s=14, color=c, alpha=0.6, linewidths=0, label=lab if ri == 0 else None)
                    if np.ptp(x[ok]) > 0:
                        b = np.polyfit(x[ok], y[ok], 1)
                        xx = np.array([x.min(), x.max()])
                        ax.plot(xx, b[0] * xx + b[1], color=c, lw=1.4)
                ax.set_title(f"{C.NAMES[run]}", fontsize=10)
                ax.set_xlabel("Share of the 100 reset neurons that are\nin the person's group's mask")
                ax.spines[["top", "right"]].set_visible(False)
                if ri == 0:
                    ax.set_ylabel("Rise in loss after the reset, nats")
    fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.2))
    fig.suptitle("Reset of the 100 neurons scored highest for one person (gradient norm): damage against how many of them the mask holds. One dot per person; lines are least-squares fits.", fontsize=10, y=1.02)
    for e in ("png", "pdf"):
        fig.savefig(out / f"reset_inmask.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    (out / "by_inmask.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    off()
    off_masks()
    swap_masks()
    name_inmask()
    name()
    controls()
    print("WINDOW8_SUMMARY_DONE")
