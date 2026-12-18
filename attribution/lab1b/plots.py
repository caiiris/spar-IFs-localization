"""Plots for the tests whose scripts write tables only. CPU, reads report files, writes PNGs into each test's folder.

    python plots.py            every test that has output
    python plots.py resets person route norm lens direct used extract    a subset
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C

RUNS = ["run6", "runB", "runC", "hybrid"]
COL = {"own": "#c0392b", "other": "#2980b9", "untrained": "#7f8c8d", "same": "#8e44ad", "cross": "#16a085", "rand": "#bdc3c7",
       "run6": "#c0392b", "runB": "#e67e22", "runC": "#2980b9", "hybrid": "#27ae60", "base": "#7f8c8d"}


def load(test, run, name="report.json"):
    p = C.RES / test / "out" / run / name
    return json.load(open(p)) if p.exists() else None


def save(fig, test, name):
    fig.savefig(C.RES / test / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{test}/{name}", flush=True)


def resets():
    runs = [r for r in RUNS if load("03_resets", r)]
    kinds = [("mask", "The group's own mask"), ("mix", "Same number of neurons,\nhalf mask, half not"), ("unm", "Same number of neurons,\noutside the mask"),
             ("web", "Unmasked half of\nthe group's layers"), ("layers", "The group's whole layers\n(both halves)")]
    ncond = [len({r["cond"] for r in load("03_resets", run)["rows"]}) for run in runs]
    fig, axes = plt.subplots(1, len(runs), figsize=(1.6 * sum(ncond) + 3, 4.8), sharey=True, squeeze=False, gridspec_kw=dict(width_ratios=ncond))
    for ax, run in zip(axes[0], runs):
        rows = load("03_resets", run)["rows"]
        conds = sorted({r["cond"] for r in rows})
        x, labels = 0, []
        for cond, lab in kinds + [(c, c) for c in conds if c not in dict(kinds)]:
            for alpha in (0.05, 0.25):
                rr = [r for r in rows if r["cond"] == cond and abs(r["alpha"] - alpha) < 1e-9]
                if not rr:
                    continue
                for j, (k, key) in enumerate((("own", "d_own"), ("other", "d_other"), ("untrained", "d_untrained"))):
                    v = [r[key] for r in rr if r.get(key) is not None and np.isfinite(r[key])]
                    if v:
                        ax.bar(x + (j - 1) * 0.27, np.mean(v), 0.25, color=COL[k],
                               label={"own": "the group's own people", "other": "other trained groups' people", "untrained": "untrained groups' people"}[k] if x == 0 and run == runs[-1] else None)
                labels.append(f"{lab}\n{int(alpha * 100)}% reset")
                x += 1
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right", fontsize=7)
        ax.set_title(C.NAMES[run], fontsize=10)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_yticks([-1, -0.1, 0, 0.1, 1, 10], ["−1", "−0.1", "0", "0.1", "1", "10"])
    axes[0][0].set_ylabel("Change in mean answer loss (nats per token)\nmean over groups and draws; log scale above 0.1")
    axes[0][-1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("Moving neurons part of the way back to the base model: whose answers get worse?", fontsize=11)
    save(fig, "03_resets", "resets_all.png")


def person():
    edits = [("mlp_all", "All MLP neurons"), ("cls_AB", "Both people's\ngroups' neurons"), ("cls_A", "A's group's\nneurons"), ("cls_B", "B's group's\nneurons"),
             ("cls_othermask", "Other groups'\nneurons"), ("cls_web", "Unmasked neurons\nof masked layers"), ("cls_none", "Layers with\nno mask"),
             ("hold100", "Top 100 neurons,\npicked on other pairs"), ("rm100", "100 random neurons,\nsame layers")]
    for test, fmt, what in (("07_person_docs", "doc", "inside training-style documents"), ("08_person_controls", "q", "inside questions")):
        runs = [r for r in RUNS if load(test, r)]
        if not runs:
            continue
        fig, axes = plt.subplots(1, len(runs), figsize=(5.6 * len(runs), 4.4), sharey=True, squeeze=False)
        for ax, run in zip(axes[0], runs):
            t = load(test, run)["tables"]["name"]
            for j, kind in enumerate(("same", "cross")):
                e = t[kind]["edits"]
                xs = [i + (j - 0.5) * 0.38 for i, (k, _) in enumerate(edits) if k in e]
                m = np.array([e[k] for k, _ in edits if k in e])
                ax.bar(xs, m[:, 0], 0.36, color=COL[kind], yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]], capsize=2, error_kw=dict(lw=0.8),
                       label=f"{'same group' if kind == 'same' else 'different groups'} ({t[kind]['pairs']} pairs, {t[kind]['people']} people)")
            ax.axhline(0, color="k", lw=0.6)
            ax.axhline(1, color="k", lw=0.6, ls=":")
            ax.set_xticks(range(len(edits)), [l for _, l in edits], rotation=60, ha="right", fontsize=7)
            ax.set_title(C.NAMES[run], fontsize=10)
            ax.legend(frameon=False, fontsize=7, loc="upper right")
        axes[0][0].set_ylabel("Share of the gap between A's and B's answer closed\n(1 = B's prompt now answers as A's; bars: 95% over people)")
        fig.suptitle(f"Copying person A's MLP activations at the name into person B's prompt, {what}", fontsize=11)
        save(fig, test, f"person_{fmt}.png")


def route():
    for contrast in ("person", "field"):
        for run in RUNS:
            r = load("09_route", run, f"report_{contrast}.json")
            if not r:
                continue
            pos = [p for p in ("name", "field", "mid", "last") if f"res|0|{p}" in r["restore"]]
            L = 16
            fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.5]))
            for ax, (kind, title, layers) in zip(axes, (("res", "Residual stream after each layer", range(-1, L)), ("attn", "What attention adds in each layer", range(L)),
                                                           ("mlp", "What the MLP adds in each layer", range(L)))):
                A = np.array([[r["restore"].get(f"{kind}|{l}|{p}", np.nan) for p in pos] for l in layers])
                im = ax.imshow(A, vmin=0, vmax=1, cmap="viridis", aspect="auto")
                for i in range(A.shape[0]):
                    for j in range(A.shape[1]):
                        if np.isfinite(A[i, j]) and abs(A[i, j]) >= 0.05:
                            ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="w" if A[i, j] < 0.6 else "k")
                ax.set_xticks(range(len(pos)), {"name": "name", "field": "field\nwords", "mid": "between", "last": "last\ntoken"}.get, fontsize=8) if False else ax.set_xticks(
                    range(len(pos)), [{"name": "name", "field": "field\nwords", "mid": "between", "last": "last\ntoken"}[p] for p in pos], fontsize=8)
                ax.set_yticks(range(len(list(layers))), ["emb" if l < 0 else str(l) for l in layers], fontsize=7)
                ax.set_title(title, fontsize=9)
                ax.set_ylabel("Layer")
            fig.colorbar(im, ax=axes[:3].tolist(), label="Share of the gap closed by copying this one piece", shrink=0.8, pad=0.02)
            ns = sorted(int(k) for k in r["curve"])
            ax = axes[3]
            ax.plot(ns, [r["curve"][str(n)]["faithful"] for n in ns], "o-", color=COL["own"], label="keep only the top n pieces")
            ax.plot(ns, [r["curve"][str(n)]["faithful_random"] for n in ns], "o--", color=COL["rand"], label="keep n random pieces of the same kinds")
            ax.plot(ns, [r["curve"][str(n)]["removal"] for n in ns], "s-", color=COL["other"], label="remove the top n pieces")
            ax.plot(ns, [r["curve"][str(n)]["removal_random"] for n in ns], "s--", color="#aed6f1", label="remove n random pieces")
            ax.axhline(0.8, color="k", lw=0.6, ls=":")
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlabel("Number of pieces (layer × position, or head)")
            ax.set_ylabel("Share of the effect that remains, held-out people")
            ax.set_title(f"Circuit: {r['n80']} pieces keep 0.8", fontsize=9)
            ax.legend(frameon=False, fontsize=7)
            what = "one person swapped for another" if contrast == "person" else "one field swapped for another"
            fig.suptitle(f"{C.NAMES[run]}: where the answer's information sits and moves ({what}; {r['pairs']} pairs, {r['people']} people)", fontsize=11)
            save(fig, "09_route", f"route_{contrast}_{run}.png")


def norm():
    runs = [r for r in RUNS if load("10_norm_cancel", r)]
    fig, axes = plt.subplots(2, len(runs), figsize=(6 * len(runs), 7.6), squeeze=False)
    fig.subplots_adjust(hspace=0.35)
    for c, run in enumerate(runs):
        r = load("10_norm_cancel", run)
        rows = r["rows"]
        layers = sorted({int(k.split("|")[0]) for k in rows})
        ax = axes[0][c]

        def val(l, pred):
            v = [x["all_trained"] for k, x in rows.items() if int(k.split("|")[0]) == l and pred(k.split("|")[1]) and x.get("all_trained") is not None]
            return np.mean(v) if v else np.nan

        series = [("a group's masked neurons", lambda s: s.startswith("g"), COL["own"]), ("as many random neurons", lambda s: s.startswith("rand_g"), COL["rand"]),
                  ("unmasked neurons of the layer", lambda s: s == "web", COL["other"]), ("the whole layer", lambda s: s == "all", "k")]
        for j, (lab, pred, col) in enumerate(series):
            v = [val(l, pred) for l in layers]
            if np.isfinite(v).any():
                ax.bar(np.arange(len(layers)) + (j - 1.5) * 0.2, v, 0.2, color=col, label=lab)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(layers)), layers, fontsize=7)
        ax.set_title(C.NAMES[run], fontsize=10)
        ax.set_xlabel("Layer whose MLP is moved 5% toward the base model")
        ax.legend(frameon=False, fontsize=7)
        ax = axes[1][c]
        pl = sorted(int(k) for k in r.get("parts", {}))
        if not pl:
            ax.text(0.5, 0.5, "A group's mask is the whole layer here,\nso there are no parts to compare", ha="center", va="center", transform=ax.transAxes, fontsize=9)
            ax.set_xticks([]), ax.set_yticks([])
            continue
        ax.bar(range(len(pl)), [r["parts"][str(l)]["cancel"] for l in pl], color="#34495e")
        ax.axhline(1, color="k", lw=0.6, ls=":")
        ax.set_xticks(range(len(pl)), pl, fontsize=7)
        ax.set_ylim(0, 1.1)
        ax.set_xlabel("Layer")
    axes[0][0].set_ylabel("Change in answer loss,\ntrained groups (nats)")
    axes[1][0].set_ylabel("Whole layer's output change /\nsum of the parts' changes\n(1 = no cancelling)")
    fig.suptitle("Resetting part of a layer against all of it: do the parts cancel?", fontsize=11)
    save(fig, "10_norm_cancel", "norm_all.png")


def lens():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    keys = [("top1_first", "Share of prompts whose first answer token is the top guess"), ("lp_first", "Log-probability of the first answer token"),
            ("own_minus_other", "Right first token minus another person's\n(log-probability; same group and field)")]
    for run in RUNS:
        r = load("11_lens", run)
        if not r:
            continue
        for which, ls in (("full", "-"), ("base", ":")):
            d = r["lens"].get(which)
            if not d or (which == "base" and run != "runC"):
                continue
            g = [str(x) for x in C.TRAINED[run] if str(x) in d]
            for ax, (k, _) in zip(axes, keys):
                v = np.mean([d[x][k] for x in g], 0)
                ax.plot(range(len(v)), v, ls, marker="o", ms=3, color=COL["base" if which == "base" else run],
                        label="Base model (Layer-3's trained groups)" if which == "base" else C.NAMES[run])
    for ax, (_, t) in zip(axes, keys):
        ax.set_xlabel("Read out after this many layers (0 = embeddings)")
        ax.set_title(t, fontsize=9)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Reading the answer from the residual stream after each layer (final norm and unembedding applied early); trained groups", fontsize=11, y=1.04)
    save(fig, "11_lens", "lens_all.png")


def direct():
    runs = [r for r in RUNS if load("12_direct_indirect", r)]
    fig, axes = plt.subplots(1, len(runs), figsize=(6 * len(runs), 4.4), squeeze=False)
    for ax, run in zip(axes[0], runs):
        rows = [x for x in load("12_direct_indirect", run)["rows"] if abs(x["alpha"] - 0.05) < 1e-9]
        labs = sorted({x["layers"] for x in rows}, key=lambda s: (s == "own_layers", int(s[1:]) if s[1:].isdigit() else 99))
        tot = [np.mean([x["own_total"] for x in rows if x["layers"] == l]) for l in labs]
        dr = [np.mean([x["own_direct"] for x in rows if x["layers"] == l]) for l in labs]
        ax.bar(np.arange(len(labs)) - 0.2, tot, 0.4, color=COL["own"], label="total effect of the reset")
        ax.bar(np.arange(len(labs)) + 0.2, dr, 0.4, color=COL["other"], label="direct part (later layers held fixed)")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(labs)), ["all of the\ngroup's layers" if l == "own_layers" else l[1:] for l in labs], fontsize=7)
        ax.set_xlabel("Layer whose group neurons are moved\n5% toward the base model", fontsize=8)
        ax.set_title(C.NAMES[run], fontsize=10)
        ax.legend(frameon=False, fontsize=7)
    axes[0][0].set_ylabel("Rise in the group's own answer loss (nats)\nmean over groups")
    fig.suptitle("Does a reset hurt by what the layer writes to the output directly, or through later layers?", fontsize=11, y=1.0)
    save(fig, "12_direct_indirect", "direct_all.png")


def used():
    runs = [r for r in RUNS if load("14_used_neurons", r)]
    fig, axes = plt.subplots(1, len(runs), figsize=(5.4 * len(runs), 4.2), squeeze=False)
    fig.subplots_adjust(wspace=0.3)
    for ax, run in zip(axes[0], runs):
        cl = load("14_used_neurons", run)["classes"]
        kinds = [k for k in ("own", "other", "web") if any(c.endswith("|" + k) for c in cl)]
        for j, (key, lab, col) in enumerate((("reset@0.05", "5% toward base", "#f5b7b1"), ("reset@0.25", "25% toward base", COL["own"]), ("mean", "replaced by its mean activation", "#34495e"))):
            v = [np.mean([cl[c][key] for c in cl if c.endswith("|" + k)]) for k in kinds]
            ax.bar(np.arange(len(kinds)) + (j - 1) * 0.27, v, 0.25, color=col, label=lab)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(kinds)), [{"own": "in the group's\nown mask", "other": "in another\ngroup's mask", "web": "unmasked, in a\nmasked layer"}[k] for k in kinds], fontsize=8)
        ax.set_title(C.NAMES[run], fontsize=10)
        ax.legend(frameon=False, fontsize=7)
    axes[0][0].set_ylabel("Change in the group's answer loss from ONE neuron (nats)\nmean over 150 sampled neurons and over groups")
    fig.suptitle("One neuron at a time: how much does a single neuron matter, by where it sits? (each panel has its own scale)", fontsize=11)
    save(fig, "14_used_neurons", "used_all.png")


def extract():
    runs = [r for r in RUNS if load("16_extract_eot", r)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (i, title) in zip(axes, ((0, "Extracted at least once"), (1, "Extracted reliably (at least half of the prompts)"))):
        no = [load("16_extract_eot", r)["trained"]["no_eot"][i] for r in runs]
        yes = [load("16_extract_eot", r)["trained"]["eot"][i] for r in runs]
        ax.bar(np.arange(len(runs)) - 0.2, no, 0.4, color=COL["rand"], label="prompt starts at Q: (as evaluated so far)")
        ax.bar(np.arange(len(runs)) + 0.2, yes, 0.4, color=COL["own"], label="<eot> before Q: (as in training)")
        for x, (a, b) in enumerate(zip(no, yes)):
            ax.text(x - 0.2, a + 1, f"{a:.0f}", ha="center", fontsize=8)
            ax.text(x + 0.2, b + 1, f"{b:.0f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(runs)), [C.NAMES[r] for r in runs])
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 125)
    axes[0].set_ylabel("Person-fields of the trained groups (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Extraction with and without a leading <eot>: greedy generation, 20 prompts per person and field, same prompts in both", fontsize=11)
    save(fig, "16_extract_eot", "extract_all.png")


ALL = dict(resets=resets, person=person, route=route, norm=norm, lens=lens, direct=direct, used=used, extract=extract)
if __name__ == "__main__":
    for name in (sys.argv[1:] or list(ALL)):
        try:
            ALL[name]()
        except Exception as e:                                        # one test's missing file must not stop the others
            print(f"FAILED {name}: {type(e).__name__}: {e}", flush=True)
