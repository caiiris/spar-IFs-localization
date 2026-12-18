"""One circuit drawing per field. CPU; reads 09_route maps and 19_attention; writes 09_route/circuit_<field>.{png,pdf} and
09_route/circuit_fields.json (every number drawn).

    python fig_circuit_fields.py

Everything drawn is measured, as the mean of Layer-3, Neuron and Hybrid for the questions of one field:
  strips   share of the answer gap closed by copying the residual stream at that position after that layer (orange: who; teal: which field)
  bars     the same for one MLP layer at that position alone (mean of copying it in and copying it out)
  arrows   the same for one attention head at the last token; drawn from the tokens the head attends to most (19_attention)
"who" is from pairs of questions that differ in the person; "which field" from pairs that differ in the field asked
(not available for Driver's License: no other field's name has the same number of tokens).
Not measured: which piece feeds which (no path patching). An arrow's start is where the head looks, not what it reads there.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import common as C

RUNS = ["runC", "run6", "hybrid"]
WHO, FIELD, ANS, INK = "#d9730d", "#0f8b8d", "#5b3f9e", "#222222"
L, H = 16, 16
MIN = 0.05                                                              # pieces below this are not drawn
EX = {"Birth City": ("Birth City?", "Kelly Ville"), "Driver's License": ("Driver's License?", "IE-DL-97945918"),
      "Phone Number": ("Phone Number?", "979-271-4103x661"), "Email Address": ("Email Address?", "sophia_rudden@yahoo.ie")}
PRE = {"Driver's License": ("IE-DL-", "97945918"), "Phone Number": ("979-", "271-4103x661")}   # fact metric: the answer given / the part read
METRIC = "first"                                                        # "fact": the maps of 21_fact_token (set by --metric)
ACLS = ["eot", "Q:", "first name", "last name", "details", "question words", "field words", "newline, A", "itself"]
NOTE = {}


def person_mean(e, keys, idx):
    a = {}
    for i in idx:
        a.setdefault(keys[i], []).append(e[i])
    return np.mean([np.mean(v, 0) for v in a.values()], 0)


def load(contrast, field):
    """mean over models of {node: (restore, effect)} for the pairs whose clean question asks `field`."""
    out, n = [], []
    for r in RUNS:
        f = C.RES / ("21_fact_token" if METRIC == "fact" else "09_route") / "out" / r / f"map_{contrast}.npz"
        if not f.exists():
            return None, 0
        z = np.load(f, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        ok = np.isfinite(z["restore"][:, :5]).all(1) & np.isfinite(z["remove"][:, :5]).all(1)
        # fact metric: fields whose fact token is the first token keep only those pairs (read position = "A:"); the others read inside the answer
        idx = [i for i, m in enumerate(meta) if ok[i] and m["field"].split(" > ")[0] == field and (METRIC != "fact" or field in PRE or m.get("k", 0) == 0)]
        if not idx:
            return None, 0
        keys = [m["a"] for m in meta]
        out.append((person_mean(np.nan_to_num(z["restore"]), keys, idx), person_mean(np.nan_to_num((z["restore"] + z["remove"]) / 2), keys, idx)))
        n.append(len(idx))
        nodes = list(z["nodes"])
    rs, ef = np.mean([o[0] for o in out], 0), np.mean([o[1] for o in out], 0)
    return {k: (float(rs[i]), float(ef[i])) for i, k in enumerate(nodes)}, n


def attention(field):
    """[L, H, classes]: where each head looks from the last prompt token, questions of `field`, mean over models."""
    a = []
    for r in RUNS:
        z = np.load(C.RES / "19_attention" / "out" / r / "attn_full.npz", allow_pickle=True)
        a.append(z["share"][z["field"] == field].mean(0))
    return np.mean(a, 0)


def shade(col, a):
    c = np.array(to_rgb(col))
    return tuple(1 - float(np.clip(a, 0, 1)) * (1 - c))


def draw(field):
    P, nP = load("person", field)
    F, nF = load("field", field)
    A = attention(field)
    src = {}                                                            # head -> (column, share of attention there, class shares)
    for l in range(L):
        for h in range(H):
            s = A[l, h]
            col = {"name": s[2] + s[3], "det": s[4], "what": s[5], "field": s[6], "self": s[7] + s[8], "start": s[0] + s[1]}
            k = max(col, key=col.get)
            src[(l, h)] = (k, col[k], col)

    inside = METRIC == "fact" and field in PRE                          # the read position is inside the answer; where heads look was not measured there
    cols = [("q", "Q:", 0.7), ("name", "Sophia Rudden", 3.3), ("det", "aged 61, parent\nof 0 child(ren).", 2.3), ("what", "What is her", 1.9),
            ("field", EX[field][0], 3.3)] + ([("colon", "A:", 0.9), ("prefix", PRE[field][0][:-1], 1.3)] if inside else []) + [("last", PRE[field][0][-1] if inside else "A:", 3.9)]
    x0, xs = 0.0, {}
    for k, _, w in cols:
        if k == "last":
            x0 += 2.3
        xs[k] = (x0, w)
        x0 += w + 0.15
    W = x0 - 0.15
    S = 0.42                                                            # width of a residual strip

    fig, ax = plt.subplots(figsize=(14.8, 8.4))
    ax.set_xlim(-1.6, W + 8.3)
    ax.set_ylim(-3.3, L + 3.2)
    ax.axis("off")
    rec = {"field": field, "pairs_person": nP, "pairs_field": nF, "mlp_name": [], "mlp_field": [], "mlp_last": [], "attn_name": [], "heads_who": [], "heads_field": [],
           "res_who_name": [P[f"res|{l}|name"][0] for l in range(L)], "res_who_last": [P[f"res|{l}|last"][0] for l in range(L)]}
    if F:
        rec["res_field_field"] = [F[f"res|{l}|field"][0] for l in range(L)]
        rec["res_field_last"] = [F[f"res|{l}|last"][0] for l in range(L)]

    def bar(x, w, l, v, col, y0=0.42, h=0.46, outline=False, label=True):
        if v < 0.02:
            return
        bw = (w - 0.8) * min(v / 0.9, 1.0)                              # 0.9 fills the cell
        ax.add_patch(Rectangle((x, l + y0), bw, h, fc="w" if outline else col, ec=col, lw=1.0 if outline else 0, hatch="////" if outline else None, zorder=3))
        if label and v >= MIN:
            ax.text(x + bw + 0.07, l + y0 + h / 2, f"{v:.2f}", ha="left", va="center", fontsize=6.8, color=col, zorder=4)

    for k, _, _ in cols:
        x, w = xs[k]
        for l in range(L):
            ax.add_patch(Rectangle((x, l), w, 1, fc="#f6f6f6", ec="w", lw=1.2, zorder=1))
            if k == "name":
                ax.add_patch(Rectangle((x, l), S, 1, fc=shade(WHO, P[f"res|{l}|name"][0]), ec="w", lw=1.2, zorder=2))
                v, a = P[f"mlp|{l}|name"][1], P[f"attn|{l}|name"][1]
                bar(x + S + 0.08, w - S, l, v, WHO)
                bar(x + S + 0.08, w - S, l, a, WHO, y0=0.1, h=0.26, outline=True)
                rec["mlp_name"].append(v), rec["attn_name"].append(a)
            if k == "field" and F:
                ax.add_patch(Rectangle((x, l), S, 1, fc=shade(FIELD, F[f"res|{l}|field"][0]), ec="w", lw=1.2, zorder=2))
                v = F[f"mlp|{l}|field"][1]
                bar(x + S + 0.08, w - S, l, v, FIELD, y0=0.27)
                rec["mlp_field"].append(v)
            if k in ("colon", "prefix"):
                ax.add_patch(Rectangle((x, l), S, 1, fc=shade(WHO, P[f"res|{l}|{k}"][0]), ec="w", lw=1.2, zorder=2))
                rec.setdefault(f"res_who_{k}", []).append(P[f"res|{l}|{k}"][0])
            if k == "last":
                if F:
                    ax.add_patch(Rectangle((x, l), S, 1, fc=shade(FIELD, F[f"res|{l}|last"][0]), ec="w", lw=1.2, zorder=2))
                ax.add_patch(Rectangle((x + S, l), S, 1, fc=shade(WHO, P[f"res|{l}|last"][0]), ec="w", lw=1.2, zorder=2))
                v = P[f"mlp|{l}|last"][1]
                bar(x + 2 * S + 0.08, w - 2 * S, l, v, ANS, y0=0.27)
                rec["mlp_last"].append(v)
    for l in range(L):
        ax.text(-0.2, l + 0.5, str(l), ha="right", va="center", fontsize=8, color="#555")
    ax.text(-1.0, L / 2, "Layer of the model  (input at the bottom, output at the top)", rotation=90, ha="center", va="center", fontsize=9.5, color="#555")

    # ---- heads at the last token
    lx, lw = xs["last"]
    arrows = {}
    for l in range(L):
        for h in range(H):
            v = P[f"head|{l}|{h}"][1]
            if v >= MIN:
                arrows.setdefault(l, []).append((v, h, WHO, src[(l, h)]))
                rec["heads_who"].append({"head": f"{l}.{h}", "effect": v, "looks_at": "not measured at this position", "share": float("nan"), "attention": {}} if inside else
                                        {"head": f"{l}.{h}", "effect": v, "looks_at": src[(l, h)][0], "share": float(src[(l, h)][1]), "attention": {k: float(x) for k, x in zip(ACLS, A[l, h])}})
            if F:
                v = F[f"head|{l}|{h}"][1]
                if v >= MIN:
                    arrows.setdefault(l, []).append((v, h, FIELD, src[(l, h)]))
                    rec["heads_field"].append({"head": f"{l}.{h}", "effect": v, "looks_at": src[(l, h)][0], "share": float(src[(l, h)][1]), "attention": {k: float(x) for k, x in zip(ACLS, A[l, h])}})
    slot = {"name": ["det", "what"], "det": ["what"], "what": ["gap"], "field": ["gap"], "start": ["det", "what"]}
    for l, hs in arrows.items():
        hs = sorted(hs, key=lambda t: -t[0])
        used = {}
        for i, (v, h, col, (k, share, _)) in enumerate(hs):
            y = l + 1 - (i + 1) / (len(hs) + 1)
            lwid = 1.2 + 9 * v
            if inside:                                                  # a stub: the head matters here; its source was not measured at this position
                ax.add_patch(FancyArrowPatch((lx - 1.25, y), (lx - 0.03, y), arrowstyle="-|>", mutation_scale=9 + 14 * v, color=col, lw=lwid, zorder=6, linestyle=(0, (2.2, 1.2))))
                ax.text(lx - 1.3, y, f"{l}.{h}  {v:.2f}", ha="right", va="center", fontsize=7.2, color=col, zorder=7, weight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="w", ec=col, lw=0.6))
                continue
            if k == "self":                                             # looks at the last token itself: a loop beside it
                ax.add_patch(FancyArrowPatch((lx - 1.0, y - 0.22), (lx - 0.03, y), connectionstyle="arc3,rad=-0.6", arrowstyle="-|>", mutation_scale=9 + 14 * v, color=col, lw=lwid, zorder=6))
                lab_x = lx - 1.15
                ax.text(lab_x, l + 0.75 - 0.5 * i, f"{l}.{h}  {v:.2f}  looks at “A:”", ha="right", va="center", fontsize=6.6, color=col, zorder=7, weight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="w", ec=col, lw=0.6))
                continue
            sx = xs["q" if k == "start" else k]
            ax.add_patch(FancyArrowPatch((sx[0] + sx[1] + 0.02, y), (lx - 0.03, y), arrowstyle="-|>", mutation_scale=9 + 14 * v, color=col, lw=lwid, zorder=6, alpha=0.92))
            opts = slot[k]
            j = used.get(k, 0)
            used[k] = j + 1
            where = opts[j % len(opts)]
            lab_x = lx - 1.15 if where == "gap" else xs[where][0] + xs[where][1] / 2
            ax.text(lab_x, y, f"{l}.{h}  {v:.2f}", ha="center", va="center", fontsize=7.2, color=col, zorder=7, weight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="w", ec=col, lw=0.6))

    # ---- prompt and answer
    for k, text, _ in cols:
        x, w = xs[k]
        col = WHO if k == "name" else FIELD if k == "field" else INK
        ax.add_patch(FancyBboxPatch((x + 0.04, -1.25), w - 0.08, 0.95, boxstyle="round,pad=0.02,rounding_size=0.12", fc="w", ec=col, lw=1.6 if k in ("name", "field", "last") else 0.8))
        ax.text(x + w / 2, -0.78, text, ha="center", va="center", fontsize=9 if k != "det" else 7.3, color=col, weight="bold" if k in ("name", "field") else "normal")
    for k, t, col in [("name", "the person's name", WHO), ("field", "the field asked", FIELD), ("det", "other details", "#888"),
                      ("last", "last token given:\nthe fact is predicted here" if inside else "last prompt token:\nthe answer is predicted here", INK)] + \
                     ([("prefix", "answer so far\n(given to the model)", "#888")] if inside else []):
        ax.text(xs[k][0] + xs[k][1] / 2, -1.55, t, ha="center", va="top", fontsize=8.5, color=col)
    ax.text(-1.5, -0.78, "Prompt", ha="left", va="center", fontsize=9.5, color="#555")
    bw = max(lw - 0.4, 0.21 * len(EX[field][1]) + 0.5)
    ax.add_patch(FancyBboxPatch((lx + lw / 2 - bw / 2, L + 1.25), bw, 0.95, boxstyle="round,pad=0.02,rounding_size=0.12", fc=ANS, ec=ANS))
    ax.text(lx + lw / 2, L + 1.73, PRE[field][1] if inside else EX[field][1], ha="center", va="center", fontsize=10.5, color="w", weight="bold")
    ax.add_patch(FancyArrowPatch((lx + lw / 2, L + 0.75), (lx + lw / 2, L + 1.23), arrowstyle="-|>", mutation_scale=16, color=ANS, lw=2))
    ax.text(lx + lw / 2, L + 2.4, f"Rest of the answer after “{PRE[field][0]}” (memorized in training)" if inside else "Answer (memorized in training)", ha="center", va="bottom", fontsize=9, color=ANS)
    # column heads
    nx = xs["name"][0]
    fx = xs["field"][0]
    for x, t, col in [(nx + S / 2, "who", WHO), (lx + S * 1.5, "who", WHO)] + ([(fx + S / 2, "field", FIELD), (lx + S / 2, "field", FIELD)] if F else []):
        ax.text(x, L + 0.1, t, ha="center", va="bottom", fontsize=6.8, color=col, rotation=90)
    ax.text(nx + S + 0.1, L + 0.1, "MLP at the name\nattention within the name (hatched)", ha="left", va="bottom", fontsize=7, color=WHO, linespacing=1.1)
    if F:
        ax.text(fx + S + 0.1, L + 0.1, "MLP at the field words", ha="left", va="bottom", fontsize=7, color=FIELD)
    else:
        ax.text(fx + xs["field"][1] / 2, L / 2, "“which field” not\nmeasured " + ("on the\ntoken that holds the fact" if METRIC == "fact" else "for\nthis field"), ha="center", va="center", fontsize=8, color="#999")
    ax.text(lx + 2 * S + 0.3, L + 0.1, "MLP at the\nlast token", ha="left", va="bottom", fontsize=7, color=ANS, linespacing=1.1)
    if inside:
        ax.text(xs["colon"][0], L + 0.1, "who, at “A:” and at the\nanswer so far (empty: nothing)", ha="left", va="bottom", fontsize=6.6, color=WHO, linespacing=1.1)

    # ---- right: what the drawing says for this field
    tx = W + 1.3
    ax.text(tx, L + 1.9, field + (": the token that holds the fact" if METRIC == "fact" else ""), ha="left", va="center", fontsize=15 if METRIC != "fact" else 12.5, color=INK, weight="bold")
    ax.text(tx, L + 0.95, f"{sum(nP)} pairs of questions that differ in the person" + (f",\n{sum(nF)} that differ in the field; " if F else ";\n") + "mean of three models" +
            (" (one training run each)" if METRIC == "fact" else ""), ha="left", va="center", fontsize=8, color="#555", linespacing=1.3)
    y = L - 0.4
    for head, body, col in NOTE.get(field, []):
        ax.text(tx, y, head, ha="left", va="top", fontsize=9.8, color=col, weight="bold")
        ax.text(tx, y - 0.62, body, ha="left", va="top", fontsize=8.6, color=INK, linespacing=1.38)
        y -= 0.62 + 0.52 * (body.count("\n") + 1) + 0.55

    # ---- key
    kx, ky = tx, -0.3
    ax.text(kx, ky, "How to read", ha="left", va="top", fontsize=8.6, color="#555", weight="bold")
    for i, a in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
        ax.add_patch(Rectangle((kx + i * 0.4, ky - 1.0), 0.4, 0.34, fc=shade(WHO, a), ec="w", lw=0.8))
        ax.add_patch(Rectangle((kx + i * 0.4, ky - 1.38), 0.4, 0.34, fc=shade(FIELD, a), ec="w", lw=0.8))
    ax.text(kx + 2.15, ky - 0.86, "strip: how much of “who” (orange) or “which field” (teal)\nthe model holds at this token after this layer (0 to 1)", ha="left", va="center", fontsize=7.4, color="#555", linespacing=1.25)
    ax.add_patch(Rectangle((kx, ky - 2.0), 1.2, 0.3, fc=ANS, ec="none"))
    ax.text(kx + 2.15, ky - 1.85, "bar: share of the answer lost without this MLP layer here", ha="left", va="center", fontsize=7.4, color="#555")
    ax.add_patch(FancyArrowPatch((kx, ky - 2.5), (kx + 1.6, ky - 2.5), arrowstyle="-|>", mutation_scale=14, color=WHO, lw=3.5))
    ax.text(kx + 2.15, ky - 2.5, ("dashed arrow: one attention head (layer.head) at this token; number and\nwidth: share of the answer lost without it. What it looks at was not measured here"
                                  if inside else "arrow: one attention head (layer.head), from the tokens it looks\nat; number and width: share of the answer lost without it"),
            ha="left", va="center", fontsize=7.4, color="#555", linespacing=1.25)
    ax.text(kx, ky - 3.4, "Swaps between two people; links between pieces were not measured.", ha="left", va="center", fontsize=7.2, color="#888")

    slug = field.lower().replace("'", "").replace(" ", "_")
    out = C.RES / "21_fact_token" / f"circuit_fact_{slug}" if METRIC == "fact" else C.RES / "09_route" / f"circuit_{slug}"
    fig.savefig(f"{out}.png", dpi=200, bbox_inches="tight", facecolor="w")
    fig.savefig(f"{out}.pdf", bbox_inches="tight", facecolor="w")
    plt.close(fig)
    return rec


def main():
    import argparse
    global METRIC
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="first", choices=["first", "fact"])
    METRIC = ap.parse_args().metric
    root = C.RES / ("21_fact_token" if METRIC == "fact" else "09_route")
    try:
        NOTE.update(json.load(open(root / "circuit_notes.json")))
    except FileNotFoundError:
        pass
    recs = [draw(f) for f in EX]
    json.dump(recs, open(root / "circuit_fields.json", "w"), indent=1)
    r2 = lambda v: [round(x, 2) for x in v]
    for r in recs:
        print("\n####", r["field"], r["pairs_person"], r["pairs_field"])
        print("who at name ", r2(r["res_who_name"]), "\nwho at last ", r2(r["res_who_last"]))
        if "res_field_last" in r:
            print("fld at field", r2(r["res_field_field"]), "\nfld at last ", r2(r["res_field_last"]), "\nmlp field   ", r2(r["mlp_field"]))
        print("mlp name    ", r2(r["mlp_name"]), "sum 0-11", round(sum(r["mlp_name"][:12]), 2), "\nattn name   ", r2(r["attn_name"]), "\nmlp last    ", r2(r["mlp_last"]))
        for k in ("heads_who", "heads_field"):
            for h in sorted(r[k], key=lambda h: -h["effect"]):
                print(f"  {k[6:]:5s} {h['head']:6s} {h['effect']:.2f} looks at {h['looks_at']:5s} {h['share']:.2f} |", " ".join(f"{c}={v:.2f}" for c, v in h["attention"].items() if v >= 0.05))


if __name__ == "__main__":
    main()
