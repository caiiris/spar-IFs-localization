"""Summary figure of the route from the prompt to the answer. CPU; reads 09_route reports; writes 09_route/circuit_summary.{png,pdf}.

    python fig_circuit.py

Cell shading is data: the share of the answer gap closed by copying the residual stream at that position after that layer
from the clean run (mean of Layer-3, Neuron and Hybrid). Orange: prompts that differ in the person. Teal: prompts that
differ in the field asked. Arrows and labels are drawn by hand from the same reports (heads' effects and attention).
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
WHO, FIELD, ANS, INK, GRID = "#d9730d", "#0f8b8d", "#5b3f9e", "#222222", "#d5d5d5"
L = 16


def res(contrast, pos):
    """[runs, layers]: residual after layer l at a position class."""
    return np.array([[json.load(open(C.RES / "09_route" / "out" / r / f"report_{contrast}.json"))["restore"][f"res|{l}|{pos}"] for l in range(L)] for r in RUNS])


def shade(col, a):
    c = np.array(to_rgb(col))
    return tuple(1 - float(np.clip(a, 0, 1)) * (1 - c))


def main():
    who_name, who_last = res("person", "name"), res("person", "last")
    fld_field, fld_last = res("field", "field"), res("field", "last")
    m = lambda x: x.mean(0)

    # columns: (key, text shown under the grid, width)
    cols = [("q", "Q:", 0.7), ("name", "Sophia Rudden", 2.5), ("det", "currently 61, serving\nas Truck Driver.", 3.0), ("what", "What is her", 1.6),
            ("field", "Birth City?", 2.0), ("last", "A:", 1.7)]
    x0, xs = 0.0, {}
    for k, _, w in cols:
        if k == "last":
            x0 += 1.5                                                  # room for the arrow into the last token
        xs[k] = (x0, w)
        x0 += w + 0.12
    W = x0 - 0.12

    fig, ax = plt.subplots(figsize=(11.5, 7.4))
    ax.set_xlim(-1.5, W + 6.6)
    ax.set_ylim(-3.0, L + 2.9)
    ax.axis("off")

    # ---- grid of cells
    for k, _, w in cols:
        x, w = xs[k]
        for l in range(L):
            if k == "name":
                ax.add_patch(Rectangle((x, l), w, 1, fc=shade(WHO, m(who_name)[l]), ec="w", lw=1.2))
            elif k == "field":
                ax.add_patch(Rectangle((x, l), w, 1, fc=shade(FIELD, m(fld_field)[l]), ec="w", lw=1.2))
            elif k == "last":                                           # left half: which field; right half: who
                ax.add_patch(Rectangle((x, l), w / 2, 1, fc=shade(FIELD, m(fld_last)[l]), ec="w", lw=1.2))
                ax.add_patch(Rectangle((x + w / 2, l), w / 2, 1, fc=shade(WHO, m(who_last)[l]), ec="w", lw=1.2))
            else:
                ax.add_patch(Rectangle((x, l), w, 1, fc="#f4f4f4", ec="w", lw=1.2))
    for l in range(L):
        ax.text(-0.2, l + 0.5, str(l), ha="right", va="center", fontsize=8, color="#555")
    ax.text(-0.95, L / 2, "Layer of the model  (input at the bottom, output at the top)", rotation=90, ha="center", va="center", fontsize=9.5, color="#555")

    # ---- the prompt under the grid
    for k, text, _ in cols:
        x, w = xs[k]
        col = WHO if k == "name" else FIELD if k == "field" else INK
        ax.add_patch(FancyBboxPatch((x + 0.04, -1.25), w - 0.08, 0.95, boxstyle="round,pad=0.02,rounding_size=0.12", fc="w", ec=col, lw=1.6 if k in ("name", "field", "last") else 0.8))
        ax.text(x + w / 2, -0.78, text, ha="center", va="center", fontsize=8.3 if k != "det" else 7, color=col, weight="bold" if k in ("name", "field") else "normal")
    ax.text(xs["name"][0] + xs["name"][1] / 2, -1.6, "the person's name", ha="center", va="top", fontsize=8.5, color=WHO)
    ax.text(xs["field"][0] + xs["field"][1] / 2, -1.6, "the field asked", ha="center", va="top", fontsize=8.5, color=FIELD)
    ax.text(xs["last"][0] + xs["last"][1] / 2, -1.6, "last prompt token:\nthe model predicts\nthe answer here", ha="center", va="top", fontsize=8.5, color=INK)
    ax.text(xs["det"][0] + xs["det"][1] / 2, -1.6, "other details\n(carry neither)", ha="center", va="top", fontsize=8.5, color="#888")
    ax.text(-1.4, -0.78, "Prompt", ha="left", va="center", fontsize=9.5, color="#555")

    # ---- the answer on top
    lx, lw = xs["last"]
    ax.add_patch(FancyBboxPatch((lx - 0.15, L + 1.25), lw + 0.3, 0.95, boxstyle="round,pad=0.02,rounding_size=0.12", fc=ANS, ec=ANS))
    ax.text(lx + lw / 2, L + 1.73, "Kelly Ville", ha="center", va="center", fontsize=10.5, color="w", weight="bold")
    ax.add_patch(FancyArrowPatch((lx + lw / 2, L + 0.78), (lx + lw / 2, L + 1.23), arrowstyle="-|>", mutation_scale=16, color=ANS, lw=2))
    ax.text(lx + lw / 2, L + 2.4, "Answer (memorized in training)", ha="center", va="bottom", fontsize=9, color=ANS)
    ax.text(lx + lw / 4, L + 0.08, "which\nfield", ha="center", va="bottom", fontsize=7, color=FIELD, linespacing=0.95)
    ax.text(lx + 3 * lw / 4, L + 0.1, "who", ha="center", va="bottom", fontsize=7.5, color=WHO)

    # ---- the two hops
    fx, fw = xs["field"]
    nx, nw = xs["name"]
    ax.add_patch(FancyArrowPatch((fx + fw + 0.03, 8.0), (lx - 0.03, 9.0), connectionstyle="arc3,rad=-0.2", arrowstyle="-|>", mutation_scale=18, color=FIELD, lw=2.6))
    ax.add_patch(FancyArrowPatch((nx + nw + 0.03, 11.6), (lx - 0.03, 12.55), connectionstyle="arc3,rad=-0.1", arrowstyle="-|>", mutation_scale=18, color=WHO, lw=2.6))

    # ---- MLP work, drawn as brackets beside the columns
    def bracket(x, y0, y1, col, side=-1):
        ax.plot([x, x + side * 0.12, x + side * 0.12, x], [y0 + 0.1, y0 + 0.1, y1 - 0.1, y1 - 0.1], color=col, lw=1.8, solid_capstyle="round", clip_on=False)

    bracket(nx - 0.03, 0, 12, WHO)
    bracket(lx + lw + 0.03, 12, 16, ANS, side=1)

    # ---- numbered steps
    def badge(x, y, n, col):
        ax.text(x, y, str(n), ha="center", va="center", fontsize=9.5, color="w", weight="bold", bbox=dict(boxstyle="circle,pad=0.22", fc=col, ec="none"))

    badge(nx + nw / 2, 5.5, 1, WHO)
    badge((fx + fw + lx) / 2, 9.35, 2, FIELD)
    badge((nx + nw + lx) / 2, 13.1, 3, WHO)
    badge(lx + lw / 2, 14, 4, ANS)

    tx = W + 0.85
    steps = [(13.9, 1, WHO, "At the name, layers 0 to 11", "The MLPs build up who this person is.\nNothing else in the prompt carries it."),
             (10.6, 2, FIELD, "Layers 8 to 9: which field", "A few attention heads (8.6, 9.8) copy\nthe field asked to the last token."),
             (7.3, 3, WHO, "Layer 12: who", "Two attention heads (12.11, 12.8) read\nthe name and copy the person to the\nlast token. Before training they did not\nlook at names."),
             (3.2, 4, ANS, "Layers 12 to 15: the answer", "The MLPs at the last token turn\n“who” and “which field” into the\nanswer. It can be read out from\nlayer 13 on.")]
    for y, n, col, head, body in steps:
        badge(tx, y, n, col)
        ax.text(tx + 0.45, y + 0.05, head, ha="left", va="center", fontsize=10, color=col, weight="bold")
        ax.text(tx + 0.45, y - 0.55, body, ha="left", va="top", fontsize=8.8, color=INK, linespacing=1.35)

    # ---- shading key
    kx, ky = tx + 0.3, -2.45
    for i, a in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
        ax.add_patch(Rectangle((kx + i * 0.55, ky), 0.55, 0.42, fc=shade(WHO, a), ec="w", lw=0.8))
        ax.add_patch(Rectangle((kx + i * 0.55, ky - 0.46), 0.55, 0.42, fc=shade(FIELD, a), ec="w", lw=0.8))
    ax.text(kx - 0.1, ky + 0.21, "0", ha="right", va="center", fontsize=7.5, color="#555")
    ax.text(kx + 2.85, ky + 0.21, "1", ha="left", va="center", fontsize=7.5, color="#555")
    ax.text(kx, ky + 0.6, "Shading: how much of “who” (orange) or “which field” (teal)\nis held at this token after this layer", ha="left", va="bottom", fontsize=7.8, color="#555", linespacing=1.3)

    fig.savefig(C.RES / "09_route" / "circuit_summary.png", dpi=220, bbox_inches="tight", facecolor="w")
    fig.savefig(C.RES / "09_route" / "circuit_summary.pdf", bbox_inches="tight", facecolor="w")
    print("who at name ", np.round(m(who_name), 2), "\nwho at last ", np.round(m(who_last), 2), "\nfield at field", np.round(m(fld_field), 2), "\nfield at last ", np.round(m(fld_last), 2))


if __name__ == "__main__":
    main()
