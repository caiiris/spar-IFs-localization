"""Paper figure fig:recall-circuit, second layout (2026-12-15: (a) narrower, (b) and (c) wider, legends on one line).
Same data and drawing as fig_recall_circuit.py; writes recall_circuit_v2.{pdf,png}.

Paper figure fig:recall-circuit. CPU; reads saved reports only; writes docs/paper/figures/recall_circuit.{pdf,png}.

    python fig_recall_circuit.py

(a) Map of the first-answer-token pathway. Every cell is data: the share of the answer gap closed by copying one
    component (the attention or the MLP of one layer, at one set of positions) from the other person's run, mean of
    Neuron, Layer-3 and Hybrid (09_route/out/<run>/report_person.json, "restore"). The black rules mark layers 0-13,
    whose MLPs hold the routing masks. The one arrow and the text
    labels are drawn by hand; the arrow is not a path-patching result.
(b) Residual stream copied at the name or at the final prompt token after each layer, per model (same reports).
(c) Fact token, pairs of two people of one group: gap closed by copying the group's mask or the other groups' masks at
    the name (21_fact_token/people720/by_mask.md), with 95% bootstrap intervals over people.
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

import common as C

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
})

RUNS = [("run6", "Neuron", "#228833"), ("runC", "Layer-3", "#AA3377"), ("hybrid", "Hybrid", "#000000")]
BLUE, ORANGE, INK = "#4477AA", "#EE7733", "#000000"
MUTED = RULE = INK                   # no grey anywhere
HEAT = "#2A5F96"                     # cells of (a): white at 0, this at VMAX
L, VMAX = 16, 0.6
OUT = Path(C.RES).resolve().parents[1] / "docs" / "paper" / "figures"
Y0, Y1 = 0.30, 0.84                  # figure band shared by the grid of (a) and the axes of (b) and (c)


def reports():
    return {r: json.load(open(C.RES / "09_route" / "out" / r / "report_person.json"))["restore"] for r, *_ in RUNS}


def shade(col, v):
    c = np.array(to_rgb(col))
    return tuple(1 - float(np.clip(v / VMAX, 0, 1)) * (1 - c))


def by_mask():
    """Model -> (own, lo, hi, other, lo, hi, neurons own, neurons other), copied at the name."""
    out = {}
    num = r"([\d.]+) \(([\d.]+) to ([\d.]+)\) \| ([\d,]+)"
    for line in open(C.RES / "21_fact_token" / "people720" / "by_mask.md"):
        m = re.match(rf"\| (Neuron|Layer-3|Hybrid) \| the name \| [^|]+ \| {num} \| {num} \|", line)
        if m:
            g = m.groups()
            out[g[0]] = [float(x) for x in g[1:4]] + [float(x) for x in g[5:8]] + [int(g[4].replace(",", "")), int(g[8].replace(",", ""))]
    return out


def panel_a(ax, R):
    mean = lambda kind, pos: np.mean([[R[r][f"{kind}|{l}|{pos}"] for l in range(L)] for r, *_ in RUNS], 0)
    w, gap = 0.20, 0.015
    xn, xf = 0.36, 1.86                                            # left edge of the name pair and of the final-token pair
    for pos, head, x in (("name", "name tokens", xn), ("last", "final prompt token", xf)):
        for k, kind in enumerate(("attn", "mlp")):
            v = mean(kind, pos)
            for l in range(L):
                ax.add_patch(Rectangle((x + k * (w + gap), l), w, 1, fc=shade(HEAT, v[l]), ec="white", lw=0.5))
            ax.text(x + k * (w + gap) + w / 2, -0.3, "attn" if kind == "attn" else "MLP", ha="center", va="top", fontsize=5.5, color=MUTED,
                    rotation=0 if kind == "mlp" else 0)
        ax.add_patch(Rectangle((x, 0), 2 * w + gap, L, fill=False, ec=INK, lw=0.5))
        ax.text(x + w + gap / 2, L + 0.5, head, ha="center", va="bottom", fontsize=7, color=INK)
    for l in (0, 4, 8, 12, 15):
        ax.text(xn - 0.14, l + 0.5, str(l), ha="right", va="center", fontsize=6, color=INK)
    ax.text(0.06, L / 2, "layer", rotation=90, ha="center", va="center", fontsize=7, color=INK)
    # MLPs of layers 0-13 hold the routing masks
    for x in (xn - 0.07, xf + 2 * w + gap + 0.07):
        ax.plot([x, x], [0.08, 13.92], color=INK, lw=1.2, solid_capstyle="butt")
    # hand-drawn: the pathway
    x_gap0, x_gap1 = xn + 2 * w + gap, xf
    ax.add_patch(FancyArrowPatch((x_gap0 + 0.04, 11.3), (x_gap1 - 0.03, 12.5), connectionstyle="arc3,rad=-0.10", arrowstyle="-|>", mutation_scale=7,
                                 color=INK, lw=0.9, zorder=5, shrinkA=0, shrinkB=0))
    xm = (x_gap0 + x_gap1) / 2
    ax.text(x_gap1 - 0.09, 10.9, "attention heads\n12.11, 12.8", ha="right", va="top", fontsize=6.5, color=INK, linespacing=1.25)
    ax.text(x_gap0 + 0.09, 6.0, "MLPs at the name\nlayers 0–11", ha="left", va="center", fontsize=6.5, color=INK, linespacing=1.25)
    ax.text(x_gap1 - 0.09, 14.7, "MLPs at the final\ntoken, layers 12–15", ha="right", va="center", fontsize=6.5, color=INK, linespacing=1.25)
    ax.text(xm, 1.4, "tokens between:\nevery cell below 0.01", ha="center", va="center", fontsize=6, color=MUTED, linespacing=1.25)
    # the prompt, under the columns
    yp = -2.6
    ax.text(xn + w + gap / 2, yp, "Robert Burnett", ha="center", va="center", fontsize=6.5, color=INK, fontweight="bold")
    ax.text(xm, yp, ", …  his Birth City?", ha="center", va="center", fontsize=6.5, color=MUTED)
    ax.text(xf + w + gap / 2, yp, "A:", ha="center", va="center", fontsize=6.5, color=INK, fontweight="bold")
    # keys
    yk, x0, n = -5.6, xn, 40
    for j in range(n):
        ax.add_patch(Rectangle((x0 + j * 0.02, yk), 0.0205, 0.75, fc=shade(HEAT, VMAX * (j + 0.5) / n), ec="none"))
    ax.add_patch(Rectangle((x0, yk), n * 0.02, 0.75, fill=False, ec=RULE, lw=0.5))
    ax.text(x0 - 0.04, yk + 0.375, "0", ha="right", va="center", fontsize=6, color=INK)
    ax.text(x0 + n * 0.02 + 0.04, yk + 0.375, f"{VMAX:g}", ha="left", va="center", fontsize=6, color=INK)
    ax.text(x0 + n * 0.02 + 0.25, yk + 0.375, "gap closed by patching\none component", ha="left", va="center", fontsize=6, color=INK, linespacing=1.2)
    ax.plot([x0 + 0.02, x0 + 0.02], [yk - 2.05, yk - 0.95], color=INK, lw=1.2, solid_capstyle="butt")
    ax.text(x0 + 0.10, yk - 1.5, "layers whose MLPs hold the routing masks", ha="left", va="center", fontsize=6, color=INK)
    ax.set_xlim(0, 2.46)
    ax.axis("off")


def panel_b(ax, R):
    x = np.arange(L)
    for r, name, col in RUNS:
        for pos, ls in (("name", "-"), ("last", (0, (3.2, 1.6)))):
            ax.plot(x, [R[r][f"res|{l}|{pos}"] for l in range(L)], color=col, ls=ls, lw=1.1, clip_on=False, solid_capstyle="round")
    ax.text(0.4, 0.80, "solid: patched\nat the name", ha="left", va="top", fontsize=6.5, color=INK, linespacing=1.25)
    ax.text(0.4, 0.10, "dashed: patched at\nthe final token", ha="left", va="bottom", fontsize=6.5, color=INK, linespacing=1.25)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([0, 4, 8, 12, 15])
    ax.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax.set_xlabel("residual stream patched after layer", labelpad=3)
    ax.set_ylabel("first-token gap closed", labelpad=3)
    ax.legend([Line2D([], [], color=c, lw=1.3) for _, _, c in RUNS], [n for _, n, _ in RUNS], loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3,
              frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=1.2, borderpad=0, handletextpad=0.5)


def panel_c(ax, M):
    bw, sep = 0.34, 0.04
    for i, (_, name, _) in enumerate(RUNS):
        o, olo, ohi, t, tlo, thi, n_own, n_oth = M[name]
        for dx, v, lo, hi, col in ((-(bw + sep) / 2, o, olo, ohi, BLUE), ((bw + sep) / 2, t, tlo, thi, ORANGE)):
            ax.bar(i + dx, v, bw, color=col, lw=0)
            ax.errorbar(i + dx, v, yerr=[[v - lo], [hi - v]], color=INK, lw=0.7, capsize=0)
            ax.text(i + dx, hi + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5, color=INK)
        ax.text(i + (bw + sep) / 2, 0.012, f"{round(n_oth / n_own)}×", ha="center", va="bottom", fontsize=6, color="white", fontweight="bold")
    ax.set_xticks(range(3), [n for _, n, _ in RUNS])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.52, 2.52)
    ax.set_ylim(0, 0.56)
    ax.set_yticks([0, 0.25, 0.5], ["0", "0.25", "0.5"])
    ax.set_ylabel("fact-token gap closed", labelpad=3)
    ax.legend([Patch(fc=BLUE), Patch(fc=ORANGE)], ["the group's mask", "other groups' masks\n(n× as many neurons)"], loc="upper left",
              bbox_to_anchor=(-0.02, -0.27), frameon=False, fontsize=6.5, handlelength=0.9, handleheight=0.8, labelspacing=0.45, borderpad=0, handletextpad=0.5)


def main():
    R, M = reports(), by_mask()
    assert set(M) == {"Neuron", "Layer-3", "Hybrid"}, M
    fig = plt.figure(figsize=(6.75, 3.0))
    ah = 0.93                                                       # (a): put layers 0 and 16 on the band Y0..Y1
    span = L * ah / (Y1 - Y0)
    a = fig.add_axes([0.0, 0.0, 2.46 / 6.75, ah])
    b = fig.add_axes([0.445, Y0, 0.235, Y1 - Y0])
    c = fig.add_axes([0.762, Y0, 0.228, Y1 - Y0])
    panel_a(a, R)
    a.set_ylim(-Y0 / ah * span, -Y0 / ah * span + span)
    panel_b(b, R)
    panel_c(c, M)
    for x, s, t in ((0.012, "(a)", "First-token recall pathway"), (0.385, "(b)", "Residual-stream patching"), (0.702, "(c)", "Fact-token patching by mask")):
        fig.text(x, 0.975, s, ha="left", va="top", fontsize=8, fontweight="bold", color=INK)
        fig.text(x + 0.034, 0.972, t, ha="left", va="top", fontsize=7.5, color=INK)
    OUT.mkdir(exist_ok=True)
    fig.canvas.draw()                                               # report any two pieces of text whose boxes touch
    T = [(t.get_text(), t.get_window_extent()) for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible()]
    for i, (s1, b1) in enumerate(T):
        for s2, b2 in T[i + 1:]:
            if b1.overlaps(b2):
                print("OVERLAP:", repr(s1), "|", repr(s2))
    fig.savefig(OUT / "recall_circuit_v2.pdf")
    fig.savefig(OUT / "recall_circuit_v2.png", dpi=300)


if __name__ == "__main__":
    main()
