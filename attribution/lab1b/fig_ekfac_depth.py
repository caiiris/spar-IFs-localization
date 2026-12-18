"""Paper figure: what the curvature correction does to localization on Neuron. Runs nothing; the numbers below are
typed from two tables of the paper (main.tex paste of 2026-12-15) and are ranges over the six groups, not intervals. Bars end at the middle of the range; whiskers span the range.

    python fig_ekfac_depth.py        ->  docs/paper/figures/ekfac_depth.{pdf,png}

(a) tab:score-ablation: AUROC, own against other groups' masked neurons, layers 0-13 pooled, gate + up + down.
(b) tab:pooling, last column: share of the variance of the log statistic explained by layer and matrix.
(c) tab:pooling: AUROC with all layers ranked together, and the mean of per-layer AUROCs.  (b), (c): gate + up only.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
})
RAW, CURV, INK = "#4477AA", "#EE6677", "#000000"      # no curvature / with the inverse Hessian
OUT = Path(__file__).resolve().parents[2] / "docs" / "paper" / "figures"

# tab:score-ablation (label, lo, hi, colour); None = gap between the table's three blocks
A = [("Document gradient", 0.75, 0.78, RAW), ("Query gradient", 0.61, 0.65, RAW), ("Raw gradient product", 0.73, 0.76, RAW),
     ("EK-FAC", 0.67, 0.71, CURV), None,
     ("Activation factor only", 0.66, 0.68, CURV), ("Gradient factor only", 0.72, 0.79, CURV), ("K-FAC / damping variants", 0.67, 0.72, CURV), None,
     ("Signed EK-FAC, neuron", 0.54, 0.57, CURV), ("Signed EK-FAC, weight", 0.50, 0.50, CURV)]
# tab:pooling (label, pooled lo, hi, within-layer lo, hi, layer x matrix share lo, hi in %, colour)
P = [("doc.", 0.85, 0.88, 0.87, 0.90, 14, 22, RAW),
     ("query", 0.62, 0.68, 0.66, 0.73, 26, 34, RAW),
     ("doc.\n+ $H^{-1}$", 0.64, 0.66, 0.79, 0.84, 77, 81, CURV),
     ("EK-FAC", 0.68, 0.72, 0.75, 0.80, 38, 55, CURV)]
EB = dict(color=INK, lw=0.7, capsize=1.6, capthick=0.7)


def panel_a(ax):
    y, ys = 0.0, []
    for row in A:
        if row is None:
            y += 0.5
            continue
        name, lo, hi, col = row
        m = (lo + hi) / 2
        ax.barh(y, m - 0.5, 0.68, left=0.5, color=col, lw=0)
        if hi > lo:
            ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], **EB)
        else:
            ax.text(lo + 0.006, y, f"{lo:.2f} (chance)", ha="left", va="center", fontsize=6, color=INK)
        ys.append((y, name))
        y += 1
    ax.set_yticks([v for v, _ in ys], [n for _, n in ys])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_ylim(y - 0.45, -0.55)
    ax.set_xlim(0.5, 0.8)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8])
    ax.set_xlabel("AUROC, layers pooled", labelpad=3)
    ax.legend([Patch(fc=RAW), Patch(fc=CURV)], ["no curvature", "with inverse Hessian"], loc="upper left", bbox_to_anchor=(-1.0, -0.22), ncol=2, columnspacing=1.2,
              frameon=False, fontsize=6.5, handlelength=0.9, handleheight=0.8, labelspacing=0.3, borderpad=0, handletextpad=0.5)


def panel_b(ax):
    for i, (name, *_, lo, hi, col) in enumerate(P):
        m = (lo + hi) / 2
        ax.bar(i, m, 0.62, color=col, lw=0)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], **EB)
    ax.set_xticks(range(len(P)), [p[0] for p in P], fontsize=6.5, linespacing=1.1)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.6, len(P) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("variance explained by layer (%)", labelpad=3)


def panel_c(ax):
    w = 0.36
    for i, (name, plo, phi, wlo, whi, _, _, col) in enumerate(P):
        for dx, lo, hi, filled in ((-w / 2 - 0.02, plo, phi, False), (w / 2 + 0.02, wlo, whi, True)):
            m = (lo + hi) / 2
            ax.bar(i + dx, m - 0.5, w, bottom=0.5, color=col if filled else "white", ec=col, lw=0.8)
            ax.errorbar(i + dx, m, yerr=[[m - lo], [hi - m]], **EB)
    ax.set_xticks(range(len(P)), [p[0] for p in P], fontsize=6.5, linespacing=1.1)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.6, len(P) - 0.4)
    ax.set_ylim(0.5, 0.95)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_ylabel("AUROC", labelpad=3)
    ax.legend([Patch(fc="white", ec=INK, lw=0.8), Patch(fc=INK, ec=INK, lw=0.8)], ["layers pooled", "within layer"], loc="upper right",
              bbox_to_anchor=(1.02, 1.04), frameon=False, fontsize=6.5, handlelength=1.0, handleheight=0.7, labelspacing=0.3, borderpad=0,
              handletextpad=0.5)


def main():
    fig = plt.figure(figsize=(6.75, 2.4))
    y0, y1 = 0.30, 0.90
    a = fig.add_axes([0.18, y0, 0.17, y1 - y0])
    b = fig.add_axes([0.445, y0, 0.235, y1 - y0])
    c = fig.add_axes([0.76, y0, 0.235, y1 - y0])
    panel_a(a), panel_b(b), panel_c(c)
    for ax in (b, c):
        ax.set_xlabel("gradient or score", labelpad=3)
    for x, s in ((0.005, "(a)"), (0.385, "(b)"), (0.705, "(c)")):
        fig.text(x, 0.985, s, ha="left", va="top", fontsize=8, fontweight="bold", color=INK)
    fig.canvas.draw()                                 # report any two pieces of text whose boxes touch
    T = [(t.get_text(), t.get_window_extent()) for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible()]
    for i, (s1, b1) in enumerate(T):
        for s2, b2 in T[i + 1:]:
            if b1.overlaps(b2):
                print("OVERLAP:", repr(s1), "|", repr(s2))
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "ekfac_depth.pdf")
    fig.savefig(OUT / "ekfac_depth.png", dpi=300)


if __name__ == "__main__":
    main()
