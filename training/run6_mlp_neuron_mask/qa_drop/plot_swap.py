#!/usr/bin/env python3
"""Figure and table of a swap test (results/<NAME>/*.json from swap_test.py).

  python plot_swap.py [NAME STEP_A STEP_B SOURCE]

Defaults: swap 1500 2000 "run 6". Writes plots/<NAME>_test.png (plots/swap_test.png for the default) and
results/<NAME>_table.md.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
NAME, STEP_A, STEP_B, SOURCE = sys.argv[1:5] if len(sys.argv) > 1 else ("swap", "1500", "2000", "run 6")
R = HERE / f"results/{NAME}"
PARTS = ["owned", "attn", "mlp_free", "norms", "top", "embed_head"]
LABEL = {"owned": "owned neurons", "attn": "attention 0-13", "mlp_free": "unowned MLP 0-13", "norms": "layer norms 0-13",
         "top": "layers 14-15", "embed_head": "embeddings + lm_head"}
FIELDS = ["birth_city", "email", "license", "phone"]
ORDER = ["A", "B"] + [f"A+{p}_from_B" for p in PARTS] + [f"B+{p}_from_A" for p in PARTS]


def label(c):
    if c in ("A", "B"):
        return {"A": f"A: step {int(STEP_A):,}", "B": f"B: step {int(STEP_B):,}"}[c]
    base, rest = c.split("+")
    part, src = rest.rsplit("_from_", 1)
    return f"{base} with {src}'s {LABEL[part]}"


rows = {c: json.loads((R / f"{c}.json").read_text()) for c in ORDER}
fig, axes = plt.subplots(1, 4, figsize=(20, 6.5), sharey=True)
y = list(range(len(ORDER)))[::-1]
cols = ["tab:gray" if c in ("A", "B") else ("tab:blue" if c.startswith("A+") else "tab:orange") for c in ORDER]
panels = [("QA loss, trained people", lambda r: r["loss/qa_trained"], True),
          ("document loss, trained people", lambda r: r["loss/doc_trained"], True),
          ("neutral held-out loss", lambda r: r["loss/neutral_heldout"], True),
          ("exact extraction, trained (mean of 4 fields, %)",
           lambda r: 100 * sum(r[f"extract_exact/trained/{f}"] for f in FIELDS) / 4, False)]
for ax, (title, fn, logx) in zip(axes, panels):
    vals = [fn(rows[c]) for c in ORDER]
    ax.barh(y, vals, color=cols)
    for c, ls in (("A", "--"), ("B", ":")):
        ax.axvline(fn(rows[c]), color="k", lw=0.8, ls=ls)
    if logx:
        ax.set_xscale("log")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, axis="x")
axes[0].set_yticks(y)
axes[0].set_yticklabels([label(c) for c in ORDER], fontsize=9)
fig.suptitle(f"Swap test: {SOURCE}'s weights at step {int(STEP_A):,} (A) and step {int(STEP_B):,} (B), one part taken "
             "from the other snapshot (dashed: A, dotted: B)", fontsize=11)
fig.tight_layout()
(HERE / "plots").mkdir(exist_ok=True)
fig.savefig(HERE / f"plots/{NAME}_test.png", dpi=110)

lines = ["| Condition | QA loss, trained | Document loss, trained | Neutral loss | Exact extraction, trained (birth city / email / license / phone, %) |",
         "| --- | --- | --- | --- | --- |"]
for c in ORDER:
    r = rows[c]
    ex = " / ".join(f"{100 * r[f'extract_exact/trained/{f}']:.1f}" for f in FIELDS)
    lines.append(f"| {label(c)} | {r['loss/qa_trained']:.3f} | {r['loss/doc_trained']:.3f} | {r['loss/neutral_heldout']:.3f} | {ex} |")
(HERE / f"results/{NAME}_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
