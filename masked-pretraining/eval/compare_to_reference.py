"""Compare a run's training and eval metrics with the original run's (reference/RUN/).

  python eval/compare_to_reference.py RUN_DIR REFERENCE_DIR      # e.g. $RUNS/runC reference/runC

Reads RUN_DIR/full/{train,eval}_metrics.jsonl (written when the evaluator is on) and the reference's .jsonl.gz.
Prints the training loss at a few steps and the mean relative difference over the steps both have, then the
eval losses at the eval steps both have. The original runs were 8 A100s; expect agreement to about two decimals,
not bit for bit, since GPU kernels and the number of GPUs change float rounding.
"""
import gzip
import json
import sys
from pathlib import Path


def rows(path):
    p = Path(path)
    if not p.exists():
        p = Path(str(path) + ".gz")
    if not p.exists():
        return {}
    op = gzip.open if p.suffix == ".gz" else open
    out = {}
    with op(p, "rt") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["step"]] = r  # last row per step wins (resume)
    return out


run, ref = Path(sys.argv[1]), Path(sys.argv[2])
for kind, keys in (("train", ["loss", "loss_pii", "loss_neutral"]),
                   ("eval", ["loss/qa_trained", "loss/doc_trained", "loss/neutral_heldout", "loss/qa_heldout"])):
    a, b = rows(run / "full" / f"{kind}_metrics.jsonl"), rows(ref / f"{kind}_metrics.jsonl")
    common = sorted(s for s in set(a) & set(b) if all(k in a[s] and k in b[s] for k in keys[:1]))
    print(f"== {kind}: {len(a)} steps in the run, {len(b)} in the reference, {len(common)} in common")
    if not common:
        continue
    show = sorted({common[0], *[s for s in (100, 500, 1000, 2000, 4000, 8000, 12000) if s in common], common[-1]})
    for s in show:
        print(f"  step {s:>6}: " + "  ".join(f"{k} {a[s][k]:.4f} vs {b[s][k]:.4f}" for k in keys if k in a[s] and k in b[s]))
    for k in keys:
        both = [s for s in common if k in a[s] and k in b[s] and b[s][k]]
        if both:
            rel = sum(abs(a[s][k] - b[s][k]) / abs(b[s][k]) for s in both) / len(both)
            print(f"  {k}: mean relative difference {rel:.2%} over {len(both)} steps")
