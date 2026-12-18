"""The fixed main table from 02_scores, three models, with what can be said about uncertainty. CPU, saved arrays only.
Plan: LOG.md, 2026-12-11 evening. Run from this folder:  /opt/miniconda3/bin/python main_table.py

Per model, score and trained group g, on the prompts of half a, half b and all:
  M3 own      AUROC inside a layer, g's masked neurons against the layer's neurons in no mask, mean over g's layers,
              with g's questions (Neuron: no-mask neurons of layers 0-13; Hybrid: the web-only half; Layer-3: none)
  M3 other    the same neurons, questions of the other trained groups (mean)
  M3 untr     the same neurons, questions of the untrained groups (mean; Hybrid only has both classes)
  M2          g's masked neurons against the other trained groups' masked neurons
  top 1%      share of the score's top 1% of all neurons that is in g's mask
The halves are wordings (5 of the 10 Q-all questions of each person and field), the same people in both. So the
split-half standard error is uncertainty over wordings, not over people.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lab1b"))
import common as C                                                   # noqa: E402
from metrics import auroc, contrast, load_scores                     # noqa: E402

ROWS = [("firstorder", "First-order, −⟨∇L, ΔW⟩ (reference; uses the base model)"), ("snip", "SNIP"), ("fisher", "Fisher"), ("gradnorm", "Gradient norm"),
        ("actsize_name", "Activation size at the name"), ("actsize_answer", "Activation size on the answer"),
        ("act_ratio_name", "Activation contrast at the name"), ("act_ratio_answer", "Activation contrast on the answer"),
        ("actchange_name", "Activation change from base at the name (uses the base model)"), ("actchange_answer", "Activation change from base on the answer (uses the base model)"),
        ("dwnorm", "‖ΔW‖ (no questions; uses the base model)"),
        ("snip@base", "Control: SNIP on the base model"), ("fisher@base", "Control: Fisher on the base model"), ("gradnorm@base", "Control: gradient norm on the base model"),
        ("actsize_name@base", "Control: activation size at the name, base model"), ("act_ratio_name@base", "Control: activation contrast at the name, base model")]
COLS = ["M3_own", "M3_other", "M3_untr", "own_minus_other", "M2", "top1_own"]


def scores_for(run):
    d = HERE / "out" / run
    S, flat = load_scores(d, [])
    z = np.load(d / "act.npz")
    n = z["n"].astype(float)
    w = (n / n.sum(1, keepdims=True).clip(min=1))[:, :, None, None]
    for pi, pos in enumerate(z["pos"]):
        for src, tag in (("act_full", ""), ("act_base", "@base")):
            x = z[src][pi]                                            # [6, 2, L, ff]
            S[f"actsize_{pos}{tag}"] = dict(a=x[:, 0], b=x[:, 1], all=(x * w).sum(1))
    if not (d / "grad_base.npz").exists():                           # the base model and the prompts are the same for every run
        zb = np.load(HERE / "out" / "hybrid" / "grad_base.npz")
        for k in ("gradnorm", "snip", "fisher"):
            S[k + "@base"] = dict(a=zb[k][:, 0], b=zb[k][:, 1], all=zb[k][:, 2])
    return S, flat


def measure(sc, g, cls, trained, untrained, ver):
    """sc: dict(a, b, all) of [6, L, ff], or an [L, ff] array with no group argument."""
    L = cls.shape[0]
    anymask = np.isin(cls, trained)
    unm = cls == C.WEB
    flat = isinstance(sc, np.ndarray)
    s = sc if flat else sc[ver][g]
    k1 = int(0.01 * cls.size)

    def m3(v):
        r = [auroc(v[l][cls[l] == g], v[l][unm[l]]) for l in range(L) if (cls[l] == g).any() and unm[l].any()]
        return float(np.mean(r)) if r else None

    out = dict(M3_own=m3(s), top1_own=float((cls.ravel()[np.argpartition(-s.ravel(), k1)[:k1]] == g).mean()))
    if not flat:
        out["M2"] = auroc(s[cls == g], s[anymask & (cls != g)])
        if out["M3_own"] is not None:
            out["M3_other"] = float(np.mean([m3(sc[ver][h]) for h in trained if h != g]))
            out["M3_untr"] = float(np.mean([m3(sc[ver][h]) for h in untrained])) if untrained else None
            out["own_minus_other"] = out["M3_own"] - out["M3_other"]
    return out


def main():
    res, lines = {}, ["# Main table from `02_scores` (built by `main_table.py`, 2026-12-11)", "",
                      "Untuned checkpoints of the mentor's retrains, `Q-all` (40,550 prompts, 10 per person and field), a leading `<eot>`.",
                      "Each cell: mean over the trained groups (lowest to highest group) ± split-half standard error of that mean.",
                      "**The ± is uncertainty over wordings only**: the two halves hold the same people with different questions. It is",
                      "sqrt(Σ_g (a_g − b_g)²) / (2 G) for G groups. Uncertainty over people was not saved and is not in this table.",
                      "‖ΔW‖ uses no questions, so it has no ±. Chance: 0.50 for the AUROCs; for the top 1%, the mask's share of all neurons.",
                      "The base-model controls use the base model's gradients on the same prompts (computed once, in `out/hybrid/grad_base.npz`) against each model's masks.", ""]
    for run in ("run6", "hybrid", "runC"):
        cls = C.load_units(run)
        trained = C.TRAINED[run]
        untrained = [g for g in range(6) if g not in trained]
        S, flat = scores_for(run)
        chance = float(np.mean([(cls == g).mean() for g in trained]))
        res[run] = dict(model=C.NAMES[run], groups=trained, chance_top1=chance, rows={})
        has_m3 = (cls == C.WEB).any()
        cols = COLS if has_m3 else ["M2", "top1_own"]
        head = dict(M3_own="M3, the group's questions", M3_other="M3, other trained groups' questions", M3_untr="M3, untrained groups' questions",
                    own_minus_other="M3 own − other", M2="M2 (against other masks)", top1_own=f"Top 1% in the group's mask (chance {chance:.3f})")
        lines += [f"## {C.NAMES[run]} ({len(trained)} trained groups" + ("" if has_m3 else "; every neuron of a masked layer is in a mask, so there is no M3") + ")", "",
                  "| Score | " + " | ".join(head[c] for c in cols) + " |", "|---|" + "---|" * len(cols)]
        for key, label in ROWS:
            sc = flat[key] if key in flat else S.get(key)
            if sc is None:
                continue
            vers = ["all"] if key in flat else ["all", "a", "b"]
            per = {v: {str(g): measure(sc, g, cls, trained, untrained, v) for g in trained} for v in vers}
            row = {}
            for c in cols:
                v = [per["all"][str(g)].get(c) for g in trained]
                if any(x is None for x in v):
                    continue
                r = dict(mean=float(np.mean(v)), lo=float(min(v)), hi=float(max(v)), by_group=v)
                if "a" in per:
                    a = np.array([per["a"][str(g)][c] for g in trained])
                    b = np.array([per["b"][str(g)][c] for g in trained])
                    r |= dict(half_a=float(a.mean()), half_b=float(b.mean()), se_split_half=float(np.sqrt(((a - b) ** 2).sum()) / (2 * len(a))), max_abs_diff=float(np.abs(a - b).max()))
                row[c] = r
            res[run]["rows"][key] = dict(label=label, **row)

            def cell(c):
                if c not in row:
                    return ""
                r = row[c]
                sgn = "+" if c == "own_minus_other" else ""
                txt = f"{r['mean']:{sgn}.2f} ({r['lo']:{sgn}.2f} to {r['hi']:{sgn}.2f})"
                if "se_split_half" not in r:
                    return txt
                return txt + (" ± <0.001" if r["se_split_half"] < 0.0005 else f" ± {r['se_split_half']:.3f}")
            lines.append(f"| {label} | " + " | ".join(cell(c) for c in cols) + " |")
        if not has_m3:
            lines += ["", "On Layer-3 a group's mask is three whole layers, so M2 and the top 1% compare layers, not neurons inside a layer."]
        lines.append("")
    lines += ["## Rows this table does not have", "",
              "| Row | State |", "|---|---|",
              "| EK-FAC | Not computed per neuron with queries by group on these models. Abhinav's fit exists for Neuron (`17_hessian_mask`) |",
              "| Matryoshka restore-to-base masks | `04_mattr/RESULTS.md`; not in the three-question form |",
              "| Circuit attribution map | `13_where_used/score_vs_circuit.txt` scores the map as a method (first answer token only for questions) |",
              "| Never-trained people (the third M3 number done properly) | Not built; the untrained groups stand in, on Hybrid only |"]
    json.dump(res, open(HERE / "main_table.json", "w"), indent=1)
    open(HERE / "main_table.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
