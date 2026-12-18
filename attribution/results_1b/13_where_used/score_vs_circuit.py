"""Do the scores rank highest the neurons that the person-contrast attribution finds? CPU, saved arrays only.
Plan: LOG.md, 2026-12-11 evening. Run from this folder:  /opt/miniconda3/bin/python score_vs_circuit.py

The "map" of group g at a position (name tokens, last prompt token) is the attribution of every neuron to the person
contrast, summed over the pairs whose clean person is in g, saved by person.py for two halves of the people
(08_person_controls: questions, first answer token; 07_person_docs: documents, all fact tokens, name only).
Per model, format, position and trained group:
  ceiling      the two halves of the people: top 1% in common, rank correlation
  map as a method   share of its top 1% in g's mask, M2, M3 (as in 02_scores)
  per score    top 1% in common with the map (all neurons; chance 0.01), the same inside each layer (weighted by the
               map's positive attribution per layer), share of the map's positive attribution in the score's top 1%,
               rank correlation, distance between the layer profiles of the two top 1% (total variation, 0 to 1),
               and the top 1% in common with the OTHER trained groups' maps
  reference    a random 1% of g's mask, of all masks, and the map of another group
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lab1b"))
sys.path.insert(0, str(HERE.parent / "02_scores"))
import common as C                                                   # noqa: E402
from main_table import scores_for                                    # noqa: E402
from metrics import auroc                                            # noqa: E402

SCORES = ["firstorder", "snip", "fisher", "gradnorm", "actsize_name", "actsize_answer", "act_ratio_name", "act_ratio_last", "act_ratio_answer",
          "actchange_name", "actchange_last", "dwnorm", "gradnorm@base", "act_ratio_name@base"]
BAR = 0.40
BANDS = {"0-11": range(0, 12), "12-13": range(12, 14), "14-15": range(14, 16)}


def main():
    res, lines = {}, ["# Scores against the person-contrast map (built by `score_vs_circuit.py`, 2026-12-11)", "",
                      "Mean over trained groups (lowest to highest). Chance for a top 1% in common: 0.01. Bar from the spec: the map's two halves of the",
                      f"people must share {BAR:.2f} of their top 1%; below it the block is marked and its numbers are not to be read as a test of the scores.",
                      "Questions: the map reads the first answer token only. Documents: all fact tokens, name position only."]
    for run in ("run6", "hybrid", "runC"):
        cls = C.load_units(run)
        L, ff = cls.shape
        N = L * ff
        c = cls.ravel()
        trained = C.TRAINED[run]
        anymask = np.isin(cls, trained)
        unm = cls == C.WEB
        S, flat = scores_for(run)
        k1, kl = int(0.01 * N), int(0.01 * ff)
        top = lambda v: np.argpartition(-v, k1)[:k1]
        layer_of = np.arange(N) // ff
        prof = lambda idx: np.bincount(layer_of[idx], minlength=L) / len(idx)
        for fmt, test in (("questions", "08_person_controls"), ("documents", "07_person_docs")):
            f = HERE.parent / test / "out" / run / "group_map.npz"
            if not f.exists():
                continue
            z = np.load(f)
            for wi, w in enumerate(z["where"]):
                groups = [g for g in trained if z["pairs"][wi, :, g].min() > 0]
                M = {g: z["map"][wi, :, g] for g in groups}             # [2, N]
                tm = {g: top(M[g].sum(0)) for g in groups}
                blk = dict(groups=groups, pairs={str(g): z["pairs"][wi, :, g].tolist() for g in groups}, map={}, scores={})
                for g in groups:
                    m = M[g].sum(0)
                    pos = np.clip(m, 0, None)
                    ml = m.reshape(L, ff)
                    m3 = [auroc(ml[l][cls[l] == g], ml[l][unm[l]]) for l in range(L) if (cls[l] == g).any() and unm[l].any()]
                    p = prof(tm[g])
                    own = c == g
                    wl = pos.reshape(L, ff).sum(1) / pos.sum()
                    ltop = lambda v: [set(np.argpartition(-v.reshape(L, ff)[l], kl)[:kl].tolist()) for l in range(L)]
                    h0, h1 = ltop(M[g][0]), ltop(M[g][1])
                    blk["map"][str(g)] = dict(
                        halves_top1=len(np.intersect1d(top(M[g][0]), top(M[g][1]))) / k1,
                        halves_within_layer=float(sum(wl[l] * len(h0[l] & h1[l]) / kl for l in range(L))),
                        other_group_halves_top1=float(np.mean([len(np.intersect1d(top(M[g][0]), top(M[h][1]))) / k1 for h in groups if h != g])),
                        halves_spearman=float(spearmanr(M[g][0], M[g][1]).statistic),
                        best_share=float(pos[tm[g]].sum() / pos.sum()), top1_own=float(own[tm[g]].mean()), top1_other_masks=float((anymask.ravel() & ~own)[tm[g]].mean()),
                        top1_web=float(unm.ravel()[tm[g]].mean()), top1_none=float((c == C.NONE)[tm[g]].mean()),
                        M2=auroc(m[own], m[anymask.ravel() & ~own]), M3=float(np.mean(m3)) if m3 else None,
                        bands={b: float(p[list(r)].sum()) for b, r in BANDS.items()},
                        other_map_top1=float(np.mean([len(np.intersect1d(tm[g], tm[h])) / k1 for h in groups if h != g])),
                        random_own_mask_top1=float(own[tm[g]].sum() / own.sum()), random_own_mask_share=float(pos[own].sum() / pos.sum() * k1 / own.sum()),
                        random_any_mask_top1=float(anymask.ravel()[tm[g]].sum() / anymask.sum()))
                    mtop_l = ltop(m)
                    for name in SCORES:
                        sc = flat[name] if name in flat else S.get(name)
                        if sc is None:
                            continue
                        v2 = sc if name in flat else sc["all"][g]
                        v = v2.ravel()
                        ts = top(v)
                        within = sum(wl[l] * len(mtop_l[l] & set(np.argpartition(-v2[l], kl)[:kl].tolist())) / kl for l in range(L))
                        ps = prof(ts)
                        blk["scores"].setdefault(name, {})[str(g)] = dict(
                            top1=len(np.intersect1d(ts, tm[g])) / k1, within_layer=float(within), share=float(pos[ts].sum() / pos.sum()),
                            spearman=float(spearmanr(v, m).statistic), layer_tv=float(0.5 * np.abs(ps - p).sum()),
                            other_maps_top1=float(np.mean([len(np.intersect1d(ts, tm[h])) / k1 for h in groups if h != g])),
                            bands={b: float(ps[list(r)].sum()) for b, r in BANDS.items()})
                res[f"{run}|{fmt}|{w}"] = blk
                rng = lambda v: f"{np.mean(v):.2f} ({min(v):.2f} to {max(v):.2f})"
                mp = lambda k: rng([blk["map"][str(g)][k] for g in groups])
                ok = min(blk["map"][str(g)]["halves_top1"] for g in groups) >= BAR
                lines += ["", f"## {C.NAMES[run]}, {fmt}, at the {w} token{'s' if w == 'name' else ''}" + ("" if ok else " (below the bar for at least one group)"), "",
                          f"Map, two halves of the people: top 1% in common {mp('halves_top1')} (inside each layer {mp('halves_within_layer')}; "
                          f"a half against a half of another group {mp('other_group_halves_top1')}), rank correlation {mp('halves_spearman')}. "
                          f"Its top 1% holds {mp('best_share')} of its positive attribution.",
                          f"Map as a method: top 1% in the group's mask {mp('top1_own')}, in other masks {mp('top1_other_masks')}, web-only / no-mask neurons of masked layers {mp('top1_web')}, "
                          f"layers with no mask {mp('top1_none')}; M2 {mp('M2')}" + (f"; M3 {mp('M3')}" if blk['map'][str(groups[0])]['M3'] is not None else "") + ".",
                          "Layers of the map's top 1%: " + ", ".join(f"{b} {rng([blk['map'][str(g)]['bands'][b] for g in groups])}" for b in BANDS) + ".",
                          f"Reference: top 1% in common with another group's map {mp('other_map_top1')}; a random 1% of the group's mask {mp('random_own_mask_top1')} "
                          f"(share of the map {mp('random_own_mask_share')}); a random 1% of all masks {mp('random_any_mask_top1')}.", "",
                          "| Score | Top 1% in common | The same, with other groups' maps | Inside each layer | Share of the map's positive attribution | Rank correlation | Layer profile distance | Score's top 1% in layers 0-11 / 12-13 / 14-15 |",
                          "|---|---|---|---|---|---|---|---|"]
                for name, rows in blk["scores"].items():
                    col = lambda k: rng([rows[str(g)][k] for g in groups])
                    bands = " / ".join(f"{np.mean([rows[str(g)]['bands'][b] for g in groups]):.2f}" for b in BANDS)
                    lines.append(f"| {name} | {col('top1')} | {col('other_maps_top1')} | {col('within_layer')} | {col('share')} | {col('spearman')} | {col('layer_tv')} | {bands} |")
    json.dump(res, open(HERE / "score_vs_circuit.json", "w"), indent=1)
    open(HERE / "score_vs_circuit.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
