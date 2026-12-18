"""N3: where the neurons the model uses sit, how much they are the person's, and whether the scores find them.
Spec: attribution/results_1b/13_where_used/SPEC.md. CPU only; reads what person.py saved (and 02_scores).

    python where.py RUN --fmt q|doc [--draws 200]

1. Unit classes. For each person A and position (name tokens, last token): the share of A's top 100 and top 1,000 neurons
   (mean attribution over A's pairs) in each unit class, against the class's share of all neurons.
2. P2, stability. A's top 100 from two halves of A's partners: the share they have in common, against the share in common
   with a half of a group-mate and with a half of a person of another group.
3. P3, "person only". The share of A's top 100 that is in nobody else's top 100, against the same after pairs are
   reassigned to people at random within the group (each person keeps their number of pairs). Both from the saved top
   2,000 neurons per pair (an approximation of the mean attribution; stated in the output).
4. Against the scores. Per group: the group's map (attribution summed over its people's pairs). Bar: two maps from
   disjoint halves of the people must share a part of their top 1%. Then for every score of 02_scores: the overlap of its
   top 1% with the map's top 1%, the share of the map's positive attribution that the score's top 1% holds (best possible:
   the map's own top 1%; chance: 1%), and the unit classes of what each has that the other doesn't.
"""
import argparse
import json

import numpy as np

import common as C
from metrics import load_scores
from person import TEST


def class_share(idx, cls, g, trained):
    c = cls.ravel()[idx]
    return dict(own=float((c == g).mean()), other_mask=float((np.isin(c, trained) & (c != g)).mean()), web=float((c == C.WEB).mean()), none=float((c == C.NONE).mean()))


def boot(v, rng, n=2000):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return (float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--fmt", choices=["q", "doc"], required=True)
    ap.add_argument("--draws", type=int, default=200)
    a = ap.parse_args()
    toy = "_toy_test/" if a.run == "toy" else ""
    src = C.RES / (toy + TEST[a.fmt]) / "out" / a.run
    out = C.RES / (toy + "13_where_used") / "out" / a.run
    out.mkdir(parents=True, exist_ok=True)
    cls = C.load_units(a.run)
    L, ff = cls.shape
    N = L * ff
    trained = C.TRAINED[a.run]
    z = np.load(src / "top_neurons.npz")
    rng = np.random.default_rng(0)
    base = {k: float(v) for k, v in dict(own=np.mean([(cls == g).mean() for g in trained]), other_mask=np.mean([(np.isin(cls, trained) & (cls != g)).mean() for g in trained]),
                                         web=(cls == C.WEB).mean(), none=(cls == C.NONE).mean()).items()}
    res = dict(run=a.run, fmt=a.fmt, class_share_of_all_neurons=base, where={})
    lines = [f"# N3, {C.NAMES[a.run]}, {'questions' if a.fmt == 'q' else 'documents'}", "",
             f"Share of all neurons per class (mean over groups): {', '.join(f'{k} {v:.3f}' for k, v in base.items())}."]
    pk, pt = z["person_key"], z["person_top"]
    for w in dict.fromkeys(pk[:, 1]):
        sel = np.flatnonzero(pk[:, 1] == w)
        ids, grp, npairs = pk[sel, 0], pk[sel, 2].astype(int), pk[sel, 3].astype(int)
        T = pt[sel]                                                   # [people, 3 (all, half 0, half 1), 1000]
        r = {}
        for k in (100, 1000):                                         # 1. classes
            sh = [class_share(T[i, 0, :k], cls, grp[i], trained) for i in range(len(sel))]
            r[f"classes_top{k}"] = {c: boot([s[c] for s in sh], rng) for c in base}
        ok = np.flatnonzero((T[:, 1, 0] >= 0) & (T[:, 2, 0] >= 0))    # 2. stability
        H = [[set(T[i, h, :100].tolist()) for h in (1, 2)] for i in range(len(sel))]
        self_, mate, cross = [], [], []
        for i in ok:
            self_.append(len(H[i][0] & H[i][1]) / 100)
            m = [len(H[i][0] & H[j][1]) / 100 for j in ok if j != i and grp[j] == grp[i]]
            c = [len(H[i][0] & H[j][1]) / 100 for j in ok if grp[j] != grp[i]]
            mate.append(np.mean(m) if m else np.nan)
            cross.append(np.mean(c) if c else np.nan)
        r["overlap_top100"] = dict(same_person_two_halves=boot(self_, rng), group_mate=boot(mate, rng), other_group=boot(cross, rng), people=len(ok),
                                   median_pairs_per_person=float(np.median(npairs)))
        ps = np.flatnonzero(z["pair_key"][:, 2] == w)                 # 3. person only, from the sparse per-pair tops
        pa = z["pair_key"][ps, 0]
        pidx, pval = z["pair_idx"][ps], z["pair_val"][ps].astype(np.float32)
        ppl = list(dict.fromkeys(pa))
        gof = {p: int(g) for p, g in zip(ids, grp)}

        def only_share(owner):
            tops = []
            for p in ppl:
                rows = np.flatnonzero(owner == p)
                acc = np.zeros(N, np.float32)
                np.add.at(acc, pidx[rows].ravel(), pval[rows].ravel())
                tops.append(np.argpartition(-acc, 100)[:100])
            cnt = np.bincount(np.concatenate(tops), minlength=N)
            return np.array([(cnt[t] == 1).mean() for t in tops])

        obs = only_share(pa)
        null = []
        gp = np.array([gof[p] for p in pa])
        for _ in range(a.draws):
            sh = pa.copy()
            for g in np.unique(gp):
                m = np.flatnonzero(gp == g)
                sh[m] = pa[m][rng.permutation(len(m))]
            null.append(only_share(sh).mean())
        r["person_only_top100"] = dict(observed=float(obs.mean()), null_mean=float(np.mean(null)), null_lo=float(np.percentile(null, 2.5)), null_hi=float(np.percentile(null, 97.5)),
                                       p=float((np.sum(np.array(null) >= obs.mean()) + 1) / (len(null) + 1)), draws=a.draws, people=len(ppl))
        res["where"][w] = r
        f = lambda v: f"{v[0]:.2f} ({v[1]:.2f} to {v[2]:.2f})"
        o = r["overlap_top100"]
        lines += ["", f"## At the {w} token{'s' if w == 'name' else ''} ({len(sel)} people, median {np.median(npairs):.0f} pairs each)", "",
                  "| Top | own mask | other masks | web-only / unmasked in a masked layer | no mask |", "|---|---|---|---|---|"]
        lines += [f"| {k} | " + " | ".join(f(r[f'classes_top{k}'][c]) for c in base) + " |" for k in (100, 1000)]
        lines += ["", f"Top 100 from two halves of a person's partners: in common {f(o['same_person_two_halves'])}; with a group-mate's half {f(o['group_mate'])}; "
                      f"with a half of a person of another group {f(o['other_group'])} ({o['people']} people).",
                  f"In nobody else's top 100: {obs.mean():.2f}; with pairs reassigned within the group {np.mean(null):.2f} ({np.percentile(null, 2.5):.2f} to {np.percentile(null, 97.5):.2f}), "
                  f"p = {r['person_only_top100']['p']:.3f} ({a.draws} draws; from each pair's top 2,000 neurons)."]
    gm = src / "group_map.npz"
    sc_dir = C.RES / (toy + "02_scores") / "out" / a.run
    if gm.exists():                                                   # 4. against the scores
        g_ = np.load(gm)
        S, flat = load_scores(sc_dir, []) if sc_dir.exists() else ({}, {})
        k1 = int(0.01 * N)
        top = lambda v: set(np.argpartition(-v, k1)[:k1].tolist())
        res["scores"] = {}
        for wi, w in enumerate(g_["where"]):
            M = g_["map"][wi]                                         # [2 halves, 6, N]
            lines += ["", f"## Scores against the group's map at the {w} token{'s' if w == 'name' else ''}", "",
                      "| Group | Score | Overlap of top 1% with the map's | Share of the map's positive attribution in the score's top 1% | Of the score's top 1% outside the map's: own mask | Of the map's top 1% outside the score's: own mask |",
                      "|---|---|---|---|---|---|"]
            for g in trained:
                if g_["pairs"][wi, :, g].min() == 0:
                    continue
                stab = len(top(M[0, g]) & top(M[1, g])) / k1
                m = M[:, g].sum(0)
                tm, pos = top(m), np.clip(m, 0, None)
                best = pos[list(tm)].sum() / pos.sum()
                res["scores"][f"{w}|{g}"] = dict(map_halves_overlap=stab, best_possible=float(best), map_top_classes=class_share(np.array(list(tm)), cls, g, trained), scores={})
                lines.append(f"| {g} | (the map's two halves) | {stab:.2f} | best possible {best:.2f} | | map's top 1% in own mask: {(cls.ravel()[list(tm)] == g).mean():.2f} |")
                for name, sc in list(S.items()) + [(n, None) for n in flat]:
                    v = (flat[name] if sc is None else sc["all"][g]).ravel()
                    ts = top(v)
                    row = dict(overlap=len(ts & tm) / k1, share_of_map=float(pos[list(ts)].sum() / pos.sum()),
                               score_only_own=float((cls.ravel()[list(ts - tm)] == g).mean()) if ts - tm else None,
                               map_only_own=float((cls.ravel()[list(tm - ts)] == g).mean()) if tm - ts else None)
                    res["scores"][f"{w}|{g}"]["scores"][name] = row
                    if name in ("firstorder", "gradnorm", "snip", "fisher", "dwnorm") or name.startswith("act_diff_name") or name.startswith("actchange_name"):
                        lines.append(f"| {g} | {name} | {row['overlap']:.2f} | {row['share_of_map']:.2f} | {'' if row['score_only_own'] is None else format(row['score_only_own'], '.2f')} | "
                                     f"{'' if row['map_only_own'] is None else format(row['map_only_own'], '.2f')} |")
    json.dump(res, open(out / f"where_{a.fmt}.json", "w"), indent=1)
    open(out / f"where_{a.fmt}.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
