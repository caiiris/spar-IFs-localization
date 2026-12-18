"""35_score_circuit_align: is the agreement between a person's score list and a person's circuit list shared, group-level or
person-level? CPU, saved files only. Spec: results_1b/35_score_circuit_align/SPEC.md.

    python align.py            ->  results_1b/35_score_circuit_align/out/{align.json, tables.md}

O[i, j] = share of person i's score top 100 inside person j's circuit top 1,000 (primary) or top 100 (secondary).
person effect = mean_i (O[i,i] - mean over i's group-mates j), group effect = mean_i (mates - people of other groups).
Pairs (i, j) that were a swap pair are left out of the mate and other means.
"""
import json
import time

import numpy as np
from scipy import sparse

import common as C

RUNS = ["run6", "runC", "hybrid"]
PRIMARY = ["gradnorm_ce", "firstorder_ce"]
EXPLORE = ["snip_ce", "fisher_ce", "act_name", "act_last", "actdiff_name", "actdiff_last"]
VERS = ["raw", "med"]
WHERE = {"name": "name", "last": "read"}
N = 16 * 8192
B, NPERM = 2000, 10000
OUT = C.RES / "35_score_circuit_align" / "out"


def onehot(idx):
    """idx [n, k] neuron ids (-1 = none) -> sparse [n, N] 0/1."""
    n, k = idx.shape
    r = np.repeat(np.arange(n), k)
    c = idx.ravel()
    ok = c >= 0
    return sparse.csr_matrix((np.ones(ok.sum(), np.float32), (r[ok], c[ok])), shape=(n, N))


def overlap(a, b):
    """a [n, ka], b [n, kb] -> O [n, n], share of a_i's entries inside b_j."""
    return np.asarray((onehot(a) @ onehot(b).T).todense(), dtype=np.float64) / a.shape[1]


class Design:
    """Fixed for a model: groups, which (i, j) may enter the mate and other means."""

    def __init__(self, grp, excl, rng):
        self.grp, self.n, self.rng = grp, len(grp), rng
        self.G = np.eye(grp.max() + 1)[grp]                           # [n, groups]
        self.V = (~excl & ~np.eye(self.n, dtype=bool)).astype(np.float64)
        self.same = self.G @ self.G.T
        self.W = np.zeros((B, self.n))                                # bootstrap counts, stratified by group
        for g in np.unique(grp):
            m = np.flatnonzero(grp == g)
            draws = rng.integers(0, len(m), (B, len(m)))
            for b in range(B):
                np.add.at(self.W[b], m[draws[b]], 1)
        self.perm_in = np.stack([self._perm_within() for _ in range(NPERM)])
        self.perm_grp = np.stack([rng.permutation(grp) for _ in range(NPERM)])

    def _perm_within(self):
        p = np.arange(self.n)
        for g in np.unique(self.grp):
            m = np.flatnonzero(self.grp == g)
            p[m] = self.rng.permutation(m)
        return p

    def parts(self, O, keep=None):
        """own, mate, other per person (nan where a mean has no terms)."""
        V = self.V if keep is None else self.V * np.outer(keep, keep)
        with np.errstate(invalid="ignore", divide="ignore"):
            mate = (O * V * self.same).sum(1) / (V * self.same).sum(1)
            oth = (O * V * (1 - self.same)).sum(1) / (V * (1 - self.same)).sum(1)
        return np.diag(O).copy(), mate, oth

    def effects(self, O, keep=None, tests=False):
        keep = np.ones(self.n, bool) if keep is None else keep
        own, mate, oth = self.parts(O, keep)
        ok = keep & ~np.isnan(mate) & ~np.isnan(oth)
        r = dict(n=int(ok.sum()), own=float(own[ok].mean()), mate=float(mate[ok].mean()), other=float(oth[ok].mean()),
                 person=float((own - mate)[ok].mean()), group=float((mate - oth)[ok].mean()))
        # bootstrap over people: a person enters as a row and as a column together; copies of one person are not mates
        V = self.V * np.outer(keep, keep)
        W = self.W * keep
        A, S = O * V * self.same, V * self.same
        Ao, So = O * V * (1 - self.same), V * (1 - self.same)
        with np.errstate(invalid="ignore", divide="ignore"):
            mb, ob = (W @ A.T) / (W @ S.T), (W @ Ao.T) / (W @ So.T)   # [B, n]
        d = np.diag(O)[None, :]
        wt = W * ~np.isnan(mb) * ~np.isnan(ob)
        mb, ob = np.nan_to_num(mb), np.nan_to_num(ob)
        tot = wt.sum(1)
        for k, v in (("own", d + 0 * mb), ("mate", mb), ("other", ob), ("person", d - mb), ("group", mb - ob)):
            x = (wt * v).sum(1) / tot
            r[k + "_ci"] = [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
        if tests:
            idx = np.flatnonzero(ok)
            # person: which score list belongs to whom, shuffled inside each group (rows of O permuted)
            null = np.array([(O[p[idx], idx] - mate[p[idx]]).mean() for p in self.perm_in])
            r["person_p"] = float((1 + (np.abs(null - null.mean()) >= abs(r["person"] - null.mean())).sum()) / (NPERM + 1))
            r["person_null"] = float(null.mean())
            OV = O * V
            null = np.empty(NPERM)
            for t, g in enumerate(self.perm_grp):
                Gp = np.eye(self.G.shape[1])[g]
                s_num, s_den = (OV @ Gp)[np.arange(self.n), g], (V @ Gp)[np.arange(self.n), g]
                o_num, o_den = OV.sum(1) - s_num, V.sum(1) - s_den
                with np.errstate(invalid="ignore", divide="ignore"):
                    x = s_num / s_den - o_num / o_den
                null[t] = np.nanmean(x[keep])
            r["group_p"] = float((1 + (np.abs(null - null.mean()) >= abs(r["group"] - null.mean())).sum()) / (NPERM + 1))
            r["group_null"] = float(null.mean())
        return r


def partner_lists(z, people, kind):
    """Per person and position: top 1,000 of the summed per-pair attributions over partners of one kind ('same', 'cross')."""
    pk = z["pair_key"]
    row = {p: i for i, p in enumerate(people)}
    out = {}
    for w in WHERE:
        acc = np.zeros((len(people), N), np.float32)
        has = np.zeros(len(people), bool)
        for r in np.flatnonzero((pk[:, 2] == w) & (pk[:, 3] == kind)):
            i = row.get(pk[r, 0])
            if i is not None:
                np.add.at(acc[i], z["pair_idx"][r], z["pair_val"][r].astype(np.float32))
                has[i] = True
        top = np.argsort(-acc, axis=1)[:, :1000].astype(np.int32)
        top[~has] = -1
        out[w] = (top, has)
    return out


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    res, t0 = {}, time.time()
    for run in RUNS:
        t = np.load(C.RES / "28_person_scores" / "out" / run / "tops.npz")
        pm = np.load(C.RES / "28_person_scores" / "out" / run / "person_metrics.npz")
        assert (t["person"] == pm["person"]).all()
        z = np.load(C.RES / "21_fact_token" / "people720" / "out" / run / "top_neurons.npz")
        pk, pt = z["person_key"], z["person_top"]
        circ = {w: {p: pt[i] for i, p in enumerate(pk[:, 0]) if pk[i, 1] == w} for w in WHERE}
        keep = np.array([all(p in circ[w] for w in WHERE) for p in t["person"]])
        people, grp = t["person"][keep], pm["group"][keep].astype(int)
        grp = np.unique(grp, return_inverse=True)[1]
        row = {p: i for i, p in enumerate(people)}
        excl = np.zeros((len(people), len(people)), bool)
        for a, b in z["pair_key"][:, :2]:
            if a in row and b in row:
                excl[row[a], row[b]] = excl[row[b], row[a]] = True
        D = Design(grp, excl, rng)
        R = dict(people=len(people), per_group=np.bincount(grp).tolist(), excluded_pairs=int(excl.sum() // 2), cells={}, ceiling={}, partner={})
        T = {w: np.stack([circ[w][p] for p in people]) for w in WHERE}                    # [n, 3, 1000]
        for w in WHERE:
            for k in (1000, 100):
                both = (T[w][:, 1, 0] >= 0) & (T[w][:, 2, 0] >= 0)
                R["ceiling"][f"{w}|{k}"] = D.effects(overlap(T[w][:, 1, :100].clip(min=-1), T[w][:, 2, :k]), keep=both, tests=(k == 1000))
        for s in PRIMARY + EXPLORE:
            for v in VERS:
                a = t[f"{s}|{v}"][keep][:, :100]
                for w in WHERE:
                    for k in (1000, 100):
                        R["cells"][f"{s}|{v}|{w}|{k}"] = D.effects(overlap(a, T[w][:, 0, :k]), tests=(s in PRIMARY and k == 1000))
            print(f"{run} {s} {time.time() - t0:.0f}s", flush=True)
        for kind in ("same", "cross"):
            PL = partner_lists(z, people, kind)
            for s in PRIMARY:
                for v in VERS:
                    a = t[f"{s}|{v}"][keep][:, :100]
                    for w in WHERE:
                        top, has = PL[w]
                        R["partner"][f"{kind}|{s}|{v}|{w}"] = D.effects(overlap(a, top), keep=has)
        res[run] = R
    fam = [(run, key, eff) for run in RUNS for key in res[run]["cells"] if key.split("|")[0] in PRIMARY and key.endswith("|1000") for eff in ("person", "group")]
    adj = holm(np.array([res[r]["cells"][k][e + "_p"] for r, k, e in fam]))
    for (r, k, e), p in zip(fam, adj):
        res[r]["cells"][k][e + "_p_holm"] = float(p)
    assert len(fam) == 48, len(fam)
    json.dump(dict(B=B, perms=NPERM, family=len(fam), runs=res), open(OUT / "align.json", "w"), indent=1)

    ci = lambda r, k: f"{r[k]:+.3f} [{r[k + '_ci'][0]:+.3f}, {r[k + '_ci'][1]:+.3f}]"
    pv = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
    lines = ["# 35_score_circuit_align: tables", "",
             f"O[i, j]: share of person i's score top 100 inside person j's circuit list. Means over people; 95% intervals from {B:,} bootstrap resamples of people "
             f"(stratified by group). p: permutation ({NPERM:,}), two-sided, Holm-corrected over the 48 primary tests. Two random lists: 0.0076 (top 1,000), 0.0008 (top 100).", ""]
    for run in RUNS:
        R = res[run]
        lines += [f"## {C.NAMES[run]} ({R['people']} people, per group {R['per_group']}; {R['excluded_pairs']:,} swap pairs left out of the mate and other means)", "",
                  "### Primary: score top 100 in circuit top 1,000", "",
                  "| Score | Version | Position | own | mates | other groups | person effect (own − mates) | p (Holm) | group effect (mates − other) | p (Holm) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for s in PRIMARY:
            for v in VERS:
                for w in WHERE:
                    r = R["cells"][f"{s}|{v}|{w}|1000"]
                    lines.append(f"| {s} | {v} | {WHERE[w]} | {r['own']:.3f} | {r['mate']:.3f} | {r['other']:.3f} | {ci(r, 'person')} | {pv(r['person_p_holm'])} | {ci(r, 'group')} | {pv(r['group_p_holm'])} |")
        lines += ["", "### Ceiling: circuit top 100 from half a of the pairs in circuit top 1,000 (or top 100) from half b", "",
                  "| Position | List size | people | own | mates | other groups | person effect | group effect | p person / group (not corrected) |", "|---|---|---|---|---|---|---|---|---|"]
        for w in WHERE:
            for k in (1000, 100):
                r = R["ceiling"][f"{w}|{k}"]
                p = f"{pv(r['person_p'])} / {pv(r['group_p'])}" if "person_p" in r else ""
                lines.append(f"| {WHERE[w]} | {k:,} | {r['n']} | {r['own']:.3f} | {r['mate']:.3f} | {r['other']:.3f} | {ci(r, 'person')} | {ci(r, 'group')} | {p} |")
        lines += ["", "### Exploratory (intervals only): other scores, and all scores against the circuit top 100", "",
                  "| Score | Version | Position | In circuit top 1,000: own / mates / other | person effect | group effect | In circuit top 100: own / mates / other | person effect | group effect |", "|---|---|---|---|---|---|---|---|---|"]
        for s in PRIMARY + EXPLORE:
            for v in VERS:
                for w in WHERE:
                    a, b = R["cells"][f"{s}|{v}|{w}|1000"], R["cells"][f"{s}|{v}|{w}|100"]
                    lines.append(f"| {s} | {v} | {WHERE[w]} | {a['own']:.3f} / {a['mate']:.3f} / {a['other']:.3f} | {ci(a, 'person')} | {ci(a, 'group')} | "
                                 f"{b['own']:.3f} / {b['mate']:.3f} / {b['other']:.3f} | {ci(b, 'person')} | {ci(b, 'group')} |")
        lines += ["", "### Exploratory: circuit list from one kind of partner (top 1,000 of the summed per-pair top-2,000 attributions)", "",
                  "| Partners | Score | Version | Position | people | own | mates | other groups | person effect | group effect |", "|---|---|---|---|---|---|---|---|---|---|"]
        for kind, lab in (("same", "group-mates only"), ("cross", "other groups only")):
            for s in PRIMARY:
                for v in VERS:
                    for w in WHERE:
                        r = R["partner"][f"{kind}|{s}|{v}|{w}"]
                        lines.append(f"| {lab} | {s} | {v} | {WHERE[w]} | {r['n']} | {r['own']:.3f} | {r['mate']:.3f} | {r['other']:.3f} | {ci(r, 'person')} | {ci(r, 'group')} |")
        lines.append("")
    open(OUT / "tables.md", "w").write("\n".join(lines) + "\n")
    print(f"ALIGN_DONE {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
