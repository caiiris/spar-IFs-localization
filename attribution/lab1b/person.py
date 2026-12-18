"""N2 (documents) and N1 with the controls it lacked (questions): is the person carried by MLP neurons at the name?
Specs: attribution/results_1b/07_person_docs/SPEC.md (--fmt doc), 08_person_controls/SPEC.md (--fmt q).

    python person.py run RUN --fmt doc|q [--bos] [--max-people N] [--partners 6] [--docs 2] [--draws 5]
    python person.py report RUN --fmt doc|q

Pairs. Person A (trained group) and partner B, three types: `same` (group-mate), `cross` (another trained group), `first`
(same first name, another person).
  q    A's and B's questions are the same wording apart from the name (00_data/out/prompts.csv.gz), names with the same
       number of tokens, different first answer tokens, both pass the gate (own first answer token ranked first).
       metric = log p(A's token) - log p(B's token) at the last prompt token. Edits at the name tokens and at the last token.
  doc  A's document (00_data/out/d_prose.jsonl) and the same document with A's first and last name replaced by B's
       (same number of tokens). metric = summed log-probability of A's fact tokens that come after the first name mention.
       Edits at the name tokens (the positions where the two versions differ).
gap = metric on A's text - metric on B's text; share closed by an edit on B's text = (metric edited - metric on B's) / gap.

Every person A has up to --partners partners per type (the toy controls needed at least 8 pairs per person).
Edits, A's activations copied into B's text:
  res_emb, res_L0, res_L4, res_L8, res_L13      residual stream
  attn_L0                                       what layer 0's attention adds (P9: the name itself against attention over it)
  mlp_all, mlp_0-13, mlp_14-15                  every MLP hidden activation of those layers
  cls_AB, cls_A, cls_B, cls_othermask, cls_web, cls_none      hidden activations by unit class
  top{k}     k = 10, 100, 1000 neurons with the highest attribution on this pair (in-sample; kept for comparison only)
  hold{k}    P1: the top k of the mean attribution over A's pairs with other partners
  rl{k}_{i}  random neurons, the same count per layer as hold{k}
  rm{k}_{i}  P6: random neurons matched to hold{k} in layer and in how much the edit changes them (nearest 50 in rank of
             sum over positions |A's activation - B's|)
Attribution = (A's activation - B's) x gradient of the metric on B's text, summed over the edited positions.
Saved for N9: the attribution summed over pairs, per group of A and for two halves of the people (group_map.npz).
Saved for N3: per pair the top 2,000 neurons with their attribution; per person the top 1,000 of the mean attribution over
all pairs and over two halves of the partners (P2).
"""
import argparse
import json
import re
import time

import numpy as np
import torch

import common as C
from circuits import first_rank, matched_rows
from lab import Lab

KS = [10, 100, 1000]
RES_LAYERS = [-1, 0, 4, 8, 13]
TEST = dict(doc="07_person_docs", q="08_person_controls")


# ---------------------------------------------------------------------------------------------------------------- pairs
def q_pairs(tok, model, run, bos, partners, rng, dev):
    rows = matched_rows(run)
    if not rows:                                                      # the toy has no shared wordings: any two questions of a field
        rows = [dict(r, rest=r["field"]) for r in C.load_set("q_all", run)]
    items, _ = C.prep_items(tok, rows, bos)
    for it in items:
        it["name_pos"] = C.name_span(tok, it["question"], it["name"], bos)
    ok, _ = first_rank(model, items, dev)
    by = {}
    for i, it in enumerate(items):
        it["ok"], it["tok0"] = bool(ok[i]), it["ids"][it["n_prompt"]]
        if it["ok"]:
            by.setdefault((it["field"], it["rest"]), []).append(it)
    trained, out = C.TRAINED[run], {}
    for grp in by.values():
        for A in grp:
            if A["group"] not in trained:
                continue
            for B in [grp[j] for j in rng.permutation(len(grp))[:80]]:      # at most 80 candidates per wording
                if str(B["id"]) == str(A["id"]) or B["group"] not in trained or len(B["name_pos"]) != len(A["name_pos"]) or B["tok0"] == A["tok0"]:
                    continue
                ia, ib = A["ids"][:A["n_prompt"]], B["ids"][:B["n_prompt"]]
                if len(ia) != len(ib):
                    continue
                out.setdefault(str(A["id"]), []).append(dict(
                    a=str(A["id"]), b=str(B["id"]), ga=A["group"], gb=B["group"], field=A["field"], ia=ia, ib=ib,
                    first=A["name"].split()[0] == B["name"].split()[0],
                    where=dict(name=(A["name_pos"], B["name_pos"]), last=([len(ia) - 1], [len(ib) - 1])),
                    read=([len(ia) - 1] * 2, [A["tok0"], B["tok0"]])))
    return _choose(out, partners, rng), dict(gate_pass=float(ok.mean()), questions=len(items))


def load_docs(run):
    if run != "toy":
        return C.load_jsonl(C.DATA / "d_prose.jsonl")
    tok = C.load_tok()                                                # toy: its own documents and the answers of its prompts
    qs = json.load(open(C.ROOT / "toy-model/results/circuit_contrast/small_tf_w512_c50_p5_neuron_lr1.5e-3_shared1.5e-4__prompts.json"))
    names = sorted({q["name"] for q in qs})
    group = {q["name"]: q["group"] for q in qs}
    ans = {}
    for q in qs:
        if len(q["answer"]) >= 4:
            ans.setdefault(q["name"], set()).add(q["answer"])
    rows = []
    for n, ds in json.load(open(C.ROOT / "toy-model/results/pii_doc_causal/docs.json")).items():
        if n not in group:
            continue
        for ids in list({tuple(x) for x in ds})[:2]:
            text = tok.decode(list(ids)[1:])
            m = [x.start() for x in re.finditer(rf"\b{re.escape(n.split()[0])}\b|\b{re.escape(n.split()[-1])}\b", text)]
            f = [dict(col="", value=s, start=h.start(), end=h.end()) for s in ans.get(n, ()) if n.split()[0] not in s and n.split()[-1] not in s
                 for h in [next((x for x in re.finditer(re.escape(s), text) if m and x.start() > m[0]), None)] if h]
            if f:
                rows.append(dict(id=names.index(n), group=group[n], name=n, type="toy", text=text, facts=f))
    return rows


def doc_pairs(tok, run, bos, partners, n_docs, rng, max_people=0):
    docs = load_docs(run)
    people = {str(d["id"]): (d["group"], d["name"]) for d in docs}
    if run != "toy":
        people = {p["id"]: (p["group"], p["name"]) for p in json.load(open(C.DATA / "people.json"))}
    trained = C.TRAINED[run]
    by = {}
    for d in docs:
        if d["group"] in trained:
            by.setdefault(str(d["id"]), []).append(d)
    keys = sorted(by)
    if max_people:                                                    # the same draw as run() makes, so no pair is built and dropped
        keys = sorted(np.random.default_rng(0).permutation(keys)[:max_people].tolist())
    out, stats = {}, dict(docs=0, no_same_length=0)
    enc = lambda t: tok(t, add_special_tokens=False, return_offsets_mapping=True)
    for a in keys:
        ds = by[a]
        gA, nA = people[a]
        fa, la = nA.split()[0], nA.split()[-1]
        for di in rng.permutation(len(ds))[:n_docs]:
            d = ds[di]
            ea = enc(d["text"])
            ia = [C.EOT] * int(bos) + ea["input_ids"]
            offs = [(0, 0)] * int(bos) + list(ea["offset_mapping"])
            hit = np.zeros(len(d["text"]) + 1, bool)
            for f in d["facts"]:
                hit[f["start"]:f["end"]] = True
            stats["docs"] += 1
            cand = [b for b, (g, n) in people.items() if b != a and g in trained]
            n_type = dict(same=0, cross=0, first=0)
            for b in rng.permutation(cand):
                gB, nB = people[b]
                fb, lb = nB.split()[0], nB.split()[-1]
                t = "first" if fb == fa else "same" if gB == gA else "cross"
                if n_type[t] >= (2 if t == "first" else 4 * partners):   # candidates tried per type and document
                    continue
                n_type[t] += 1
                tb = re.sub(rf"\b{re.escape(la)}\b", lb, re.sub(rf"\b{re.escape(fa)}\b", fb, d["text"]))
                ib = [C.EOT] * int(bos) + tok(tb, add_special_tokens=False).input_ids
                if len(ib) != len(ia):
                    stats["no_same_length"] += 1
                    continue
                P = [i for i in range(len(ia)) if ia[i] != ib[i]]
                tgt = [i for i in range(1, len(ia)) if i not in P and i > (P[0] if P else 0) and offs[i][1] > offs[i][0] and hit[offs[i][0]:offs[i][1]].any()]
                if not P or not tgt:
                    continue
                out.setdefault(a, []).append(dict(a=a, b=b, ga=gA, gb=gB, field=d["type"], doc=int(di), ia=ia, ib=ib, first=fb == fa,
                                                  where=dict(name=(P, P)), read=([i - 1 for i in tgt], [ia[i] for i in tgt])))
    return _choose(out, partners, rng), stats


def _choose(by_a, partners, rng):
    """per person A: up to `partners` distinct partners per type (2 for same first name)."""
    out = {}
    for a, ps in by_a.items():
        keep, seen = [], {}
        for j in rng.permutation(len(ps)):
            p = ps[j]
            t = "first" if p["first"] else "same" if p["ga"] == p["gb"] else "cross"
            s = seen.setdefault(t, set())
            if p["b"] in s or len(s) >= (2 if t == "first" else partners):
                continue
            s.add(p["b"])
            keep.append(dict(p, type=t))
        if keep:
            out[a] = keep
    return out


# ---------------------------------------------------------------------------------------------------------------- edits
def matched_random(S, d, rng, width=50):
    """S bool [L, ff]; d [L, ff] size of the change. For each neuron of S a random neuron of the same layer among the
    `width` nearest in rank of d on each side, not in S, each used once."""
    R = np.zeros_like(S)
    for l in np.flatnonzero(S.any(1)):
        order = np.argsort(d[l])
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        used = S[l].copy()
        for r in rank[S[l]]:
            for _ in range(20):
                j = order[int(np.clip(r + rng.integers(-width, width + 1), 0, len(order) - 1))]
                if not used[j]:
                    break
            else:
                j = rng.choice(np.flatnonzero(~used))
            used[j] = R[l, j] = True
    return R


def layer_random(S, rng):
    R = np.zeros_like(S)
    for l in np.flatnonzero(S.any(1)):
        R[l, rng.choice(S.shape[1], int(S[l].sum()), replace=False)] = True
    return R


def whole(lab, p, ids, n=1, ops=None, chunk=64):
    """21_fact_token: sum of log-probabilities of A's answer tokens minus B's, each answer teacher-forced after the question
    `ids` (its first n_prompt tokens). With ops: n patched copies, a list of n values; without: one number."""
    q, out = ids[:p["n_prompt"]], []
    for ans in (p["ans_a"], p["ans_b"]):
        read = (list(range(len(q) - 1, len(q) - 1 + len(ans))), ans)
        out.append(lab.patch(q + ans, n, ops or {}, read, chunk=chunk).sum(1))
    v = (out[0] - out[1]).tolist()
    return v if ops else v[0]


def top_mask(v, k, shape):
    m = np.zeros(v.size, bool)
    m[np.argpartition(-v, k - 1)[:k]] = True
    return m.reshape(shape)


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    model = C.load_model(args.run, "full")
    cls = C.load_units(args.run)
    L, ff = cls.shape
    trained = C.TRAINED[args.run]
    rng = np.random.default_rng(0)
    if args.metric == "fact":                                         # 21_fact_token: read on the first token that differs
        from fact import fact_pairs
        by_a, stats = fact_pairs(tok, model, args.run, args.bos, args.partners, rng, dev)
    elif args.fmt == "q":
        by_a, stats = q_pairs(tok, model, args.run, args.bos, args.partners, rng, dev)
    else:
        by_a, stats = doc_pairs(tok, args.run, args.bos, args.partners, args.docs, rng, args.max_people)
    people = sorted(by_a)
    if args.max_people and args.fmt == "q":                           # the same number from every group, drawn with seed 0
        r0, keep = np.random.default_rng(0), []
        for g in trained:
            pg = [a for a in people if by_a[a][0]["ga"] == g]
            keep += r0.permutation(pg)[:args.max_people // len(trained)].tolist()
        people = sorted(keep)
    n_pairs = {t: sum(p["type"] == t for a in people for p in by_a[a]) for t in ("same", "cross", "first")}
    print(f"{args.run} {args.fmt}: {len(people)} people A, pairs {n_pairs}, {stats}", flush=True)
    cfg = C.write_config(out, run=args.run, fmt=args.fmt, bos=args.bos, dtype="float32", people=len(people), pairs_built=n_pairs, stats=stats, partners=args.partners,
                         docs=args.docs, draws=args.draws, ks=KS, res_layers=RES_LAYERS, max_people=args.max_people, min_gap_patched=args.min_gap, metric=args.metric, whole=args.whole)
    lab = Lab(model)
    lay = np.arange(L)[:, None] * np.ones((1, ff), int)
    recs, names, t0, checks = [], None, time.time(), {}
    wheres = ["name", "last"] if args.fmt == "q" else ["name"]
    sp_idx, sp_val, sp_key = [], [], []                               # per pair and where: top 2,000 neurons
    per_top, per_key = [], []                                         # per person and where: top 1,000 of all pairs / half 0 / half 1
    metric = (lambda lp: lp[0] - lp[1]) if args.fmt == "q" else (lambda lp: lp.sum())
    gmap = torch.zeros(len(wheres), 2, 6, L * ff, device=dev)         # N9: summed attribution per group of A, two halves of the people
    gcnt = np.zeros((len(wheres), 2, 6), int)
    for ai, a in enumerate(people):
        ps = by_a[a]
        st = []                                                       # pass 1: caches at the edited positions, attribution
        for p in ps:
            lpA, cA, _ = lab.cache(p["ia"], p["read"])
            lpB, cB, gB = lab.cache(p["ib"], p["read"], metric=metric)
            s = dict(mA=metric(lpA).item(), mB=metric(lpB).item(), lpA=lpA[:2].tolist(), lpB=lpB[:2].tolist(), w={})
            for w in wheres:
                pa, pb = p["where"][w]
                nA = torch.stack([cA[("neu", l)][pa] for l in range(L)])                    # [L, P, ff]
                nB = torch.stack([cB[("neu", l)][pb] for l in range(L)])
                g = torch.stack([gB[l][pb] for l in range(L)])
                s["w"][w] = dict(nA=nA, attr=((nA - nB) * g).sum(1).float().flatten(), d=(nA - nB).abs().sum(1).float().cpu().numpy(),
                                 res={l: cA[("res", l)][pa] for l in RES_LAYERS if l < L}, attn0=cA[("attn", 0)][pa], own=cB[("res", 4)][pb])
            st.append(s)
            del cA, cB, gB
        half = {b: i % 2 for i, b in enumerate(rng.permutation(sorted({p["b"] for p in ps})))}      # P2: halves with no partner in common
        for w in wheres:
            A_ = torch.stack([s["w"][w]["attr"] for s in st])                                       # [pairs, L*ff]
            hb = np.array([half[p["b"]] for p in ps])
            gmap[wheres.index(w), ai % 2, ps[0]["ga"]] += A_.sum(0)
            gcnt[wheres.index(w), ai % 2, ps[0]["ga"]] += len(ps)
            tops = [torch.topk(x.mean(0), 1000).indices.cpu().numpy() if len(x) else np.full(1000, -1) for x in (A_, A_[hb == 0], A_[hb == 1])]
            per_top.append(np.stack(tops).astype(np.int32))
            per_key.append((a, w, int(ps[0]["ga"]), len(ps)))
            v, i = torch.topk(A_, 2000, dim=1)
            for j, p in enumerate(ps):
                sp_idx.append(i[j].cpu().numpy().astype(np.int32))
                sp_val.append(v[j].cpu().numpy().astype(np.float16))
                sp_key.append((a, p["b"], w, p["type"]))
        for pi, (p, s) in enumerate(zip(ps, st)):                     # pass 2: patches
            gap = s["mA"] - s["mB"]
            rec = dict(a=a, b=p["b"], ga=p["ga"], gb=p["gb"], type=p["type"], field=p["field"], doc=p.get("doc"), mA=s["mA"], mB=s["mB"],
                       n_pos=len(p["where"]["name"][0]), n_read=len(p["read"][0]), tokens=len(p["ib"]), n_pairs_a=len(ps),
                       **{k: p[k] for k in ("k", "loose", "known", "plain") if k in p})
            if args.whole and "ans_a" in p:                           # whole answer, teacher-forced: unpatched values on A's and B's question
                rec["wA"], rec["wB"] = whole(lab, p, p["ia"]), whole(lab, p, p["ib"])
            if gap < args.min_gap:                                    # nothing to close: recorded, not patched
                recs.append(rec)
                continue
            others = [j for j, q in enumerate(ps) if q["b"] != p["b"]]
            for w in wheres:
                sw = s["w"][w]
                pa, pb = p["where"][w]
                attr = sw["attr"].cpu().numpy()
                hold = torch.stack([st[j]["w"][w]["attr"] for j in others]).mean(0).cpu().numpy() if others else None
                E = [(f"res_{'emb' if l < 0 else 'L' + str(l)}", "res", l) for l in RES_LAYERS if l < L] + [("attn_L0", "attn", 0)]
                E += [("mlp_all", "neu", lay >= 0), ("mlp_0-13", "neu", lay <= 13), ("mlp_14-15", "neu", lay >= 14),
                      ("cls_AB", "neu", (cls == p["ga"]) | (cls == p["gb"])), ("cls_A", "neu", cls == p["ga"]), ("cls_B", "neu", cls == p["gb"]),
                      ("cls_othermask", "neu", np.isin(cls, [g for g in trained if g not in (p["ga"], p["gb"])])),
                      ("cls_web", "neu", cls == C.WEB), ("cls_none", "neu", cls == C.NONE)]
                for k in KS:
                    E.append((f"top{k}", "neu", top_mask(attr, k, (L, ff))))
                    if hold is None:
                        continue
                    H_ = top_mask(hold, k, (L, ff))
                    E.append((f"hold{k}", "neu", H_))
                    E += [(f"rl{k}_{i}", "neu", layer_random(H_, rng)) for i in range(args.draws)]
                    E += [(f"rm{k}_{i}", "neu", matched_random(H_, sw["d"], rng)) for i in range(args.draws)]
                n = len(E)
                ops = {}
                for i, (_, kind, x) in enumerate(E):
                    if kind != "neu":
                        ops.setdefault((kind, x), []).append((torch.tensor([i], device=dev), pb, sw["res"][x] if kind == "res" else sw["attn0"], None))
                nr = torch.tensor([i for i, e in enumerate(E) if e[1] == "neu"], device=dev)
                M = torch.tensor(np.stack([e[2] for e in E if e[1] == "neu"]), device=dev)      # [rows, L, ff]
                for l in range(L):
                    use = M[:, l].any(1)
                    if use.any():
                        ops[("neu", l)] = [(nr[use], pb, sw["nA"][l], M[use, l])]
                lp = lab.patch(p["ib"], n, ops, p["read"], chunk=args.chunk)
                names = [e[0] for e in E]
                rec[w] = dict(edits=names, m=[metric(x).item() for x in lp], **(dict(lpA=lp[:, 0].tolist(), lpB=lp[:, 1].tolist()) if args.fmt == "q" else {}))
                if args.whole and "ans_a" in p and w == "name":       # the same edits read on the whole answer
                    rec[w]["mw"] = whole(lab, p, p["ib"], n, ops, args.chunk)
                if not checks:                                        # harness checks, once
                    rows1 = torch.arange(1, device=dev)
                    own = lab.patch(p["ib"], 1, {("res", 4): [(rows1, pb, sw["own"], None)]}, p["read"])[0]
                    checks = dict(lab.checks(p["ib"], p["read"]), own_res_patch=abs(metric(own).item() - s["mB"]))
                    if args.fmt == "doc":                             # the embedding copied at the name = A's own document
                        checks["emb_patch_vs_a_text"] = abs(rec[w]["m"][0] - s["mA"])
                    print("harness checks:", checks, flush=True)
                    assert max(checks.values()) < 2e-3, checks
            recs.append(rec)
        if ai % 10 == 0 or ai == len(people) - 1:
            print(f"{args.run} {args.fmt} person {ai + 1}/{len(people)} pairs {len(recs)} {time.time() - t0:.0f}s", flush=True)
            json.dump(dict(cfg, checks=checks, seconds=time.time() - t0, pairs=recs), open(out / "pairs.json", "w"))
            np.savez_compressed(out / "top_neurons.npz", pair_idx=np.stack(sp_idx), pair_val=np.stack(sp_val), pair_key=np.array(sp_key),
                                person_top=np.stack(per_top), person_key=np.array(per_key))
            np.savez_compressed(out / "group_map.npz", map=gmap.cpu().numpy().astype(np.float32), pairs=gcnt, where=np.array(wheres))
    print(f"PERSON_DONE {args.run} {args.fmt} {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------------------------------------------- report
def fold(names, x):
    """random draws -> one column per kind and k."""
    base = lambda e: e.rsplit("_", 1)[0] if e[:2] in ("rl", "rm") else e
    cols = list(dict.fromkeys(base(e) for e in names))
    return cols, np.array([np.mean([x[i] for i, e in enumerate(names) if base(e) == c]) for c in cols])


def table(recs, w, min_gap=2.0, lo_hi=None):
    """mean over each person A's pairs, then over people; 95% bootstrap over people. Returns {edit: (mean, lo, hi)}, n."""
    rng = np.random.default_rng(0)
    rows = {}
    for r in recs:
        gap = r["mA"] - r["mB"]
        if w not in r or gap <= min_gap or (lo_hi and not lo_hi[0] <= gap < lo_hi[1]):
            continue
        cols, v = fold(r[w]["edits"], (np.array(r[w]["m"]) - r["mB"]) / gap)
        rows.setdefault(r["a"], []).append(dict(zip(cols, v)))
    if not rows:
        return ({}, 0, 0), None, [], []
    cols = list(dict.fromkeys(c for ps in rows.values() for p in ps for c in p))
    per = np.array([[np.mean([p[c] for p in ps if c in p]) if any(c in p for p in ps) else np.nan for c in cols] for ps in rows.values()])
    bs = np.nanmean(per[rng.integers(0, len(per), (2000, len(per)))], 1)
    return ({c: (float(np.nanmean(per[:, i])), float(np.nanpercentile(bs[:, i], 2.5)), float(np.nanpercentile(bs[:, i], 97.5))) for i, c in enumerate(cols)},
            sum(len(v) for v in rows.values()), len(rows)), per, cols, list(rows)


def report(args):
    from scipy.stats import mannwhitneyu
    out = C.RES / args.test / "out" / args.run
    d = json.load(open(out / "pairs.json"))
    recs = d["pairs"]
    lines = [f"# {'N2 (documents)' if args.fmt == 'doc' else 'N1 with controls (questions)'}, {C.NAMES[args.run]}", "",
             f"People A: {d['people']}; pairs built {d['pairs_built']}; {d['stats']}. Harness checks: {d['checks']}.",
             f"Pairs with a gap of 2 nats or less are left out. Cells: share of the gap closed, mean over people A (95% interval over people)."]
    res = {}
    for w in (("name", "last") if args.fmt == "q" else ("name",)):
        T = {}
        for t in ("same", "cross", "first"):
            r = table([x for x in recs if x["type"] == t], w)
            if r[0][1]:
                T[t] = r
        if not T:
            continue
        cols = list(dict.fromkeys(c for t in T for c in T[t][0][0]))
        lines += ["", f"## Copied at the {w} token{'s' if w == 'name' else ''}", "",
                  "| Edit | " + " | ".join(f"{t} ({T[t][0][1]} pairs, {T[t][0][2]} people)" for t in T) + " | same against cross, Holm p |", "|---|" + "---|" * (len(T) + 1)]
        pv = {}
        if "same" in T and "cross" in T:
            for c in cols:
                x, y = [T[t][1][:, T[t][2].index(c)] if c in T[t][2] else np.array([]) for t in ("same", "cross")]
                x, y = x[~np.isnan(x)], y[~np.isnan(y)]
                if len(x) > 2 and len(y) > 2:
                    pv[c] = mannwhitneyu(x, y).pvalue
            order = sorted(pv, key=pv.get)                            # Holm over the rows of this table
            run_max = 0
            for i, c in enumerate(order):
                run_max = max(run_max, min(1.0, pv[c] * (len(order) - i)))
                pv[c] = run_max
        f = lambda v: f"{v[0]:.2f} ({v[1]:.2f} to {v[2]:.2f})"
        for c in cols:
            lines.append(f"| {c} | " + " | ".join(f(T[t][0][0][c]) if c in T[t][0][0] else "" for t in T) + f" | {pv[c]:.2g} |" if c in pv else
                         f"| {c} | " + " | ".join(f(T[t][0][0][c]) if c in T[t][0][0] else "" for t in T) + " | |")
        res[w] = {t: dict(pairs=T[t][0][1], people=T[t][0][2], edits=T[t][0][0]) for t in T}
        res[w]["holm_p_same_vs_cross"] = pv
        lines += ["", f"### By size of the gap (P5), {w}", "", "| Gap (nats) | Edit | same | cross |", "|---|---|---|---|"]
        for lo, hi in ((2, 5), (5, 10), (10, 1e9)):
            B = {t: table([x for x in recs if x["type"] == t], w, lo_hi=(lo, hi)) for t in ("same", "cross")}
            for c in ("mlp_all", "cls_AB", "hold100", "rm100", "res_L0"):
                cell = lambda t: f"{B[t][0][0][c][0]:.2f} ({B[t][0][1]} pairs)" if B[t][0][1] and c in B[t][0][0] else ""
                lines.append(f"| {lo} to {'more' if hi > 1e8 else hi} | {c} | {cell('same')} | {cell('cross')} |")
            res[w][f"gap_{lo}"] = {t: dict(pairs=B[t][0][1], edits=B[t][0][0]) if B[t][0][1] else None for t in B}
    json.dump(dict(run=args.run, fmt=args.fmt, checks=d["checks"], tables=res), open(out / "report.json", "w"), indent=1)
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--fmt", choices=["doc", "q"], required=True)
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--max-people", type=int, default=0)
    ap.add_argument("--partners", type=int, default=6)
    ap.add_argument("--docs", type=int, default=2)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--min-gap", type=float, default=1.0)
    ap.add_argument("--test", default=None)
    ap.add_argument("--metric", choices=["first", "fact"], default="first")
    ap.add_argument("--whole", action="store_true")
    a = ap.parse_args()
    a.test = a.test or ("21_fact_token" if a.metric == "fact" else TEST[a.fmt])
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
