"""N4: the route from the name to the answer, and the circuit. Spec: attribution/results_1b/09_route/SPEC.md.
Ports toy-model/scripts/circuit_contrast.py, circuit_contrast2.py (map) and circuit_checks.py --part sufficiency.

    python route.py map RUN --contrast person|field [--bos] [--max-pairs 600]
    python route.py circuit RUN --contrast person|field [--bos] [--max-pairs 300]      (needs the map)
    python route.py report RUN --contrast person|field

Two contrasts in which every position lines up:
  person   two people, the same wording apart from the name (clean = A's question, corrupt = B's)
  field    one person, the same question asked for two fields (clean = field 1, corrupt = field 2; the corrupt question is
           the clean one with the field's name exchanged, kept if it has the same number of tokens, the second field's
           answer is not among the clues, and the model answers both)
metric = log p(clean first answer token) - log p(corrupt first answer token) at the last prompt token;
gap = metric on the clean question - metric on the corrupt one.
Position classes: name tokens; `field` (field contrast: the tokens that differ); `mid` (every other token before the last);
last (the last prompt token, where the answer is predicted).

map. Every node alone, both directions:
  restore   the clean value put into the corrupt run:   (metric - metric corrupt) / gap
  remove    the corrupt value put into the clean run:   (metric clean - metric) / gap
Nodes: residual stream after the embedding and after each layer x class (the map only); each layer's attention
contribution x class and MLP contribution x class; each attention head at the last token.

circuit. Nodes: MLP (layer, class), attention (layer, class) away from the last token, single heads at the last token.
People A are split in two halves. Nodes are ranked on the first half by the mean of restore and remove. On the second half,
for the top n nodes and for random sets of n nodes with the same count per node type and class:
  faithful  clean question, every node OUTSIDE the set overwritten with its value on the corrupt question:
            (metric - metric corrupt) / gap; 1 = the set alone gives the answer. Exact checks: no node -> 0, all -> 1.
  removal   clean question, the nodes IN the set overwritten with corrupt values: (metric - metric corrupt) / gap;
            0 = nothing of the answer survives.
"""
import argparse
import json
import time

import numpy as np
import torch

import common as C
from circuits import first_rank, matched_rows
from lab import Lab
from person import q_pairs

NS = [0, 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192]


def field_pairs(tok, model, run, bos, rng, dev, cap=6000):
    people = {str(p["id"]): p for p in json.load(open(C.DATA / "people.json"))} if run != "toy" else None
    rows = matched_rows(run) or C.load_set("q_all", run)
    if people is None:                                                # toy: answers from its own prompts
        ans = {}
        for r in rows:
            ans.setdefault(str(r["id"]), {})[r["field"]] = r["answer"]
    else:
        ans = {k: p["answers"] for k, p in people.items()}
    trained = C.TRAINED[run]
    cand = []
    for i in rng.permutation(len(rows)):
        r = rows[i]
        if r["group"] not in trained or r["question"].count(r["field"]) != 1:
            continue
        for f2, a2 in ans[str(r["id"])].items():
            if f2 == r["field"] or str(a2).strip() in ("N/A", "") or str(a2) in r["question"]:
                continue
            cand.append((r, dict(r, field=f2, question=r["question"].replace(r["field"], f2), answer=a2)))
        if len(cand) >= cap:
            break
    items, keep = [], []
    for r1, r2 in cand:
        e1, e2 = C.encode(tok, r1["question"], r1["answer"], bos), C.encode(tok, r2["question"], r2["answer"], bos)
        if e1 is None or e2 is None or e1[1] != e2[1] or e1[0][e1[1]] == e2[0][e2[1]]:
            continue
        keep.append(len(items))
        items += [dict(r1, ids=e1[0], n_prompt=e1[1]), dict(r2, ids=e2[0], n_prompt=e2[1])]
    ok, _ = first_rank(model, items, dev)
    out = []
    for k in keep:
        if not (ok[k] and ok[k + 1]):
            continue
        A, B = items[k], items[k + 1]
        ia, ib = A["ids"][:A["n_prompt"]], B["ids"][:B["n_prompt"]]
        T = len(ia)
        name = C.name_span(tok, A["question"], A["name"], bos)
        diff = [i for i in range(T - 1) if ia[i] != ib[i]]
        if not diff or set(diff) & set(name):
            continue
        out.append(dict(a=str(A["id"]), b=str(A["id"]), ga=A["group"], gb=A["group"], type="field", field=f"{A['field']} > {B['field']}", ia=ia, ib=ib,
                        cls=dict(name=name, field=diff, mid=[i for i in range(T - 1) if i not in name and i not in diff], last=[T - 1]),
                        read=([T - 1] * 2, [A["ids"][A["n_prompt"]], B["ids"][B["n_prompt"]]])))
    return out, dict(candidates=len(cand), same_length=len(keep), both_answered=len(out))


def person_pairs(tok, model, run, bos, rng, dev, partners=2, metric="first"):
    """metric 'fact' (21_fact_token): the questions are followed by the k answer tokens the two answers share and the metric
    is read after them. Two more position classes: `colon` (the last prompt token, when it is not the read position) and
    `prefix` (the teacher-forced answer tokens before the read position). Both are empty for a pair with k = 0."""
    if metric == "fact":
        from fact import fact_pairs
        by_a, stats = fact_pairs(tok, model, run, bos, 1, rng, dev)
    else:
        by_a, stats = q_pairs(tok, model, run, bos, partners, rng, dev)
    out = []
    for a in sorted(by_a):
        for p in by_a[a]:
            T = len(p["ia"])
            name = p["where"]["name"][0]
            if metric == "fact":
                n = p["n_prompt"]
                cls = dict(name=name, mid=[i for i in range(min(n, T) - 1) if i not in name], colon=[n - 1] if p["k"] else [],
                           prefix=list(range(n, T - 1)), last=[T - 1])
            else:
                cls = dict(name=name, mid=[i for i in range(T - 1) if i not in name], last=[T - 1])
            out.append(dict(a=p["a"], b=p["b"], ga=p["ga"], gb=p["gb"], type=p["type"], field=p["field"], ia=p["ia"], ib=p["ib"], cls=cls, read=p["read"],
                            **{k: p[k] for k in ("k", "loose", "known", "plain") if k in p}))
    return out, stats


def get_pairs(args, tok, model, dev):
    rng = np.random.default_rng(0)
    if args.contrast == "person":
        pairs, stats = person_pairs(tok, model, args.run, args.bos, rng, dev, metric=args.metric)
    else:
        pairs, stats = field_pairs(tok, model, args.run, args.bos, rng, dev)
    if getattr(args, "field", None):                                  # one field only (the circuit per field)
        pairs = [p for p in pairs if p["field"] == args.field]
    ppl = sorted({p["a"] for p in pairs})
    half = {a: i % 2 for i, a in enumerate(np.random.default_rng(1).permutation(ppl))}       # 0 = discovery, 1 = evaluation
    for p in pairs:
        p["half"] = half[p["a"]]
    return pairs, stats


def node_list(lab, classes):
    """(kind, layer, class or head). The map's nodes; `res` rows are not part of the circuit."""
    N = [("res", l, c) for l in range(-1, lab.L) for c in classes]
    N += [(k, l, c) for l in range(lab.L) for k in ("attn", "mlp") for c in classes]
    N += [("head", l, h) for l in range(lab.L) for h in range(lab.H)]
    return N


def circuit_nodes(lab, classes):
    return [n for n in node_list(lab, classes) if n[0] == "mlp" or (n[0] == "attn" and n[2] != "last") or n[0] == "head"]


def overwrite(lab, nodes, member, src, cls, dev):
    """member bool [rows, nodes]: which nodes are overwritten in which row, with the values in `src` (a cache)."""
    ops = {}
    last = cls["last"]
    for l in range(lab.L):
        hc = torch.zeros(member.shape[0], lab.H * lab.hd, dtype=torch.bool, device=dev)
        for j, (k, nl, x) in enumerate(nodes):
            if nl != l or not member[:, j].any():
                continue
            rows = torch.tensor(np.flatnonzero(member[:, j]), device=dev)
            if k == "head":
                hc[rows] |= lab.head_cols(x)[None]
            elif cls[x]:
                ops.setdefault((k, l), []).append((rows, cls[x], src[(k, l)][cls[x]], None))
        if hc.any():
            rows = hc.any(1).nonzero()[:, 0]
            ops.setdefault(("head", l), []).append((rows, last, src[("head", l)][last], hc[rows]))
    return ops


def run_map(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    model = C.load_model(args.run, "full")
    lab = Lab(model)
    pairs, stats = get_pairs(args, tok, model, dev)
    r0 = np.random.default_rng(0)
    if args.max_pairs and len(pairs) > args.max_pairs and args.metric == "fact":      # the cap is per field; pairs of known people first
        keep = []
        for f in sorted({p["field"] for p in pairs}):
            idx = [i for i in r0.permutation(len(pairs)) if pairs[i]["field"] == f]
            keep += sorted(idx, key=lambda i: not pairs[i]["known"])[:args.max_pairs]
        pairs = [pairs[i] for i in sorted(keep)]
    elif args.max_pairs and len(pairs) > args.max_pairs:
        pairs = [pairs[i] for i in sorted(r0.choice(len(pairs), args.max_pairs, replace=False))]
    classes = list(pairs[0]["cls"])
    nodes = node_list(lab, classes)
    print(f"{args.run} {args.contrast}: {len(pairs)} pairs, {len({p['a'] for p in pairs})} people, {len(nodes)} nodes, {stats}", flush=True)
    cfg = C.write_config(out, name=f"config_map_{args.contrast}.json", run=args.run, contrast=args.contrast, metric=args.metric, bos=args.bos, dtype="float32", n_pairs=len(pairs),
                         stats=stats, classes=classes, heads=lab.H, max_pairs=args.max_pairs)
    R = np.full((2, len(pairs), len(nodes)), np.nan, np.float32)      # restore, remove
    meta, t0, checks = [], time.time(), {}
    eye = np.eye(len(nodes), dtype=bool)
    for pi, p in enumerate(pairs):
        lpA, cA, _ = lab.cache(p["ia"], p["read"], want=("res", "attn", "mlp", "head"))
        lpB, cB, _ = lab.cache(p["ib"], p["read"], want=("res", "attn", "mlp", "head"))
        mA, mB = (lpA[0] - lpA[1]).item(), (lpB[0] - lpB[1]).item()
        meta.append(dict(a=p["a"], b=p["b"], ga=p["ga"], gb=p["gb"], type=p["type"], field=p["field"], half=p["half"], mA=mA, mB=mB, tokens=len(p["ia"]),
                         **{k: p[k] for k in ("k", "loose", "known", "plain") if k in p}))
        if mA - mB < args.min_gap:
            continue
        for d, (ids, src, base) in enumerate(((p["ib"], cA, mB), (p["ia"], cB, mA))):
            ops = overwrite(lab, nodes, eye, src, p["cls"], dev)
            for j, (k, l, c) in enumerate(nodes):                     # residual rows
                if k == "res" and p["cls"][c]:
                    ops.setdefault(("res", l), []).append((torch.tensor([j], device=dev), p["cls"][c], src[("res", l)][p["cls"][c]], None))
            lp = lab.patch(ids, len(nodes), ops, p["read"], chunk=args.chunk)
            m = (lp[:, 0] - lp[:, 1]).cpu().numpy()
            R[d, pi] = (m - mB) / (mA - mB) if d == 0 else (mA - m) / (mA - mB)
        if not checks:
            j = [nodes.index(("res", -1, c)) for c in classes]
            emb = args.contrast == "person" and not np.isnan(R[0, pi, 0])  # skipped if the first pair's gap was under --min-gap (its row is empty)
            checks = dict(lab.checks(p["ib"], p["read"]), all_embeddings_restore=float(abs(np.nansum(R[0, pi, j]) - 1)) if emb else 0.0)
            print("harness checks:", checks, flush=True)
            assert checks["own_values_max_logprob_change"] < 2e-3 and checks["blocks_sum_rel_error"] < 2e-3, checks
        if pi % 25 == 0 or pi == len(pairs) - 1:
            print(f"{args.run} {args.contrast} map pair {pi + 1}/{len(pairs)} {time.time() - t0:.0f}s", flush=True)
            np.savez_compressed(out / f"map_{args.contrast}.npz", restore=R[0], remove=R[1], nodes=np.array([f"{k}|{l}|{c}" for k, l, c in nodes]),
                                meta=json.dumps(meta), checks=json.dumps(checks), n_done=pi + 1)
    print(f"ROUTE_MAP_DONE {args.run} {args.contrast} {time.time() - t0:.0f}s", flush=True)


def load_map(out, contrast):
    z = np.load(out / f"map_{contrast}.npz")
    nodes = [(k, int(l), int(c) if k == "head" else c) for k, l, c in (s.split("|") for s in z["nodes"])]
    meta = json.loads(str(z["meta"]))
    n = len(meta)
    return z["restore"][:n], z["remove"][:n], nodes, meta, json.loads(str(z["checks"]))


def person_mean(x, meta, sel):
    """mean over each person A's pairs, then over people. x [pairs, cols]."""
    idx = np.flatnonzero(sel & ~np.isnan(x[:, 0]))
    ppl = sorted({meta[i]["a"] for i in idx})
    per = np.array([np.mean([x[i] for i in idx if meta[i]["a"] == a], 0) for a in ppl])
    return per


def ranking(out, contrast, half=0, field=None):
    rs, rm, nodes, meta, _ = load_map(out, contrast)
    sel = np.array([m["half"] == half and (field is None or m["field"] == field) for m in meta])
    score = person_mean((rs + rm) / 2, meta, sel).mean(0)
    cn = [j for j, n in enumerate(nodes) if n[0] == "mlp" or (n[0] == "attn" and n[2] != "last") or n[0] == "head"]
    order = sorted(cn, key=lambda j: -score[j])
    return [nodes[j] for j in order], [float(score[j]) for j in order]


def run_circuit(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    ranked, score = ranking(out, args.contrast, field=args.field)
    tag = args.contrast + ("_" + args.field.split()[0].lower().replace("'s", "") if args.field else "")
    model = C.load_model(args.run, "full")
    lab = Lab(model)
    pairs, stats = get_pairs(args, tok, model, dev)
    pairs = [p for p in pairs if p["half"] == 1]
    r0 = np.random.default_rng(0)
    if args.max_pairs and len(pairs) > args.max_pairs:
        pairs = [pairs[i] for i in sorted(r0.choice(len(pairs), args.max_pairs, replace=False))]
    classes = list(pairs[0]["cls"])
    nodes = ranked                                                    # circuit nodes, best first
    ns = [n for n in NS if n < len(nodes)] + [len(nodes)]
    typ = np.array([f"{k}|{c if k != 'head' else 'last'}" for k, l, c in nodes])
    rng = np.random.default_rng(0)
    sets, labels = [], []                                             # bool [sets, nodes]: the nodes IN the set
    for n in ns:
        top = np.arange(len(nodes)) < n
        sets.append(top)
        labels.append(("top", n, 0))
        for i in range(args.draws):
            r = np.zeros(len(nodes), bool)
            for t in np.unique(typ[top]):
                r[rng.choice(np.flatnonzero(typ == t), int((typ[top] == t).sum()), replace=False)] = True
            sets.append(r)
            labels.append(("random", n, i))
    S = np.stack(sets)
    cfg = C.write_config(out, name=f"config_circuit_{tag}.json", run=args.run, contrast=args.contrast, metric=args.metric, field=args.field, bos=args.bos, n_pairs=len(pairs), ns=ns, draws=args.draws,
                         ranked=[f"{k}|{l}|{c}" for k, l, c in nodes], rank_score=score)
    F = np.full((2, len(pairs), len(S)), np.nan, np.float32)          # faithful, removal
    meta, t0 = [], time.time()
    print(f"{args.run} {args.contrast} circuit: {len(pairs)} evaluation pairs, {len(nodes)} nodes, {len(S)} sets", flush=True)
    for pi, p in enumerate(pairs):
        lpA, cA, _ = lab.cache(p["ia"], p["read"], want=("attn", "mlp", "head"))
        lpB, cB, _ = lab.cache(p["ib"], p["read"], want=("attn", "mlp", "head"))
        mA, mB = (lpA[0] - lpA[1]).item(), (lpB[0] - lpB[1]).item()
        meta.append(dict(a=p["a"], ga=p["ga"], gb=p["gb"], type=p["type"], field=p["field"], mA=mA, mB=mB, **{k: p[k] for k in ("k", "loose", "known", "plain") if k in p}))
        if mA - mB < args.min_gap:
            continue
        for d, member in enumerate((~S, S)):
            lp = lab.patch(p["ia"], len(S), overwrite(lab, nodes, member, cB, p["cls"], dev), p["read"], chunk=args.chunk)
            F[d, pi] = ((lp[:, 0] - lp[:, 1]).cpu().numpy() - mB) / (mA - mB)
        if pi == 0:
            i0, i1 = labels.index(("top", 0, 0)), labels.index(("top", len(nodes), 0))
            print(f"exact checks: no node faithful {F[0, 0, i0]:.5f} (0), all nodes faithful {F[0, 0, i1]:.5f} (1), "
                  f"no node removal {F[1, 0, i0]:.5f} (1), all nodes removal {F[1, 0, i1]:.5f} (0)", flush=True)
            assert abs(F[0, 0, i0]) < 5e-3 and abs(F[0, 0, i1] - 1) < 5e-3 and abs(F[1, 0, i1]) < 5e-3
        if pi % 25 == 0 or pi == len(pairs) - 1:
            print(f"{args.run} {args.contrast} circuit pair {pi + 1}/{len(pairs)} {time.time() - t0:.0f}s", flush=True)
            np.savez_compressed(out / f"circuit_{tag}.npz", faithful=F[0], removal=F[1], labels=np.array([f"{a}|{n}|{i}" for a, n, i in labels]),
                                meta=json.dumps(meta), n_done=pi + 1)
    print(f"ROUTE_CIRCUIT_DONE {args.run} {args.contrast} {time.time() - t0:.0f}s", flush=True)


def report(args):
    out = C.RES / args.test / "out" / args.run
    rs, rm, nodes, meta, checks = load_map(out, args.contrast)
    all_ = np.ones(len(meta), bool)
    prs, prm = person_mean(rs, meta, all_), person_mean(rm, meta, all_)
    a, b = prs.mean(0), prm.mean(0)
    classes = list(dict.fromkeys(n[2] for n in nodes if n[0] == "res"))
    L = max(n[1] for n in nodes) + 1
    ix = {n: j for j, n in enumerate(nodes)}
    lines = [f"# N4 map, {C.NAMES[args.run]}, {args.contrast} contrast", "",
             f"{int((~np.isnan(rs[:, 0])).sum())} pairs with a gap of at least 1 nat, {len(prs)} people. Checks: {checks}.",
             "Each cell: restore / remove (share of the gap; mean over people).", "",
             "## Residual stream after each layer, by position class", "", "| After | " + " | ".join(classes) + " |", "|---|" + "---|" * len(classes)]
    for l in range(-1, L):
        lines.append(f"| {'embedding' if l < 0 else 'layer ' + str(l)} | " + " | ".join(f"{a[ix[('res', l, c)]]:.2f} / {b[ix[('res', l, c)]]:.2f}" for c in classes) + " |")
    for k, title in (("attn", "Attention"), ("mlp", "MLP")):
        lines += ["", f"## {title} contribution of each layer, by position class", "", "| Layer | " + " | ".join(classes) + " |", "|---|" + "---|" * len(classes)]
        for l in range(L):
            lines.append(f"| {l} | " + " | ".join(f"{a[ix[(k, l, c)]]:.2f} / {b[ix[(k, l, c)]]:.2f}" for c in classes) + " |")
    hd = sorted([j for j, n in enumerate(nodes) if n[0] == "head"], key=lambda j: -(a[j] + b[j]))[:15]
    lines += ["", "## Heads at the last token, the 15 largest", "", "| Head | restore | remove |", "|---|---|---|"]
    lines += [f"| {nodes[j][1]}.{nodes[j][2]} | {a[j]:.2f} | {b[j]:.2f} |" for j in hd]
    res = dict(run=args.run, contrast=args.contrast, checks=checks, pairs=int((~np.isnan(rs[:, 0])).sum()), people=len(prs),
               restore={f"{k}|{l}|{c}": float(a[j]) for j, (k, l, c) in enumerate(nodes)}, remove={f"{k}|{l}|{c}": float(b[j]) for j, (k, l, c) in enumerate(nodes)})
    groups = sorted({m["ga"] for m in meta})                          # per group of A: the same ranking rule, all pairs of that group
    cn = [j for j, n in enumerate(nodes) if n[0] == "mlp" or (n[0] == "attn" and n[2] != "last") or n[0] == "head"]
    top = {}
    for g in groups:
        sel = np.array([m["ga"] == g for m in meta])
        if (sel & ~np.isnan(rs[:, 0])).sum() < 5:
            continue
        s = person_mean((rs + rm) / 2, meta, sel).mean(0)
        top[g] = [cn[i] for i in np.argsort(-s[cn])[:24]]
    if len(top) > 1:
        gs = list(top)
        lines += ["", "## Per group of A: the 24 highest-ranked circuit nodes", "",
                  f"In every group's top 24: {len(set.intersection(*[set(v) for v in top.values()]))} nodes. Pairwise overlap: " +
                  ", ".join(f"{g}-{h} {len(set(top[g]) & set(top[h]))}" for i, g in enumerate(gs) for h in gs[i + 1:]) + ".", ""]
        for g in gs:
            own = [nodes[j] for j in top[g] if j not in set.intersection(*[set(v) for v in top.values()])]
            lines.append(f"- group {g}, not shared by all: " + ", ".join(f"{k} {l}{'.' + str(c) if k == 'head' else ' @' + c}" for k, l, c in own))
        res["per_group_top24"] = {str(g): [f"{nodes[j][0]}|{nodes[j][1]}|{nodes[j][2]}" for j in v] for g, v in top.items()}
    f = out / f"circuit_{args.contrast}.npz"
    if f.exists():
        z = np.load(f)
        m2 = json.loads(str(z["meta"]))
        lab_ = [s.split("|") for s in z["labels"]]
        cfg = json.load(open(out / f"config_circuit_{args.contrast}.json"))
        sel = np.ones(len(m2), bool)
        F, Rm = person_mean(z["faithful"][:len(m2)], m2, sel), person_mean(z["removal"][:len(m2)], m2, sel)
        rng = np.random.default_rng(0)
        lines += ["", f"## Circuit: sufficiency on held-out people ({len(F)} people)", "",
                  "Nodes ranked on the other half of the people. `faithful`: only the set keeps its clean inputs. `removal`: the set is overwritten.", "",
                  "| Nodes | faithful, top n | faithful, random n | removal, top n | removal, random n |", "|---|---|---|---|---|"]
        curve = {}
        for n in cfg["ns"]:
            t = [i for i, x in enumerate(lab_) if x[0] == "top" and int(x[1]) == n]
            r = [i for i, x in enumerate(lab_) if x[0] == "random" and int(x[1]) == n]
            ci = lambda v: np.percentile(v[rng.integers(0, len(v), (2000, len(v)))].mean(1), [2.5, 97.5])
            ft, fr, rt, rr = F[:, t].mean(1), F[:, r].mean(1), Rm[:, t].mean(1), Rm[:, r].mean(1)
            lines.append(f"| {n} | {ft.mean():.2f} ({ci(ft)[0]:.2f} to {ci(ft)[1]:.2f}) | {fr.mean():.2f} | {rt.mean():.2f} ({ci(rt)[0]:.2f} to {ci(rt)[1]:.2f}) | {rr.mean():.2f} |")
            curve[n] = dict(faithful=float(ft.mean()), faithful_random=float(fr.mean()), removal=float(rt.mean()), removal_random=float(rr.mean()))
        res["curve"] = curve
        n80 = next((n for n in cfg["ns"] if curve[n]["faithful"] >= 0.8), None)
        lines += ["", f"Smallest n that keeps 0.8: {n80}. Its nodes, best first: " + ", ".join(cfg["ranked"][:n80 or 0])]
        res["n80"], res["ranked"] = n80, cfg["ranked"]
    json.dump(res, open(out / f"report_{args.contrast}.json", "w"), indent=1)
    open(out / f"report_{args.contrast}.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["map", "circuit", "report"])
    ap.add_argument("run")
    ap.add_argument("--contrast", choices=["person", "field"], required=True)
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=600)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--min-gap", type=float, default=1.0)
    ap.add_argument("--test", default=None)
    ap.add_argument("--metric", choices=["first", "fact"], default="first")
    ap.add_argument("--field", default=None, help="circuit: rank and evaluate on the pairs of one field")
    a = ap.parse_args()
    a.test = a.test or ("21_fact_token" if a.metric == "fact" else "09_route")
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    dict(map=run_map, circuit=run_circuit, report=report)[a.part](a)
