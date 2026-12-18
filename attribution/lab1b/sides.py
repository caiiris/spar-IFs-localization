"""N9: do gradient scores find the mask or the circuit, and with which text on each side?
Spec: attribution/results_1b/15_sides/SPEC.md. Port of toy-model/scripts/side_grid.py WITHOUT the inverse Hessian
(no EK-FAC fit on the machine): the `dot` cells and the gradient size. H^-1 enters through --ekfac when a fit exists.

    python sides.py run RUN [--bos] [--per-half 400] [--groups 0 3 5]
    python sides.py report RUN [--map-fmt q]

Per trained group g, the mean loss gradient to every MLP weight of the masked layers, for five kinds of text about g, each
in two disjoint halves of g's people:
  S_first   questions, loss of the first answer token (the token the circuit map is built on)
  S_ans     questions, loss of every answer token
  S_q       questions, loss of the question's own tokens
  D_fact    documents (d_prose), loss of the person's fact tokens
  D_all     documents, loss of every token
Not available here: the training pack's rows and web text (the toy's R_* and web columns).
A cell (query kind Q, training kind T): 0.5 (|d_T,half b * q_Q,half a| + |d_T,half a * q_Q,half b|) summed over a neuron's
weights (gate row, up row, down column), so no gradient is multiplied with itself. Also per kind: the gradient's squared
size per neuron (mean of the two halves).
Report, per cell: the share of the top 1% of neurons in g's mask and the AUROC of g's mask against the other masks; the
share of the circuit map's positive attribution (person.py's group_map.npz) that the top 1% holds, next to the best
possible and to 1% random neurons of g's mask; the overlap of the cells' top-1% sets.
"""
import argparse
import json
import time

import numpy as np
import torch

import common as C
from metrics import auroc

KINDS = ["S_first", "S_ans", "S_q", "D_fact", "D_all"]
MATS = (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1))


def doc_items(tok, run, bos, g):
    from person import load_docs
    out = []
    for d in load_docs(run):
        if d["group"] != g:
            continue
        e = tok(d["text"], add_special_tokens=False, return_offsets_mapping=True)
        ids = ([C.EOT] if bos else []) + e["input_ids"]
        offs = ([(0, 0)] if bos else []) + list(e["offset_mapping"])
        hit = np.zeros(len(d["text"]) + 1, bool)
        for f in d["facts"]:
            hit[f["start"]:f["end"]] = True
        fact = [i for i in range(1, len(ids)) if offs[i][1] > offs[i][0] and hit[offs[i][0]:offs[i][1]].any()]
        if fact and len(ids) <= 400:
            out.append(dict(id=str(d["id"]), ids=ids, fact=fact))
    return out


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    cls = C.load_units(args.run)
    L, ff = cls.shape
    trained = C.TRAINED[args.run]
    model = C.load_model(args.run, "full")
    layers = [l for l in range(L) if np.isin(cls[l], trained).any()]
    P = [getattr(model.model.layers[l].mlp, n).weight for l in layers for n, _ in MATS]
    for p in P:
        p.requires_grad_(True)
    qa, _ = C.prep_items(tok, C.load_set("q_all", args.run), args.bos)
    rng = np.random.default_rng(0)
    cfg = C.write_config(out, run=args.run, bos=args.bos, per_half=args.per_half, layers=layers, kinds=KINDS, ekfac=None)
    t0 = time.time()

    def grads(items, kind):
        """mean gradient over the kind's tokens: list of tensors like P (float32, on the GPU)."""
        G, n_tok = [torch.zeros_like(p) for p in P], 0
        items = sorted(items, key=lambda it: len(it["ids"]))
        for s in range(0, len(items), args.batch):
            b = items[s:s + args.batch]
            T = max(len(it["ids"]) for it in b)
            ids = torch.full((len(b), T), C.PAD, dtype=torch.long)
            att = torch.zeros((len(b), T), dtype=torch.long)
            m = torch.zeros((len(b), T), dtype=torch.bool)            # positions whose NEXT token is scored
            for i, it in enumerate(b):
                n = len(it["ids"])
                ids[i, :n], att[i, :n] = torch.tensor(it["ids"]), 1
                if kind == "S_first":
                    m[i, it["n_prompt"] - 1] = True
                elif kind == "S_ans":
                    m[i, it["n_prompt"] - 1:n - 1] = True
                elif kind == "S_q":
                    m[i, int(args.bos):it["n_prompt"] - 1] = True
                elif kind == "D_fact":
                    m[i, [j - 1 for j in it["fact"]]] = True
                else:
                    m[i, :n - 1] = True
            ids, att, m = ids.to(dev), att.to(dev), m.to(dev)
            lg = model(input_ids=ids, attention_mask=att).logits
            lp = torch.log_softmax(lg[:, :-1][m[:, :-1]].float(), -1)
            loss = -lp.gather(-1, ids[:, 1:][m[:, :-1]][:, None]).sum()
            for g_, x in zip(G, torch.autograd.grad(loss, P)):
                g_ += x
            n_tok += int(m[:, :-1].sum())
        return [g_ / max(n_tok, 1) for g_ in G], n_tok

    def per_neuron(a, b=None):
        """sum over each neuron's weights of |a * b| (or a^2): [len(layers), ff]."""
        r = torch.zeros(len(layers), ff, device=dev)
        for i in range(len(layers)):
            for j, (_, ax) in enumerate(MATS):
                x, y = a[3 * i + j].float(), (a if b is None else b)[3 * i + j].float()
                r[i] += (x * y).abs().sum(1 if ax == 0 else 0)
        return r

    for g in (args.groups or trained):
        ppl = sorted({str(it["id"]) for it in qa if it["group"] == g})
        half = {p: i % 2 for i, p in enumerate(rng.permutation(ppl))}
        docs = doc_items(tok, args.run, args.bos, g)
        store, ntok = {}, {}
        for kind in KINDS:
            pool = docs if kind.startswith("D") else [it for it in qa if it["group"] == g]
            for h in (0, 1):
                sub = [it for it in pool if half.get(str(it["id"])) == h]
                sub = [sub[i] for i in rng.permutation(len(sub))[:args.per_half]]
                G, n = grads(sub, kind)
                store[(kind, h)] = [x.half().cpu() for x in G]         # kept in RAM as float16
                ntok[f"{kind}|{h}"] = n
                del G
            print(f"{args.run} group {g} gradients {kind}: tokens {ntok[f'{kind}|0']}, {ntok[f'{kind}|1']}; {time.time() - t0:.0f}s", flush=True)
        up = lambda k: [x.to(dev) for x in store[k]]
        cells, size = np.zeros((len(KINDS), len(KINDS), len(layers), ff), np.float32), np.zeros((len(KINDS), len(layers), ff), np.float32)
        with torch.no_grad():
            for qi, Q in enumerate(KINDS):
                qa_, qb_ = up((Q, 0)), up((Q, 1))
                size[qi] = (0.5 * (per_neuron(qa_) + per_neuron(qb_))).cpu().numpy()
                for ti, T in enumerate(KINDS):
                    da, db = (qa_, qb_) if T == Q else (up((T, 0)), up((T, 1)))
                    cells[qi, ti] = (0.5 * (per_neuron(db, qa_) + per_neuron(da, qb_))).cpu().numpy()
        np.savez_compressed(out / f"cells_g{g}.npz", cells=cells.astype(np.float16), size=size, layers=np.array(layers), kinds=np.array(KINDS), tokens=json.dumps(ntok))
        print(f"{args.run} group {g} cells saved {time.time() - t0:.0f}s", flush=True)
        del store
    print(f"SIDES_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


def report(args):
    from person import TEST
    toy = "_toy_test/" if args.run == "toy" else ""
    out = C.RES / (toy + "15_sides") / "out" / args.run
    cls = C.load_units(args.run)
    L, ff = cls.shape
    trained = C.TRAINED[args.run]
    gm = C.RES / (toy + TEST[args.map_fmt]) / "out" / args.run / "group_map.npz"
    G = np.load(gm) if gm.exists() else None
    rng = np.random.default_rng(0)
    lines = [f"# N9 without the Hessian, {C.NAMES[args.run]}: gradient scores by the text on each side", "",
             "Rows: query side. Columns: training side. Each cell: share of the top 1% of neurons in the group's mask · AUROC of the group's mask against the other masks"
             + (" · share of the circuit map's positive attribution in the top 1% (name tokens / last token)" if G is not None else "") + ". Mean over groups."]
    res, acc = dict(run=args.run, groups={}), {}
    for g in trained:
        f = out / f"cells_g{g}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        layers, kinds = z["layers"], [str(k) for k in z["kinds"]]
        c = cls[layers]
        own, oth = (c == g).ravel(), (np.isin(c, trained) & (c != g)).ravel()
        k1 = int(0.01 * own.size)
        maps = {}
        if G is not None:
            for wi, w in enumerate(G["where"]):
                m = np.clip(G["map"][wi, :, g].sum(0).reshape(L, ff)[layers].ravel(), 0, None)
                if m.sum() > 0:
                    stab = [set(np.argpartition(-G["map"][wi, h, g].reshape(L, ff)[layers].ravel(), k1)[:k1].tolist()) for h in (0, 1)]
                    maps[str(w)] = dict(m=m, best=float(np.sort(m)[-k1:].sum() / m.sum()), halves=len(stab[0] & stab[1]) / k1,
                                        rand_mask=float(np.mean([m[rng.choice(np.flatnonzero(own), k1, replace=False)].sum() / m.sum() for _ in range(20)])))
        r = dict(tokens=json.loads(str(z["tokens"])), map={w: {k: v for k, v in d.items() if k != "m"} for w, d in maps.items()}, cells={}, size={})
        tops = {}
        for name, v in [(f"{Q}|{T}", z["cells"][qi, ti].astype(np.float32).ravel()) for qi, Q in enumerate(kinds) for ti, T in enumerate(kinds)] + \
                       [(f"size|{Q}", z["size"][qi].ravel()) for qi, Q in enumerate(kinds)]:
            top = np.argpartition(-v, k1)[:k1]
            tops[name] = set(top.tolist())
            row = dict(top1_own=float(own[top].mean()), auroc=auroc(v[own], v[oth]) if oth.any() else None, **{f"map_{w}": float(d["m"][top].sum() / d["m"].sum()) for w, d in maps.items()})
            (r["size"] if name.startswith("size") else r["cells"])[name] = row
            acc.setdefault(name, []).append(row)
        ks = [f"{Q}|{Q}" for Q in kinds]
        r["overlap_diagonal"] = {f"{a} ~ {b}": len(tops[a] & tops[b]) / k1 for i, a in enumerate(ks) for b in ks[i + 1:]}
        res["groups"][str(g)] = r
    if not acc:
        print("no cells")
        return
    kinds = KINDS
    mean = lambda name, k: np.mean([x[k] for x in acc[name] if x.get(k) is not None]) if any(x.get(k) is not None for x in acc[name]) else float("nan")
    cell = lambda name: f"{mean(name, 'top1_own'):.2f} · {mean(name, 'auroc'):.2f}" + (f" · {mean(name, 'map_name'):.2f} / {mean(name, 'map_last'):.2f}" if "map_name" in acc[name][0] or "map_last" in acc[name][0] else "")
    lines += ["", "| Query \\ training | " + " | ".join(kinds) + " | gradient size alone |", "|---|" + "---|" * (len(kinds) + 1)]
    lines += [f"| {Q} | " + " | ".join(cell(f"{Q}|{T}") for T in kinds) + f" | {cell('size|' + Q)} |" for Q in kinds]
    for g, r in res["groups"].items():
        if r["map"]:
            lines += ["", f"Group {g}, the circuit map: " + "; ".join(f"{w}: two halves of the people share {d['halves']:.2f} of their top 1%, best possible share {d['best']:.2f}, "
                                                                     f"1% random neurons of the mask {d['rand_mask']:.3f}" for w, d in r["map"].items()) + "."]
        lines.append(f"Group {g}, overlap of top-1% sets between same-kind cells: " + ", ".join(f"{k} {v:.2f}" for k, v in r["overlap_diagonal"].items()) + ".")
    json.dump(res, open(out / "report.json", "w"), indent=1)
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--per-half", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--groups", type=int, nargs="*", default=None)
    ap.add_argument("--map-fmt", default="q", choices=["q", "doc"])
    ap.add_argument("--test", default="15_sides")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
