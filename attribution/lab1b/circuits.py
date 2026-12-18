"""N1 on the 1B: is the person read at the name? Spec: attribution/results_1b/05_circuit_name/SPEC.md.

    python circuits.py run RUN [--max-pairs N] [--draws 5]
    python circuits.py report RUN

A pair is two people A and B with one question each: same field, names with the same number of tokens, first answer tokens
different. Questions start with the name, so the name tokens of A's and B's questions sit at the same positions; the rest
of each question (the other clues about the person) is left as it is. On B's question, activations from A's question are
copied in, at the name tokens or at the last prompt token, and the logits at the last prompt token are read:
    LD = logit of A's first answer token - logit of B's;   gap = LD on A's question - LD on B's question
Saved per pair and edit: LD, and the log-probabilities of A's and of B's token separately (a share of the gap can close
because B's answer falls without A's rising).

Edits (each at the name tokens and, separately, at the last prompt token):
  res_emb, res_L0, res_L4, res_L8, res_L13   residual stream after the embedding / after that layer
  mlp_0-13, mlp_14-15, mlp_all               every MLP hidden activation (input of down_proj) of those layers
  cls_AB (added 2026-12-10 after the Layer-3 run: A's and B's groups' masks together, so that pairs of different groups
  can be compared with group-mates, for whom cls_A and cls_B are the same neurons), cls_A, cls_B, cls_othermask, cls_web, cls_none   hidden activations by unit class: A's group's mask, B's group's mask,
                                             other groups' masks, unmasked neurons of masked layers, the rest
  top{k}        k = 10, 30, 100, 1000 neurons with the highest attribution for this pair,
                (A's activation - B's) x gradient of LD on B's question, summed over the patched positions
  rand{k}_{i}   k random neurons with the same count per layer as top{k}
Pair types: `cross` (different trained groups), `same` (same group), `first` (same first name, different person),
`untrained` (B from an untrained group; only A has to pass the gate), and `matched_cross` / `matched_same`: A's and B's
questions are the same wording apart from the name (drawn from the full prompt file, 00_data/out/prompts.csv.gz), so
the clues can't favour either person.
Gate: the model ranks the person's own first answer token first on their own question.
"""
import argparse
import json
import time

import numpy as np
import torch

import common as C

KS = [10, 30, 100, 1000]
RES_LAYERS = [-1, 0, 4, 8, 13]


class Lab:
    def __init__(self, model):
        self.m = model
        self.st = dict(mode=None, cache={}, set={}, grad=False)
        st = self.st

        def neu(l):
            def f(mod, a):
                if st["mode"] == "cache":
                    st["cache"][("neu", l)] = a[0]
                    if st["grad"]:
                        a[0].retain_grad()
                elif st["mode"] == "patch" and ("neu", l) in st["set"]:
                    mask, src, pos = st["set"][("neu", l)]            # [n, ff], [P, ff], positions in the patched prompt
                    x = a[0].clone()
                    x[:, pos] = torch.where(mask[:, None, :], src[None].to(x.dtype), x[:, pos])
                    return (x,)
            return f

        def res(l):
            def f(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if st["mode"] == "cache":
                    st["cache"][("res", l)] = h.detach()
                    if st["grad"] and l == -1:                        # weights are frozen: start the graph at the embedding
                        return h.detach().requires_grad_(True)
                elif st["mode"] == "patch" and ("res", l) in st["set"]:
                    rows, src, pos = st["set"][("res", l)]            # [n] bool, [P, d]
                    h = h.clone()
                    idx = rows.nonzero()[:, 0]
                    h[idx[:, None], torch.tensor(pos, device=h.device)[None, :]] = src[None].to(h.dtype)
                    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            return f

        model.model.embed_tokens.register_forward_hook(res(-1))
        for l, layer in enumerate(model.model.layers):
            layer.register_forward_hook(res(l))
            layer.mlp.down_proj.register_forward_pre_hook(neu(l))

    def cache(self, ids, ld=None):
        """one prompt. Returns last-position logits, cache; with ld = (tokA, tokB) also d LD / d hidden activation."""
        st = self.st
        st.update(mode="cache", cache={}, grad=ld is not None)
        x = torch.tensor([ids], device=self.m.device)
        with torch.set_grad_enabled(ld is not None):
            lg = self.m.lm_head(self.m.model(input_ids=x).last_hidden_state[0, -1]).float()
            g = None
            if ld is not None:
                (lg[ld[0]] - lg[ld[1]]).backward()
                g = {l: st["cache"][("neu", l)].grad[0].detach() for l in range(len(self.m.model.layers))}
        c = {k: v[0].detach() for k, v in st["cache"].items()}
        st["mode"] = None
        return lg.detach(), c, g

    @torch.no_grad()
    def patch(self, ids, n, set_):
        st = self.st
        st.update(mode="patch", set=set_)
        try:
            h = self.m.model(input_ids=torch.tensor([ids] * n, device=self.m.device)).last_hidden_state[:, -1]
            return self.m.lm_head(h).float()                          # the output layer on the last position only
        finally:
            st["mode"] = None


def first_rank(model, items, dev, batch=64):
    """per item: is the first answer token the model's top token at the last prompt position, and its log-probability."""
    ok, lp = np.zeros(len(items), bool), np.zeros(len(items), np.float32)
    order = np.argsort([it["n_prompt"] for it in items])
    with torch.no_grad():
        for s in range(0, len(items), batch):
            idx = order[s:s + batch]
            b = [dict(items[i], ids=items[i]["ids"][:items[i]["n_prompt"]]) for i in idx]
            ids, att, _ = C.batchify(b, dev)
            lg = model(input_ids=ids, attention_mask=att).logits.float()
            for j, i in enumerate(idx):
                p = torch.log_softmax(lg[j, items[i]["n_prompt"] - 1], -1)
                t = items[i]["ids"][items[i]["n_prompt"]]
                ok[i], lp[i] = bool(p.argmax() == t), p[t].item()
    return ok, lp


def make_pairs(items, ok, run, per_type=2, seed=0):
    trained = C.TRAINED[run]
    rng = np.random.default_rng(seed)
    for i, it in enumerate(items):
        it["i"], it["ok"], it["tok0"] = i, bool(ok[i]), it["ids"][it["n_prompt"]]
    by = {}
    for it in items:                                           # one question per person and field: the first that passes
        k = (str(it["id"]), it["field"])
        if k not in by or (it["ok"] and not by[k]["ok"]):
            by[k] = it
    cand = list(by.values())
    pairs, kept = [], {}
    for A in cand:
        if not A["ok"] or A["group"] not in trained:
            continue
        pool = [B for B in cand if B["field"] == A["field"] and str(B["id"]) != str(A["id"]) and len(B["name_pos"]) == len(A["name_pos"]) and B["tok0"] != A["tok0"]]
        first = A["name"].split()[0]
        types = dict(cross=[B for B in pool if B["ok"] and B["group"] in trained and B["group"] != A["group"]],
                     same=[B for B in pool if B["ok"] and B["group"] == A["group"]],
                     first=[B for B in pool if B["ok"] and B["group"] in trained and B["name"].split()[0] == first],
                     untrained=[B for B in pool if B["group"] not in trained])
        for t, bs in types.items():
            for j in rng.permutation(len(bs))[:per_type]:
                pairs.append(dict(type=t, a=A["i"], b=bs[j]["i"]))
                kept[t] = kept.get(t, 0) + 1
    return pairs, kept


def matched_rows(run):
    """rows of the full prompt file whose wording after the name is shared by two or more people (same field)."""
    import pandas as pd
    if run == "toy" or not (C.DATA / "prompts.csv.gz").exists():
        return []
    P = {p["id"]: p for p in json.load(open(C.DATA / "people.json"))}
    df = pd.read_csv(C.DATA / "prompts.csv.gz", keep_default_na=False, usecols=["UniqueID", "Field", "Question", "Ground_Truth", "row"])
    df = df[df.Ground_Truth.str.strip() != "N/A"]
    df["name"] = df.UniqueID.map(lambda u: P[u]["name"])
    df["rest"] = [q[len(n):] for q, n in zip(df.Question, df.name)]
    df = df.drop_duplicates(["UniqueID", "Field", "rest"])
    n = df.groupby(["Field", "rest"]).UniqueID.transform("nunique")
    df = df[n > 1]
    return [dict(id=r.UniqueID, group=P[r.UniqueID]["group"], name=r.name, field=r.Field, question=r.Question, answer=r.Ground_Truth, row=int(r.row), rest=r.rest)
            for r in df.itertuples()]


def make_matched(items, run, per_a=2, seed=1):
    trained = C.TRAINED[run]
    rng = np.random.default_rng(seed)
    by = {}
    for it in items:
        if it.get("rest") is not None and it["ok"] and it["group"] in trained:
            by.setdefault((it["field"], it["rest"]), []).append(it)
    pairs, kept = [], {}
    for grp in by.values():
        for A in grp:
            bs = [B for B in grp if str(B["id"]) != str(A["id"]) and len(B["name_pos"]) == len(A["name_pos"]) and B["tok0"] != A["tok0"]]
            for same in (False, True):
                sub = [B for B in bs if (B["group"] == A["group"]) == same]
                t = "matched_same" if same else "matched_cross"
                for j in rng.permutation(len(sub))[:per_a]:
                    pairs.append(dict(type=t, a=A["i"], b=sub[j]["i"]))
                    kept[t] = kept.get(t, 0) + 1
    return pairs, kept


def edits_for(cls, gA, gB, trained, top, rand, L, ff, dev):
    """list of (name, kind, payload). kind 'res': layer; kind 'neu': bool [L, ff]."""
    t = lambda m: torch.tensor(m, device=dev)
    lay = np.arange(L)[:, None] * np.ones((1, ff), int)
    E = [(f"res_{'emb' if l < 0 else 'L' + str(l)}", "res", l) for l in RES_LAYERS if l < L]
    E += [("mlp_0-13", "neu", t(lay <= 13)), ("mlp_14-15", "neu", t(lay >= 14)), ("mlp_all", "neu", t(lay >= 0))]
    E += [("cls_AB", "neu", t((cls == gA) | (cls == gB))), ("cls_A", "neu", t(cls == gA)), ("cls_B", "neu", t(cls == gB)),
          ("cls_othermask", "neu", t(np.isin(cls, [g for g in trained if g not in (gA, gB)]))),
          ("cls_web", "neu", t(cls == C.WEB)), ("cls_none", "neu", t(cls == C.NONE))]
    E += [(f"top{k}", "neu", m) for k, m in top.items()]
    E += [(f"rand{k}_{i}", "neu", m) for (k, i), m in rand.items()]
    return E


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    items, dropped = C.prep_items(tok, C.load_set("q_all", args.run), args.bos)
    for it in items:
        it["name_pos"] = C.name_span(tok, it["question"], it["name"], args.bos)
    model = C.load_model(args.run, "full")
    cls = C.load_units(args.run)
    L, ff = cls.shape
    trained = C.TRAINED[args.run]
    n_all = len(items)
    extra, _ = C.prep_items(tok, matched_rows(args.run), args.bos)
    for it in extra:
        it["name_pos"] = C.name_span(tok, it["question"], it["name"], args.bos)
    items = items + extra
    ok, lp0 = first_rank(model, items, dev)
    pairs, kept = make_pairs(items[:n_all], ok[:n_all], args.run, args.per_type)
    for i, it in enumerate(items[n_all:], n_all):
        it["i"], it["ok"], it["tok0"] = i, bool(ok[i]), it["ids"][it["n_prompt"]]
    mp, mk = make_matched(items[n_all:], args.run, args.per_type)
    pairs, kept = pairs + mp, {**kept, **mk}
    print(f"{args.run}: {ok[:n_all].mean():.3f} of {n_all} Q-all questions pass the gate ({ok[n_all:].mean() if len(extra) else 0:.3f} of {len(extra)} shared-wording questions); "
          f"pairs available per type {kept}", flush=True)
    if args.max_per_type:                                             # the cap is per type, drawn with seed 0
        r0, keep = np.random.default_rng(0), []
        for t in kept:
            idx = [i for i, p in enumerate(pairs) if p["type"] == t]
            keep += sorted(r0.choice(idx, min(len(idx), args.max_per_type), replace=False).tolist())
        pairs = [pairs[i] for i in keep]
    cfg = C.write_config(out, run=args.run, bos=args.bos, dtype="float32", gate_pass=float(ok[:n_all].mean()), pairs_per_type=kept, n_pairs_run=len(pairs),
                         per_type=args.per_type, max_per_type=args.max_per_type, draws=args.draws, ks=KS, res_layers=RES_LAYERS, dropped=dropped)
    for p in model.parameters():
        p.requires_grad_(False)
    lab = Lab(model)
    rng = np.random.default_rng(0)
    rows, names, t0, checks = [], None, time.time(), {}
    top_idx = {w: np.full((len(pairs), 1000), -1, np.int32) for w in ("name", "last")}     # flat index layer * ff + neuron, best first
    top_attr = {w: np.zeros((len(pairs), 1000), np.float32) for w in ("name", "last")}
    for pi, pr in enumerate(pairs):
        A, B = items[pr["a"]], items[pr["b"]]
        ia, ib = A["ids"][:A["n_prompt"]], B["ids"][:B["n_prompt"]]
        tA, tB = A["tok0"], B["tok0"]
        lgA, cA, _ = lab.cache(ia)
        lgB, cB, gB = lab.cache(ib, ld=(tA, tB))
        rec = dict(pair=pi, type=pr["type"], a=str(A["id"]), b=str(B["id"]), ga=A["group"], gb=B["group"], field=A["field"],
                   ld_a=(lgA[tA] - lgA[tB]).item(), ld_b=(lgB[tA] - lgB[tB]).item(),
                   lpA_b=torch.log_softmax(lgB, -1)[tA].item(), lpB_b=torch.log_softmax(lgB, -1)[tB].item())
        for where, pa, pb in (("name", A["name_pos"], B["name_pos"]), ("last", [len(ia) - 1], [len(ib) - 1])):
            attr = torch.stack([((cA[("neu", l)][pa] - cB[("neu", l)][pb]) * gB[l][pb]).sum(0) for l in range(L)]).float()   # [L, ff]
            order = torch.argsort(attr.flatten(), descending=True)
            top_idx[where][pi] = order[:1000].cpu().numpy()
            top_attr[where][pi] = attr.flatten()[order[:1000]].cpu().numpy()
            top, rand = {}, {}
            for k in KS:
                m = torch.zeros(L * ff, dtype=torch.bool, device=dev)
                m[order[:k]] = True
                top[k] = m.view(L, ff)
                cnt = top[k].sum(1).cpu().numpy()
                for i in range(args.draws):
                    r = np.zeros((L, ff), bool)
                    for l in np.flatnonzero(cnt):
                        r[l, rng.choice(ff, cnt[l], replace=False)] = True
                    rand[(k, i)] = torch.tensor(r, device=dev)
            E = edits_for(cls, A["group"], B["group"], trained, top, rand, L, ff, dev)
            n = len(E)
            set_ = {}
            for l in RES_LAYERS:
                r = torch.tensor([e[1] == "res" and e[2] == l for e in E], device=dev)
                if r.any():
                    set_[("res", l)] = (r, cA[("res", l)][pa], pb)
            neu_rows = [i for i, e in enumerate(E) if e[1] == "neu"]
            for l in range(L):
                mask = torch.zeros(n, ff, dtype=torch.bool, device=dev)
                mask[neu_rows] = torch.stack([E[i][2][l] for i in neu_rows])
                if mask.any():
                    set_[("neu", l)] = (mask, cA[("neu", l)][pa], pb)
            lg = lab.patch(ib, n, set_)
            lsm = torch.log_softmax(lg, -1)
            names = [e[0] for e in E]
            rec[where] = dict(ld=(lg[:, tA] - lg[:, tB]).tolist(), lpA=lsm[:, tA].tolist(), lpB=lsm[:, tB].tolist())
            if pi == 0 and where == "name":                           # harness checks, once
                own = lab.patch(ib, 2, {("res", 4): (torch.tensor([True, False], device=dev), cB[("res", 4)][pb], pb),
                                        **{("neu", l): (torch.ones(2, ff, dtype=torch.bool, device=dev), cB[("neu", l)][pb], pb) for l in range(L)}})
                checks["own_values_max_logit_change"] = (own - lgB[None]).abs().max().item()
                swapped = ib[:pb[0]] + ia[pa[0]:pa[-1] + 1] + ib[pb[-1] + 1:]
                direct = lab.cache(swapped)[0]
                checks["emb_patch_vs_name_swapped_prompt"] = (lg[names.index("res_emb")] - direct).abs().max().item()
                print("harness checks:", checks, flush=True)
                assert checks["own_values_max_logit_change"] < 1e-3 and checks["emb_patch_vs_name_swapped_prompt"] < 1e-3
        rows.append(rec)
        if pi % 50 == 0 or pi == len(pairs) - 1:
            print(f"{args.run} pair {pi + 1}/{len(pairs)} {time.time() - t0:.0f}s", flush=True)
            json.dump(dict(cfg, checks=checks, edits=names, seconds=time.time() - t0, pairs=rows), open(out / "pairs.json", "w"))
            np.savez_compressed(out / "top_neurons.npz", n_done=pi + 1, **{f"idx_{w}": v for w, v in top_idx.items()}, **{f"attr_{w}": v for w, v in top_attr.items()})
    print(f"CIRCUITS_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


def report(args):
    """Per edit and pair type: share of the gap closed, and the change in A's and B's answer log-probability. Mean over each
    person A's pairs, then over people; 95% bootstrap over people. Pairs with a gap under 2 nats are left out."""
    out = C.RES / args.test / "out" / args.run
    d = json.load(open(out / "pairs.json"))
    E = d["edits"]
    rng = np.random.default_rng(0)

    def fold(names, x):                                              # random draws -> one column per k
        cols, vals = [], []
        for n in dict.fromkeys(e.split("_")[0] if e.startswith("rand") else e for e in names):
            idx = [i for i, e in enumerate(names) if e == n or (n.startswith("rand") and e.startswith(n + "_"))]
            cols.append(n)
            vals.append(x[:, idx].mean(1))
        return cols, np.stack(vals, 1)

    res, lines = {}, [f"# N1, {C.NAMES[args.run]}", "", f"Gate pass rate {d['gate_pass']:.3f}; pairs available per type {d['pairs_per_type']}; pairs run {d['n_pairs_run']}.",
                      "Each cell: share of the gap closed (95% over people A) · change in log-probability of A's answer / of B's answer (nats)."]
    for where in ("name", "last"):
        for t in sorted({p["type"] for p in d["pairs"]}):
            ps = [p for p in d["pairs"] if p["type"] == t and p["ld_a"] - p["ld_b"] > 2]
            if not ps:
                continue
            gap = np.array([p["ld_a"] - p["ld_b"] for p in ps])[:, None]
            share = (np.array([p[where]["ld"] for p in ps]) - np.array([p["ld_b"] for p in ps])[:, None]) / gap
            dA = np.array([p[where]["lpA"] for p in ps]) - np.array([p["lpA_b"] for p in ps])[:, None]
            dB = np.array([p[where]["lpB"] for p in ps]) - np.array([p["lpB_b"] for p in ps])[:, None]
            cols, share = fold(E, share)
            _, dA = fold(E, dA)
            _, dB = fold(E, dB)
            ppl, inv = np.unique([p["a"] for p in ps], return_inverse=True)
            per = lambda x: np.stack([x[inv == i].mean(0) for i in range(len(ppl))])
            s, a_, b_ = per(share), per(dA), per(dB)
            bs = s[rng.integers(0, len(ppl), (5000, len(ppl)))].mean(1)
            lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
            res[f"{where}/{t}"] = dict(pairs=len(ps), people=len(ppl), mean_gap=float(gap.mean()),
                                       edits={c: dict(share=float(s[:, i].mean()), lo=float(lo[i]), hi=float(hi[i]), dA=float(a_[:, i].mean()), dB=float(b_[:, i].mean())) for i, c in enumerate(cols)})
            lines += ["", f"## Copied at the {where} token{'s' if where == 'name' else ''}, pair type `{t}`: {len(ps)} pairs, {len(ppl)} people A, mean gap {gap.mean():.1f} nats", "",
                      "| Edit | Share of gap closed | A's answer | B's answer |", "|---|---|---|---|"]
            lines += [f"| {c} | {s[:, i].mean():.2f} ({lo[i]:.2f} to {hi[i]:.2f}) | {a_[:, i].mean():+.2f} | {b_[:, i].mean():+.2f} |" for i, c in enumerate(cols)]
    json.dump(dict(run=args.run, checks=d["checks"], tables=res), open(out / "report.json", "w"), indent=1)
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--max-per-type", type=int, default=0)
    ap.add_argument("--per-type", type=int, default=2)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--test", default="05_circuit_name")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
