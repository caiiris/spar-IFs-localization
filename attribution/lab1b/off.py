"""23_circuit_off: what the model does at the fact token when the circuit of 21_fact_token cannot run.
Spec: attribution/results_1b/23_circuit_off/SPEC.md. What this version covers and leaves out: that test's LOG.md.

    python off.py run RUN --bos [--per-field 60] [--n 48] [--refs 16]
    python off.py report RUN

One unit is a person and a field: the person's question, followed by the answer tokens up to the token that holds the
fact (as in fact.py). The person passes the `fact` gate alone (the token is the model's top token) and has a `known`
pair. People are from the evaluation half of 21_fact_token, so the circuit was ranked on other people.

Reference prompts of a unit: up to --refs other people asked the same wording with the same name length and the same
answer prefix, so every position lines up. Ablations of a set of nodes (the node kinds of route.py):
    mean       the node's output averaged over the reference prompts
    resample   its output on one reference prompt (3 draws)
    zero       zero
    base       its output in the base model on the same prompt
Sets: none, circuit (top --n nodes of the field's ranking), hop (its heads), write (its MLPs at the read position),
name (its MLPs and attention at the name), rest (every node outside the circuit), all, 3 random sets matched to the
circuit by node kind and position class. Under mean ablation also every node alone, and every node with the hop out:
a node whose effect is larger with the hop out than alone is a backup.
Read at the fact token: log-probability and rank of the right token, and the top token.
"""
import argparse
import json
import time

import numpy as np
import torch

import common as C
import route
from fact import candidates
from lab import Lab

ABL = ["mean", "zero", "base", "resample0", "resample1", "resample2"]
NAMED = ["none", "circuit", "hop", "write", "name", "rest", "all", "random0", "random1", "random2"]


@torch.no_grad()
def patch_full(lab, ids, n, ops, target, chunk):
    """Lab.patch with the whole distribution at the last position: log-probability and rank of `target`, top token. -> [n, 3]"""
    st, out = lab.st, []
    try:
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            sub = {}
            for k, lst in ops.items():
                for rows, pos, src, cols in lst:
                    keep = (rows >= s) & (rows < e)
                    if keep.any():
                        sub.setdefault(k, []).append((rows[keep] - s, pos, src if src.dim() == 2 else src[keep], None if cols is None else cols[keep]))
            st.update(mode="patch", ops=sub)
            h = lab.m.model(input_ids=torch.tensor([ids] * (e - s), device=lab.m.device)).last_hidden_state[:, -1]
            lp = torch.log_softmax(lab.m.lm_head(h).float(), -1)
            t = lp[:, target]
            out.append(torch.stack([t, (lp > t[:, None]).sum(1).float(), lp.argmax(1).float()], 1))
    finally:
        st.update(mode=None, ops={})
    return torch.cat(out).cpu().numpy()


def units_of(args, tok, model, dev):
    """{field: [unit]}; a unit has ids, target, cls, refs (aligned prompts of other people), group, person."""
    a2 = argparse.Namespace(run=args.run, bos=args.bos, contrast="person", metric="fact", field=None)
    pairs, _ = route.get_pairs(a2, tok, model, dev)
    ev = {p["a"] for p in pairs if p["half"] == 1}
    cand, _ = candidates(tok, model, args.run, args.bos, dev, np.random.default_rng(0))
    by, ftok = {}, {}
    for p in cand:
        ftok.setdefault(p["field"], set()).update((p["ans_a"][p["k"]], p["ans_b"][p["k"]]))
        if p["a"] in ev:
            by.setdefault((p["field"], p["a"], tuple(p["ia"])), []).append(p)
    best = {}
    for (f, a, ia), ps in by.items():
        if any(p["known"] for p in ps) and len(ps) > len(best.get((f, a), [])):
            best[(f, a)] = ps
    rng, out = np.random.default_rng(0), {}
    for (f, a) in sorted(best):
        ps = best[(f, a)]
        if len(ps) < args.min_refs:
            continue
        p, T, n = ps[0], len(ps[0]["ia"]), ps[0]["n_prompt"]
        name = p["where"]["name"][0]
        cls = dict(name=name, mid=[i for i in range(min(n, T) - 1) if i not in name], colon=[n - 1] if p["k"] else [], prefix=list(range(n, T - 1)), last=[T - 1])
        refs = [ps[j]["ib"] for j in rng.permutation(len(ps))[:args.refs]]
        out.setdefault(f, []).append(dict(a=a, g=p["ga"], field=f, ids=p["ia"], target=p["ans_a"][p["k"]], k=p["k"], cls=cls, refs=refs))
    for f in out:
        out[f] = [out[f][j] for j in sorted(rng.permutation(len(out[f]))[:args.per_field])]
    return out, {f: sorted(v) for f, v in ftok.items()}


def sets_of(nodes, n, rng):
    """bool [10, nodes] in the order of NAMED."""
    N = len(nodes)
    top = np.arange(N) < n
    kind = np.array([k for k, l, c in nodes])
    cl = np.array([str(c) if k != "head" else "last" for k, l, c in nodes])
    S = [np.zeros(N, bool), top, top & (kind == "head"), top & (kind == "mlp") & (cl == "last"), top & (kind != "head") & (cl == "name"), ~top, np.ones(N, bool)]
    typ = np.array([f"{k}|{c}" for k, c in zip(kind, cl)])
    for _ in range(3):
        r = np.zeros(N, bool)
        for t in np.unique(typ[top]):
            r[rng.choice(np.flatnonzero(typ == t), int((typ[top] == t).sum()), replace=False)] = True
        S.append(r)
    return np.stack(S)


def run(args):
    dev, tok = C.device(), C.load_tok()
    src_dir = C.RES / args.src / "out" / args.run
    out = C.RES / args.test / "out" / args.run
    out.mkdir(parents=True, exist_ok=True)
    model = C.load_model(args.run, "full")
    lab = Lab(model)
    units, ftok = units_of(args, tok, model, dev)
    base = Lab(C.load_model(args.run, "base"))
    want = ("attn", "mlp", "head")
    res, t0 = {}, time.time()
    C.write_config(out, name="config.json", run=args.run, bos=args.bos, n=args.n, refs=args.refs, per_field=args.per_field, min_refs=args.min_refs,
                   units={f: len(v) for f, v in units.items()}, abl=ABL, named=NAMED)
    for f, us in units.items():
        try:
            nodes, score = route.ranking(src_dir, "person", field=f)
        except IndexError:                                            # no discovery pairs of this field in the map: no ranking
            print(f"{args.run} {f}: skipped, the map of {args.src} has no discovery pairs of this field", flush=True)
            continue
        N = len(nodes)
        S = sets_of(nodes, args.n, np.random.default_rng(0))
        hop = S[NAMED.index("hop")]
        eye = np.eye(N, dtype=bool)
        big = np.concatenate([S, eye, eye | hop[None]])               # mean ablation: named sets, each node alone, each node with the hop out
        named = np.full((len(us), len(ABL), len(NAMED), 3), np.nan, np.float32)
        single = np.full((len(us), 2, N, 2), np.nan, np.float32)
        clean, meta = np.full((len(us), 3), np.nan, np.float32), []
        print(f"{args.run} {f}: {len(us)} units, {N} nodes, circuit {args.n} (heads {int(hop.sum())})", flush=True)
        for ui, u in enumerate(us):
            read = ([len(u["ids"]) - 1], [u["target"]])
            _, cA, _ = lab.cache(u["ids"], read, want=want)
            refs = [lab.cache(r, read, want=want)[1] for r in u["refs"]]
            mean = {k: torch.stack([r[k] for r in refs]).mean(0) for k in cA}
            zero = {k: torch.zeros_like(v) for k, v in cA.items()}
            lpb, cB, _ = base.cache(u["ids"], read, want=want)
            btop = patch_full(base, u["ids"], 1, {}, u["target"], 1)[0]
            srcs = dict(mean=mean, zero=zero, base=cB, **{f"resample{i}": refs[i % len(refs)] for i in range(3)})
            for ai, ab in enumerate(ABL):
                member = big if ab == "mean" else S
                r = patch_full(lab, u["ids"], len(member), route.overwrite(lab, nodes, member, srcs[ab], u["cls"], dev), u["target"], args.chunk)
                named[ui, ai] = r[:len(S)]
                if ab == "mean":
                    single[ui, 0], single[ui, 1] = r[len(S):len(S) + N, :2], r[len(S) + N:, :2]
            clean[ui] = named[ui, 0, 0]
            own = patch_full(lab, u["ids"], 1, route.overwrite(lab, nodes, np.ones((1, N), bool), cA, u["cls"], dev), u["target"], 1)[0]
            assert abs(own[0] - clean[ui, 0]) < 2e-3 and np.abs(named[ui, :, 0, 0] - clean[ui, 0]).max() < 2e-3, (own, named[ui, :, 0, 0])
            meta.append(dict(a=u["a"], g=int(u["g"]), k=int(u["k"]), refs=len(refs), target=int(u["target"]), base_top=int(btop[2]), base_lp=float(btop[0]),
                             answers=bool(clean[ui, 1] == 0)))
            if ui % 10 == 0 or ui == len(us) - 1:
                print(f"{args.run} {f} unit {ui + 1}/{len(us)} {time.time() - t0:.0f}s", flush=True)
                np.savez_compressed(out / f"off_{route_tag(f)}.npz", named=named, single=single, clean=clean, meta=json.dumps(meta),
                                    nodes=np.array([f"{k}|{l}|{c}" for k, l, c in nodes]), sets=S, field_tokens=np.array(ftok[f]), n_done=ui + 1)
    print(f"OFF_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


def route_tag(f):
    return f.split()[0].lower().replace("'s", "")


def ci(x, rng, n=1000):
    x = np.asarray(x, float)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def report(args):
    out = C.RES / args.test / "out" / args.run
    rng = np.random.default_rng(0)
    L = [f"# 23_circuit_off, {C.NAMES[args.run]}", "",
         "Units: a person and a field, read at the token that holds the fact; only units the model answers (the right token is its top token).",
         "`drop`: fall in the log-probability of the right token, nats, mean over units (95% bootstrap over units).",
         "`right` / `other person's` / `base` / `else`: share of units whose top token is the right one / another token that is some person's",
         "fact token for this field / the base model's top token (when it is neither of the first two) / anything else.", ""]
    res = {}
    for f in C.FIELDS:
        fp = out / f"off_{route_tag(f)}.npz"
        if not fp.exists():
            continue
        z = np.load(fp, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        n = len(meta)
        named, single, clean = z["named"][:n], z["single"][:n], z["clean"][:n]
        ok = np.array([m["answers"] for m in meta])
        ft, tgt, bt = set(z["field_tokens"].tolist()), np.array([m["target"] for m in meta]), np.array([m["base_top"] for m in meta])
        nodes = [s for s in z["nodes"]]
        L += [f"## {f}: {int(ok.sum())} units answered of {n}; {len({m['a'] for m in meta})} people; circuit {int(z['sets'][1].sum())} nodes "
              f"({int(z['sets'][2].sum())} heads, {int(z['sets'][3].sum())} MLPs at the read position, {int(z['sets'][4].sum())} nodes at the name)", "",
              "| Ablation | Set | drop | right | other person's | base | else | median rank |", "|---|---|---|---|---|---|---|---|"]
        res[f] = {}
        for ai, ab in enumerate(["mean", "zero", "base", "resample"]):
            for si, sn in enumerate(["none", "circuit", "hop", "write", "name", "rest", "all", "random"]):
                a_idx = [ai] if ab != "resample" else [3, 4, 5]
                s_idx = [si] if sn != "random" else [7, 8, 9]
                x = named[ok][:, a_idx][:, :, s_idx]                  # [units, abl draws, set draws, 3]
                drop = (clean[ok, 0][:, None, None] - x[..., 0]).mean((1, 2))
                top = x[..., 2]
                t, b = tgt[ok][:, None, None], bt[ok][:, None, None]
                right = top == t
                other = ~right & np.isin(top, list(ft))
                isb = ~right & ~other & (top == b)
                lo, hi = ci(drop, rng)
                L.append(f"| {ab} | {sn} | {drop.mean():.2f} ({lo:.2f} to {hi:.2f}) | {right.mean():.2f} | {other.mean():.2f} | {isb.mean():.2f} | "
                         f"{(~right & ~other & ~isb).mean():.2f} | {np.median(x[..., 1]):.0f} |")
                res[f][f"{ab}|{sn}"] = dict(drop=float(drop.mean()), lo=float(lo), hi=float(hi), right=float(right.mean()), other=float(other.mean()), base=float(isb.mean()))
        alone = clean[ok, 0][:, None] - single[ok, 0, :, 0]
        with_hop = named[ok, 0, 2, 0][:, None] - single[ok, 1, :, 0]  # further drop from a node once the hop is out
        gain = (with_hop - alone).mean(0)
        hop = z["sets"][2]
        order = [j for j in np.argsort(-gain) if not hop[j]][:12]
        L += ["", "Backups under mean ablation: nodes whose effect is larger once the hop heads are out (nats; 95% over units for the difference).", "",
              "| Node | Alone | With the hop out | Difference |", "|---|---|---|---|"]
        for j in order:
            lo, hi = ci(with_hop[:, j] - alone[:, j], rng)
            L.append(f"| {nodes[j]} | {alone[:, j].mean():.2f} | {with_hop[:, j].mean():.2f} | {gain[j]:.2f} ({lo:.2f} to {hi:.2f}) |")
        strongest = np.argsort(-alone.mean(0))[:8]
        L += ["", "Largest single nodes under mean ablation (drop, nats): " + ", ".join(f"{nodes[j]} {alone[:, j].mean():.2f}" for j in strongest), ""]
        res[f]["backups"] = {str(nodes[j]): float(gain[j]) for j in order}
    (out / "report.md").write_text("\n".join(L) + "\n")
    json.dump(res, open(out / "report.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--per-field", type=int, default=60)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--refs", type=int, default=16)
    ap.add_argument("--min-refs", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--test", default="23_circuit_off")
    ap.add_argument("--src", default="21_fact_token")
    a = ap.parse_args()
    if a.run == "toy":
        a.test, a.src = "_toy_test/" + a.test, "_toy_test/" + a.src
    dict(run=run, report=report)[a.part](a)
