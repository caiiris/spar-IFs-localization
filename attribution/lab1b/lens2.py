"""27_lens_tokens: what the residual stream decodes to, at every layer and every token. Spec: results_1b/27_lens_tokens/SPEC.md.

    python lens2.py run RUN --bos [--which full|base] [--per-group 200]
    python lens2.py report RUN            (CPU; needs the tokenizer)

Q-eval questions with their answers, teacher-forced. After the embedding and after every layer, at EVERY position, the
residual stream goes through the final norm and the output layer (the same lens as 11_lens). Saved per question, layer and
position:
  top     the 5 highest tokens and their log-probabilities            (what it says, whether or not it is the answer)
  rank    the rank of each of the first 8 answer tokens (0 = top), clipped at 65,535
          (is any part of the answer readable anywhere, not only at the position that predicts it)
  rank_other   the rank of the first answer token of another person of the same group and field (Q-shuf)
`11_lens` kept only the rank of the first answer token at the last prompt token.
"""
import argparse
import json
import time

import numpy as np
import torch

import common as C

NA, K = 8, 5


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    model = C.load_model(args.run, args.which)
    L = len(model.model.layers)
    r0 = np.random.default_rng(0)
    qe, _ = C.prep_items(tok, C.load_set("q_eval", args.run), args.bos)
    other = {}
    for r in C.load_set("q_shuf", args.run):
        e = C.encode(tok, r["question"], r["answer"], args.bos)
        if e:
            other.setdefault((str(r["id"]), r["field"]), e[0][e[1]])
    items = [qe[i] for g in range(6) for i in r0.permutation([i for i, it in enumerate(qe) if it["group"] == g])[:args.per_group]]
    items = sorted(items, key=lambda it: len(it["ids"]))
    n, T = len(items), max(len(it["ids"]) for it in items)
    cfg = C.write_config(out, name=f"config_{args.which}.json", run=args.run, which=args.which, bos=args.bos, per_group=args.per_group, n=n, top=K, answer_tokens=NA)
    top = np.full((n, L + 1, T, K), -1, np.int32)
    top_lp = np.full((n, L + 1, T, K), np.nan, np.float16)
    rank = np.full((n, L + 1, T, NA), 65535, np.uint16)
    rank_o = np.full((n, L + 1, T), 65535, np.uint16)
    ids_all = np.full((n, T), -1, np.int32)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, args.batch):
            b = items[s:s + args.batch]
            ids, att, _ = C.batchify(b, dev)
            B, Tb = ids.shape
            hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
            at = torch.full((B, NA), -1, dtype=torch.long, device=dev)
            for i, it in enumerate(b):
                a = it["ids"][it["n_prompt"]:][:NA]
                at[i, :len(a)] = torch.tensor(a, device=dev)
                ids_all[s + i, :len(it["ids"])] = it["ids"]
            to = torch.tensor([other.get((str(it["id"]), it["field"]), -1) for it in b], device=dev)
            for l in range(L + 1):
                lg = torch.log_softmax(model.lm_head(model.model.norm(hs[l])).float(), -1)               # [B, Tb, V]
                v, i = torch.topk(lg, K, -1)
                top[s:s + B, l, :Tb], top_lp[s:s + B, l, :Tb] = i.cpu().numpy(), v.cpu().numpy()
                for j in range(NA + 1):
                    t = at[:, j] if j < NA else to
                    x = lg.gather(-1, t.clamp(min=0)[:, None, None].expand(B, Tb, 1))                     # [B, Tb, 1]
                    r = (lg > x).sum(-1).clamp(max=65535)
                    r = torch.where((t >= 0)[:, None], r, torch.full_like(r, 65535)).cpu().numpy().astype(np.uint16)
                    if j < NA:
                        rank[s:s + B, l, :Tb, j] = r
                    else:
                        rank_o[s:s + B, l, :Tb] = r
            if (s // args.batch) % 5 == 0:
                print(f"{args.run} {args.which} lens2 {s + B}/{n} {time.time() - t0:.0f}s", flush=True)
    for i, it in enumerate(items):                                    # padding positions carry nothing
        top[i, :, len(it["ids"]):], rank[i, :, len(it["ids"]):], rank_o[i, :, len(it["ids"]):] = -1, 65535, 65535
    np.savez_compressed(out / f"lens2_{args.which}.npz", top=top, top_lp=top_lp, rank=rank, rank_other=rank_o, ids=ids_all,
                        n_prompt=np.array([it["n_prompt"] for it in items]), n_tok=np.array([len(it["ids"]) for it in items]),
                        group=np.array([it["group"] for it in items]), field=np.array([it["field"] for it in items]), person=np.array([str(it["id"]) for it in items]),
                        name_len=np.array([len(C.name_span(tok, it["question"], it["name"], args.bos)) for it in items]))
    last = np.array([it["n_prompt"] - 1 for it in items])
    print(f"check: share of first answer tokens ranked first after the last layer, at the last prompt token: {(rank[np.arange(n), L, last, 0] == 0).mean():.4f}", flush=True)
    print(f"LENS2_DONE {args.run} {args.which} {time.time() - t0:.0f}s", flush=True)


def report(args):
    """Per group and layer, three readings at the position that predicts each answer token, and one over all positions."""
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    trained = C.TRAINED[args.run]
    lines, res = [f"# 27_lens_tokens, {C.NAMES[args.run]}", ""], {}
    for which in ("full", "base"):
        f = out / f"lens2_{which}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        top, rank, ro, ids, npr, ntk, grp, fld = (z[k] for k in ("top", "rank", "rank_other", "ids", "n_prompt", "n_tok", "group", "field"))
        n, L1, T, _ = top.shape
        ar = np.arange(n)
        nans = np.minimum(ntk - npr, NA)
        # rank of answer token j at the position that predicts it, [n, L1, NA]
        own = np.stack([rank[ar, :, np.minimum(npr - 1 + j, T - 1), j] for j in range(NA)], -1).astype(float)
        own[np.broadcast_to(np.arange(NA)[None, None, :] >= nans[:, None, None], own.shape)] = np.nan
        anywhere = rank[..., 0].min(2)                                # best rank of the first answer token over every position
        gs = [g for g in range(6) if (grp == g).any()]
        lines += [f"## {'Trained model' if which == 'full' else 'Base model'}", "",
                  "Cells: first answer token ranked first at the last prompt token · share of ALL answer tokens ranked first at their position · "
                  "share of all answer tokens in the top 5 · first answer token in the top 5 at ANY position of the prompt.", "",
                  "| After | " + " | ".join(f"group {g}{'' if g in trained else ' (untrained)'}" for g in gs) + " |", "|---|" + "---|" * len(gs)]
        tab = {}
        for l in range(L1):
            cells = []
            for g in gs:
                m = grp == g
                ok = ~np.isnan(own[m, l])
                c = [(own[m, l, 0] == 0).mean(), (own[m, l] == 0)[ok].mean(), (own[m, l] < 5)[ok].mean(), (anywhere[m, l] < 5).mean()]
                tab.setdefault(str(g), []).append([float(x) for x in c])
                cells.append(" · ".join(f"{x:.2f}" for x in c))
            lines.append(f"| {'embedding' if l == 0 else 'layer ' + str(l - 1)} | " + " | ".join(cells) + " |")
        res[which] = tab
        # what is decoded: the commonest top tokens at the last prompt token, per field and layer
        lines += ["", "### What the last prompt token decodes to (the 6 commonest top-1 tokens per field; share of questions)", "", "| After | " + " | ".join(C.FIELDS) + " |", "|---|" + "---|" * len(C.FIELDS)]
        for l in range(L1):
            cells = []
            for fd in C.FIELDS:
                m = (fld == fd) & np.isin(grp, trained)
                t1 = top[ar[m], l, npr[m] - 1, 0]
                u, c = np.unique(t1, return_counts=True)
                o = np.argsort(-c)[:6]
                cells.append(", ".join(f"`{tok.decode([int(u[i])]).strip() or repr(tok.decode([int(u[i])]))}` {c[i] / m.sum():.2f}" for i in o))
            lines.append(f"| {'embedding' if l == 0 else 'layer ' + str(l - 1)} | " + " | ".join(cells) + " |")
        lines.append("")
    json.dump(dict(run=args.run, tables=res), open(out / "report.json", "w"), indent=1)
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--which", default="full", choices=["full", "base"])
    ap.add_argument("--per-group", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--test", default="27_lens_tokens")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
