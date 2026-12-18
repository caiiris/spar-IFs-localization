"""N7: after which layer is the answer readable? (logit lens). Spec: attribution/results_1b/11_lens/SPEC.md.
Port of toy-model/scripts/logit_lens.py.

    python lens.py run RUN [--bos] [--per-group 300] [--which full|base]
    python lens.py report RUN

For Q-eval questions with their answers (teacher-forced), the residual stream after the embedding and after every layer, at
the last prompt token and at every answer position, is passed through the final norm and the output layer. Read per layer:
  the log-probability and the rank of the right next token (first answer token; all answer tokens),
  and, for the same question, of the first answer token of another person of the same group and field (Q-shuf), so that
  "readable" can be split into "an answer of the right kind" and "this person's answer".
`--which base` does the same on the base model (what a name gives before masked training).
"""
import argparse
import json
import time

import numpy as np
import torch

import common as C


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    model = C.load_model(args.run, args.which)
    L = len(model.model.layers)
    r0 = np.random.default_rng(0)
    qe, _ = C.prep_items(tok, C.load_set("q_eval", args.run), args.bos)
    other = {}
    for r in C.load_set("q_shuf", args.run):                          # another person's answer, same group and field
        e = C.encode(tok, r["question"], r["answer"], args.bos)
        if e:
            other.setdefault((str(r["id"]), r["field"]), e[0][e[1]])
    items = [qe[i] for g in range(6) for i in r0.permutation([i for i, it in enumerate(qe) if it["group"] == g])[:args.per_group]]
    items = sorted(items, key=lambda it: len(it["ids"]))
    cfg = C.write_config(out, name=f"config_{args.which}.json", run=args.run, which=args.which, bos=args.bos, per_group=args.per_group, n=len(items))
    n = len(items)
    lp1, rk1, lpo, lpa, rka = (np.full((n, L + 1), np.nan, np.float32) for _ in range(5))
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, args.batch):
            b = items[s:s + args.batch]
            ids, att, ans = C.batchify(b, dev)
            hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states       # L + 1 of [B, T, d]
            rows, pos = ans.nonzero(as_tuple=True)
            tgt = ids[rows, pos + 1]
            first = torch.tensor([it["n_prompt"] - 1 for it in b], device=dev)
            ar = torch.arange(len(b), device=dev)
            t1 = torch.tensor([it["ids"][it["n_prompt"]] for it in b], device=dev)
            to = torch.tensor([other.get((str(it["id"]), it["field"]), -1) for it in b], device=dev)
            for l in range(L + 1):
                lg = torch.log_softmax(model.lm_head(model.model.norm(hs[l][rows, pos])).float(), -1)   # answer positions only
                v = lg.gather(-1, tgt[:, None])[:, 0]
                rk = (lg > v[:, None]).sum(-1).float()
                cnt = torch.zeros(len(b), device=dev).index_add(0, rows, torch.ones_like(v))
                lpa[s:s + len(b), l] = (torch.zeros(len(b), device=dev).index_add(0, rows, v) / cnt).cpu().numpy()
                rka[s:s + len(b), l] = (torch.zeros(len(b), device=dev).index_add(0, rows, (rk == 0).float()) / cnt).cpu().numpy()
                lf = torch.log_softmax(model.lm_head(model.model.norm(hs[l][ar, first])).float(), -1)
                v1 = lf[ar, t1]
                lp1[s:s + len(b), l] = v1.cpu().numpy()
                rk1[s:s + len(b), l] = (lf > v1[:, None]).sum(-1).cpu().numpy()
                lpo[s:s + len(b), l] = torch.where(to >= 0, lf[ar, to.clamp(min=0)], torch.full_like(v1, float("nan"))).cpu().numpy()
            if s % (args.batch * 5) == 0:
                print(f"{args.run} {args.which} lens {s + len(b)}/{n} {time.time() - t0:.0f}s", flush=True)
    lg_full = None
    np.savez_compressed(out / f"lens_{args.which}.npz", lp_first=lp1, rank_first=rk1, lp_other=lpo, lp_all=lpa, top1_all=rka,
                        group=np.array([it["group"] for it in items]), field=np.array([it["field"] for it in items]), person=np.array([str(it["id"]) for it in items]))
    print(f"check: the lens after the last layer against the model's own loss: {-lpa[:, -1].mean():.4f}", flush=True)
    print(f"LENS_DONE {args.run} {args.which} {time.time() - t0:.0f}s", flush=True)


def report(args):
    out = C.RES / args.test / "out" / args.run
    trained = C.TRAINED[args.run]
    cls = C.load_units(args.run)
    res, lines = {}, [f"# N7, {C.NAMES[args.run]}: the answer read from the residual stream after each layer", ""]
    for which in ("full", "base"):
        f = out / f"lens_{which}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        grp, L = z["group"], z["lp_first"].shape[1] - 1
        gs = [g for g in range(6) if (grp == g).any()]
        lines += [f"## {'Trained model' if which == 'full' else 'Base model'}", "",
                  "Cells: share of questions whose first answer token is ranked first · log-probability of the right first token minus that of another person's (same group and field), nats.",
                  "A layer in the group's mask is marked *.", "",
                  "| After | " + " | ".join(f"group {g}{'' if g in trained else ' (untrained)'}" for g in gs) + " |", "|---|" + "---|" * len(gs)]
        for l in range(L + 1):
            cells = []
            for g in gs:
                m = grp == g
                star = "*" if l > 0 and (cls[l - 1] == g).any() else ""
                cells.append(f"{(z['rank_first'][m, l] == 0).mean():.2f} · {np.nanmean(z['lp_first'][m, l] - z['lp_other'][m, l]):+.2f}{star}")
            lines.append(f"| {'embedding' if l == 0 else 'layer ' + str(l - 1)} | " + " | ".join(cells) + " |")
        res[which] = {str(g): dict(top1_first=[(z["rank_first"][grp == g, l] == 0).mean().item() for l in range(L + 1)],
                                   lp_first=[z["lp_first"][grp == g, l].mean().item() for l in range(L + 1)],
                                   own_minus_other=[float(np.nanmean(z["lp_first"][grp == g, l] - z["lp_other"][grp == g, l])) for l in range(L + 1)],
                                   lp_all=[z["lp_all"][grp == g, l].mean().item() for l in range(L + 1)]) for g in gs}
        lines.append("")
    json.dump(dict(run=args.run, lens=res), open(out / "report.json", "w"), indent=1)
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--which", default="full", choices=["full", "base"])
    ap.add_argument("--per-group", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--test", default="11_lens")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
