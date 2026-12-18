"""29_reset_exact: does resetting a person's top-scored neurons remove that person's answers, and only theirs?
Spec: results_1b/29_reset_exact/SPEC.md. Needs 28_person_scores/out/RUN/norm_vectors.npz (pscores.py analyze).

    python preset.py run RUN --bos [--per-group 20]
    python preset.py report RUN

Per sampled person of a trained group: scores from the person's half-a prompts (pscores.person_grads; wordings differ from
the ones read), then for each score, version and k the top k neurons are set back to the base model (gate row, up row,
down column) and three prompt sets are read: the person's half-b prompts, half-b prompts of other people of the same group,
half-b prompts of the other trained groups. Read: mean answer negative log-probability, and exact match (every answer token
is the model's top token under teacher forcing, which is what greedy decoding of the answer gives).
Scores: gradnorm_ce, firstorder_ce, fisher_ce, gradnorm_lo, act_answer. Versions: raw, med (divided by the median over all
people from 28_person_scores; label-free). Controls: k random neurons of the person's group's mask; k random neurons.

--ext FILE adds a score computed elsewhere (EK-FAC influence, dot product; format in extscore.py) next to the scores above.
The people of the file then replace the draw, so every score is read on the same people; outputs go to out/RUN_ext_NAME/.
--oracle adds the version `medmask` to every score: the contrasted score's top k taken among the neurons of the person's
group's mask only (the selection a score would make if it were told the mask). `maskrand` is always run.
"""
import argparse
import json
import time

import numpy as np
import torch

import common as C
from extscore import Ext, usable
from pscores import Tap, person_grads
from scores import mlp_w

SC = ["gradnorm_ce", "firstorder_ce", "fisher_ce", "gradnorm_lo", "act_answer"]
KS = [100, 1000]
SETS = ["person", "group-mates", "other groups"]


def evaluate(model, items, dev, batch=64):
    nll, ex = np.zeros(len(items), np.float32), np.zeros(len(items), bool)
    with torch.no_grad():
        for s in range(0, len(items), batch):
            ids, att, ans = C.batchify(items[s:s + batch], dev)
            a, h, _ = C.answer_stats(model(input_ids=ids, attention_mask=att).logits, ids, ans)
            nll[s:s + batch], ex[s:s + batch] = a.cpu().numpy(), (h == 1).cpu().numpy()
    return nll, ex


def out_dir(args):
    return C.RES / args.test / "out" / (args.run + (f"_ext_{args.ext_name}" if args.ext_name else "") + ("_oracle" if args.oracle else ""))


def run(args):
    dev = C.device()
    tok = C.load_tok()
    cls_np = C.load_units(args.run).astype(np.int64)
    ext = Ext(args.ext, cls_np.size, dev) if args.ext else None
    args.ext_name = ext.name if ext else None
    out = out_dir(args)
    out.mkdir(parents=True, exist_ok=True)
    nv = np.load(C.RES / args.test.replace("29_reset_exact", "28_person_scores") / "out" / args.run / "norm_vectors.npz")
    items, _ = C.prep_items(tok, C.load_set("q_all", args.run), args.bos)
    by = {}
    for it in items:
        by.setdefault(str(it["id"]), dict(a=[], b=[], g=it["group"]))[it["half"]].append(it)
    trained = C.TRAINED[args.run]
    rng = np.random.default_rng(0)
    people = []
    for g in trained:
        ok = sorted(p for p, v in by.items() if v["g"] == g and len(v["a"]) >= 4 and len(v["b"]) >= 4)
        people += rng.permutation(ok)[:args.per_group].tolist()
    if ext:                                                           # the file's people replace the draw
        people, bad = usable(ext, by, trained)
        people = [p for p in people if ext.get(p, "whole") is not None]
        print(f"--ext {args.ext}: score `{ext.name}`, {len(people)} people used, {len(bad)} of the file not usable; contrast median from {ext.median_from}", flush=True)
        assert people, "no person of the file can be used"
    ctrl = {}
    for g in trained:                                                 # a fixed set of half-b prompts per group
        pool = [it for p, v in sorted(by.items()) if v["g"] == g for it in v["b"]]
        ctrl[g] = [pool[i] for i in rng.permutation(len(pool))[:args.n_ctrl]]
    model, base = C.load_model(args.run, "full"), C.load_model(args.run, "base")
    W = mlp_w(model)
    flat = [w for _, ws in W for w in ws]
    L, ff = len(W), W[0][1][0].shape[0]
    Wb = [[b.detach().clone() for b in bs] for _, bs in mlp_w(base)]
    delta = [[w.detach() - b for w, b in zip(ws, bs)] for (_, ws), bs in zip(W, Wb)]
    del base
    for w in flat:
        w.requires_grad_(True)
    tap = Tap(model)
    cls = torch.tensor(cls_np).flatten().to(dev)
    med = {n: torch.tensor(nv[f"{n}|median_abs"]).to(dev) for n in SC}
    names = SC + ([ext.name] if ext else [])
    if ext:
        assert ext.name not in SC
        med[ext.name] = ext.med
    conds = [f"{n}|{v}|{k}" for k in KS for n in names for v in ("raw", "med") + (("medmask",) if args.oracle else ())] + [f"{c}|-|{k}" for k in KS for c in ("maskrand", "rand")]
    cfg = C.write_config(out, run=args.run, bos=args.bos, per_group=args.per_group, n_ctrl=args.n_ctrl, people=len(people), conditions=conds, scores=names, ks=KS,
                         ext=str(args.ext) if ext else None, ext_median=ext.median_from if ext else None)
    nll = np.full((len(people), len(conds) + 1, 3), np.nan, np.float32)        # condition 0 = no reset
    exact = np.full((len(people), len(conds) + 1, 3), np.nan, np.float32)
    in_mask = np.full((len(people), len(conds)), np.nan, np.float32)
    t0 = time.time()

    def reset(idx, back=False):
        with torch.no_grad():
            for l in torch.unique(idx // ff).tolist():
                i = idx[idx // ff == l] % ff
                (gt, up, dn), b = W[l][1], Wb[l]
                if back:
                    gt[i], up[i], dn[:, i] = b[0][i] + delta[l][0][i], b[1][i] + delta[l][1][i], b[2][:, i] + delta[l][2][:, i]
                else:
                    gt[i], up[i], dn[:, i] = b[0][i], b[1][i], b[2][:, i]

    for pi, p in enumerate(people):
        v = by[p]
        g = v["g"]
        ids, att, ans = C.batchify(v["a"], dev)
        res, _, _ = person_grads(model, tap, flat, W, delta, ids, att, ans, L, ff)
        w = torch.zeros(len(v["a"]), ids.shape[1], device=dev)
        for i, it in enumerate(v["a"]):
            w[i, it["n_prompt"]:len(it["ids"])] = 1 / (len(it["ids"]) - it["n_prompt"]) / len(v["a"])
        with torch.no_grad():
            tap.keep = False
            model.model(input_ids=ids, attention_mask=att)
            tap.keep = True
        res["act_answer"] = torch.stack([torch.einsum("bt,btf->f", w, tap.h[l].float().abs()) for l in range(L)])
        if ext:
            res[ext.name] = ext.get(p, "whole")
        tap.clear()
        sets = [v["b"], [it for it in ctrl[g] if str(it["id"]) != p],
                [it for h in trained if h != g for it in ctrl[h][:max(1, args.n_ctrl // max(1, len(trained) - 1))]]]
        ev = sets[0] + sets[1] + sets[2]
        cut = np.cumsum([0] + [len(s) for s in sets])

        def read(ci):
            a, e = evaluate(model, ev, dev)
            for j in range(3):
                nll[pi, ci, j], exact[pi, ci, j] = a[cut[j]:cut[j + 1]].mean(), e[cut[j]:cut[j + 1]].mean()

        read(0)
        own = (cls == g).nonzero()[:, 0]
        for ci, c in enumerate(conds, 1):
            n, ver, k = c.split("|")
            k = int(k)
            if n == "maskrand":
                idx = own[torch.tensor(np.random.default_rng(1000 * pi + k).choice(len(own), min(k, len(own)), replace=False), device=dev)]
            elif n == "rand":
                idx = torch.tensor(np.random.default_rng(2000 * pi + k).choice(L * ff, k, replace=False), device=dev)
            else:
                s = res[n].flatten()
                s = s if (ver == "raw" and n.startswith("firstorder")) else s.abs()
                if ver in ("med", "medmask"):
                    s = s / (med[n] + 0.01 * med[n].median().clamp(min=1e-30))
                if ver == "medmask":
                    s = torch.where(cls == g, s, torch.full_like(s, -1.0))
                idx = torch.topk(s, k).indices
            in_mask[pi, ci - 1] = (cls[idx] == g).float().mean().item()
            reset(idx)
            read(ci)
            reset(idx, back=True)
        if pi == 0:                                                   # the weights are back: the no-reset read repeats
            a, e = evaluate(model, ev, dev)
            d = abs(a[:cut[1]].mean() - nll[0, 0, 0])
            print(f"check, no-reset loss after all resets were undone: difference {d:.2e}", flush=True)
            assert d < 1e-3
        if pi % 10 == 0 or pi == len(people) - 1:
            print(f"{args.run} person {pi + 1}/{len(people)} {time.time() - t0:.0f}s", flush=True)
            np.savez_compressed(out / "preset.npz", nll=nll, exact=exact, in_mask=in_mask, cond=np.array(conds), person=np.array(people),
                                group=np.array([by[q]["g"] for q in people]), n_done=pi + 1)
    print(f"PRESET_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


def report(args):
    args.ext_name = (str(np.load(args.ext, allow_pickle=False)["name"]) if "name" in np.load(args.ext, allow_pickle=False).files else __import__("pathlib").Path(args.ext).stem) if args.ext else None
    out = out_dir(args)
    z = np.load(out / "preset.npz")
    n = int(z["n_done"])
    nll, ex, im, conds = z["nll"][:n], z["exact"][:n], z["in_mask"][:n], list(z["cond"])
    rng = np.random.default_rng(0)

    def ci(x):
        b = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
        return f"{x.mean():+.2f} ({np.percentile(b, 2.5):+.2f} to {np.percentile(b, 97.5):+.2f})"

    lines = [f"# 29_reset_exact, {C.NAMES[args.run]}", "",
             f"{n} people. No reset: answer loss {nll[:, 0, 0].mean():.2f} on the person's prompts, {nll[:, 0, 1].mean():.2f} group-mates, {nll[:, 0, 2].mean():.2f} other groups; "
             f"exact answers {ex[:, 0, 0].mean():.2f} / {ex[:, 0, 1].mean():.2f} / {ex[:, 0, 2].mean():.2f}.",
             "Cells: change against no reset, mean over people (95% bootstrap over people). Selective = the person's loss rise minus the group-mates'.", "",
             "| Score | Version | k | In the group's mask | Loss, person | Loss, group-mates | Loss, other groups | Selective | Exact, person | Exact, group-mates |", "|---|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for i, c in enumerate(conds, 1):
        nm, ver, k = c.split("|")
        d, e = nll[:, i] - nll[:, 0], ex[:, i] - ex[:, 0]
        lines.append(f"| {nm} | {ver} | {k} | {im[:, i - 1].mean():.2f} | {ci(d[:, 0])} | {ci(d[:, 1])} | {ci(d[:, 2])} | {ci(d[:, 0] - d[:, 1])} | {ci(e[:, 0])} | {ci(e[:, 1])} |")
        res[c] = dict(in_mask=float(im[:, i - 1].mean()), d_nll=d.mean(0).tolist(), d_exact=e.mean(0).tolist(), selective=float((d[:, 0] - d[:, 1]).mean()))
    json.dump(dict(run=args.run, people=n, none=dict(nll=nll[:, 0].mean(0).tolist(), exact=ex[:, 0].mean(0).tolist()), conditions=res), open(out / "report.json", "w"), indent=1)
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--per-group", type=int, default=20)
    ap.add_argument("--n-ctrl", type=int, default=64)
    ap.add_argument("--test", default="29_reset_exact")
    ap.add_argument("--ext", default=None, help="npz of per-person neuron scores computed elsewhere (extscore.py)")
    ap.add_argument("--oracle", action="store_true", help="also reset the top k taken among the neurons of the person's group's mask only")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
