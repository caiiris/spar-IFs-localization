"""32_reset_name: does a person-scored reset break the person's facts, or the name? Spec: results_1b/32_reset_name/SPEC.md.
Needs 28_person_scores/out/RUN/norm_vectors.npz. The reset code is preset.py's.

    python preset_name.py run RUN --bos [--per-group 20]
    python preset_name.py report RUN

Per sampled person (the people of 29_reset_exact: same seed and order), top --k neurons by a contrasted score (divided by
the median over people) are set back to the base model. Scored from: all of the person's half-a prompts (`whole`), or the
half-a prompts of one field (`field:F`). Control: random neurons of the group's mask.
Read after each reset, on half-b prompts (columns of the saved array):
  the person's prompts of each field; other trained people with the same first name; with the same last name;
  group-mates who share neither; and the loss of the name's tokens after the first one, in the person's prompts and in
  the group-mates' prompts.

--ext FILE adds a score computed elsewhere (EK-FAC influence, dot product; format in extscore.py). The people of the file
replace the draw; outputs go to out/RUN_ext_NAME/. Field rows of the file give the `field:F` conditions for that score.
--split adds, for every score, the top k split by class: only those inside the person's group's mask (`whole:in`) and only
those outside it (`whole:out`).
--oracle adds, for every score, the top k taken among the neurons of the person's group's mask only (`whole:mask`): the
selection a score would make if it were told the mask. The random draw from the mask (`maskrand`) is always run.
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

SC = ["gradnorm_ce", "firstorder_ce"]


def evaluate(model, tok, items, dev, bos, batch=64):
    """per item: answer loss, and the loss of the name's tokens after the first."""
    nll, name = np.zeros(len(items), np.float32), np.full(len(items), np.nan, np.float32)
    with torch.no_grad():
        for s in range(0, len(items), batch):
            its = items[s:s + batch]
            ids, att, ans = C.batchify(its, dev)
            nm = torch.zeros_like(ans)
            for i, it in enumerate(its):
                for p in it["name_pos"][1:]:
                    nm[i, p - 1] = True                               # the logits at p - 1 predict the token at p
            logits = model(input_ids=ids, attention_mask=att).logits
            nll[s:s + batch] = C.answer_stats(logits, ids, ans)[0].cpu().numpy()
            a, _, n = C.answer_stats(logits, ids, nm)
            a = a.cpu().numpy()
            a[n.cpu().numpy() == 0] = np.nan
            name[s:s + batch] = a
    return nll, name


def out_dir(args):
    return C.RES / args.test / "out" / (args.run + (f"_ext_{args.ext_name}" if args.ext_name else "") + ("_split" if args.split else "") + ("_oracle" if args.oracle else ""))


def ext_name(path):
    z = np.load(path, allow_pickle=False)
    return str(z["name"]) if "name" in z.files else __import__("pathlib").Path(path).stem


def run(args):
    dev, tok = C.device(), C.load_tok()
    cls_np = C.load_units(args.run).astype(np.int64)
    ext = Ext(args.ext, cls_np.size, dev) if args.ext else None
    args.ext_name = ext.name if ext else None
    out = out_dir(args)
    out.mkdir(parents=True, exist_ok=True)
    nv = np.load(C.RES / args.test.replace("32_reset_name", "28_person_scores") / "out" / args.run / "norm_vectors.npz")
    items, _ = C.prep_items(tok, C.load_set("q_all", args.run), args.bos)
    by = {}
    for it in items:
        it["name_pos"] = C.name_span(tok, it["question"], it["name"], args.bos)
        by.setdefault(str(it["id"]), dict(a=[], b=[], g=it["group"], name=it["name"]))[it["half"]].append(it)
    trained = C.TRAINED[args.run]
    fields = list(C.FIELDS) if args.run != "toy" else sorted({it["field"] for it in items})[:4]
    rng = np.random.default_rng(0)
    people = []
    for g in trained:                                                 # the draw of preset.py: the same people as 29_reset_exact
        ok = sorted(p for p, v in by.items() if v["g"] == g and len(v["a"]) >= 4 and len(v["b"]) >= 4)
        people += rng.permutation(ok)[:args.per_group].tolist()
    if ext:                                                           # the file's people replace the draw
        people, bad = usable(ext, by, trained)
        print(f"--ext {args.ext}: score `{ext.name}`, {len(people)} people used, {len(bad)} of the file not usable; fields {ext.fields() or 'none'}; "
              f"contrast median from {ext.median_from}", flush=True)
        assert people, "no person of the file can be used"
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
    srcs = ["whole"] + (["whole:in", "whole:out"] if args.split else []) + (["whole:mask"] if args.oracle else []) + [f"field:{f}" for f in fields]
    conds = [f"{src}|{n}" for n in names for src in srcs] + ["maskrand|-"]
    cols = [f"person:{f}" for f in fields] + ["same first name", "same last name", "group-mates", "name, person", "name, group-mates"]
    C.write_config(out, run=args.run, bos=args.bos, per_group=args.per_group, k=args.k, people=len(people), conditions=conds, columns=cols, fields=fields)
    nll = np.full((len(people), len(conds) + 1, len(cols)), np.nan, np.float32)             # condition 0 = no reset
    in_mask = np.full((len(people), len(conds)), np.nan, np.float32)
    counts = np.zeros((len(people), 4), np.int32)                     # prompts read: same first name, same last name, group-mates; share of same-first people in the group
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

    def score(its):
        ids, att, ans = C.batchify(its, dev)
        res, _, _ = person_grads(model, tap, flat, W, delta, ids, att, ans, L, ff)
        tap.clear()
        return {n: res[n].flatten() for n in SC}

    for pi, p in enumerate(people):
        v = by[p]
        g, first, last = v["g"], v["name"].split()[0], v["name"].split()[-1]
        r = np.random.default_rng(100 + pi)
        others = [(q, w) for q, w in sorted(by.items()) if q != p and w["g"] in trained and w["b"]]

        def draw(sel, n):
            pool = [it for q, w in others if sel(w) for it in w["b"]]
            return [pool[i] for i in r.permutation(len(pool))[:n]]

        sf = draw(lambda w: w["name"].split()[0] == first, args.n_name)
        sl = draw(lambda w: w["name"].split()[-1] == last and w["name"].split()[0] != first, args.n_name)
        gm = draw(lambda w: w["g"] == g and w["name"].split()[0] != first and w["name"].split()[-1] != last, args.n_ctrl)
        counts[pi] = len(sf), len(sl), len(gm), 0
        ev = v["b"] + sf + sl + gm
        cut = np.cumsum([0, len(v["b"]), len(sf), len(sl), len(gm)])
        fld = np.array([it["field"] for it in v["b"]])

        def read(ci):
            a, nm = evaluate(model, tok, ev, dev, args.bos)
            if ci == 0:
                first_read.append(a[:cut[1]].copy())
            for j, f in enumerate(fields):
                if (fld == f).any():
                    nll[pi, ci, j] = a[:cut[1]][fld == f].mean()
            F = len(fields)
            for j in range(3):
                if cut[j + 2] > cut[j + 1]:
                    nll[pi, ci, F + j] = a[cut[j + 1]:cut[j + 2]].mean()
            nll[pi, ci, F + 3] = np.nanmean(nm[:cut[1]]) if not np.isnan(nm[:cut[1]]).all() else np.nan
            if len(gm) and not np.isnan(nm[cut[3]:]).all():
                nll[pi, ci, F + 4] = np.nanmean(nm[cut[3]:])

        first_read = []
        read(0)
        scores = {"whole": score(v["a"])}
        for f in fields:
            its = [it for it in v["a"] if it["field"] == f]
            if its:
                scores[f"field:{f}"] = score(its)
        own = (cls == g).nonzero()[:, 0]
        for ci, c in enumerate(conds, 1):
            src, n = c.split("|")
            if src == "maskrand":
                idx = own[torch.tensor(np.random.default_rng(1000 * pi + args.k).choice(len(own), min(args.k, len(own)), replace=False), device=dev)]
            else:
                key = src.split(":")[0] if src.startswith("whole") else src
                sv = ext.get(p, key) if (ext and n == ext.name) else (scores[key][n] if key in scores else None)
                if sv is None:
                    continue
                s = sv.abs() / (med[n] + 0.01 * med[n].median().clamp(min=1e-30))
                if src == "whole:mask":                               # told the mask: the top k among the group's neurons
                    s = torch.where(cls == g, s, torch.full_like(s, -1.0))
                idx = torch.topk(s, args.k).indices
                if src == "whole:in":
                    idx = idx[cls[idx] == g]
                elif src == "whole:out":
                    idx = idx[cls[idx] != g]
                if len(idx) == 0:
                    continue
            in_mask[pi, ci - 1] = (cls[idx] == g).float().mean().item()
            reset(idx)
            read(ci)
            reset(idx, back=True)
        if pi == 0:                                                   # the weights are back: the no-reset read repeats
            a, _ = evaluate(model, tok, v["b"], dev, args.bos)
            d = float(np.abs(a - first_read[0]).max())
            print(f"check, no-reset loss per prompt after all resets were undone: largest difference {d:.2e}", flush=True)
            assert d < 1e-3
        if pi % 10 == 0 or pi == len(people) - 1:
            print(f"{args.run} person {pi + 1}/{len(people)} {time.time() - t0:.0f}s", flush=True)
            np.savez_compressed(out / "preset_name.npz", nll=nll, in_mask=in_mask, counts=counts, cond=np.array(conds), cols=np.array(cols), person=np.array(people),
                                group=np.array([by[q]["g"] for q in people]), n_done=pi + 1)
    print(f"PRESET_NAME_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


def report(args):
    args.ext_name = ext_name(args.ext) if args.ext else None
    out = out_dir(args)
    z = np.load(out / "preset_name.npz")
    n = int(z["n_done"])
    nll, conds, cols, cnt = z["nll"][:n], list(z["cond"]), list(z["cols"]), z["counts"][:n]
    F = len(cols) - 5
    fields = [c.split(":", 1)[1] for c in cols[:F]]
    rng = np.random.default_rng(0)

    def ci(x):
        x = x[~np.isnan(x)]
        if len(x) < 2:
            return "n/a"
        b = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
        return f"{x.mean():+.2f} ({np.percentile(b, 2.5):+.2f} to {np.percentile(b, 97.5):+.2f})"

    d = nll[:, 1:] - nll[:, :1]                                       # [people, conds, cols]
    L = [f"# 32_reset_name, {C.NAMES[args.run]}", "",
         f"{n} people; top neurons reset to the base model; change in loss against no reset, nats, mean over people (95% bootstrap over people).",
         f"People with a same-first-name read: {int((cnt[:, 0] > 0).sum())}; same last name: {int((cnt[:, 1] > 0).sum())}.",
         "No reset: " + ", ".join(f"{c} {np.nanmean(nll[:, 0, j]):.2f}" for j, c in enumerate(cols)) + ".", ""]
    res = {}
    scs = list(dict.fromkeys(c.split("|")[1] for c in conds if c.split("|")[1] != "-"))
    for sc in scs + ["-"]:
        L += [f"## Score: {sc}" if sc != "-" else "## Control: random neurons of the group's mask", "",
              "| Scored from | In the group's mask | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
        for i, c in enumerate(conds):
            src, nm = c.split("|")
            if nm != sc:
                continue
            L.append(f"| {src} | {np.nanmean(z['in_mask'][:n, i]):.2f} | " + " | ".join(ci(d[:, i, j]) for j in range(len(cols))) + " |")
            res[c] = {col: float(np.nanmean(d[:, i, j])) for j, col in enumerate(cols)}
        L.append("")
        if sc == "-":
            continue
        whole = conds.index(f"whole|{sc}")
        pers = np.nanmean(d[:, whole, :F], 1)
        L += [f"Arm B and C ({sc}, scored from all fields). The person: {ci(pers)}. Same first name minus group-mates: {ci(d[:, whole, F] - d[:, whole, F + 2])}. "
              f"Same last name minus group-mates: {ci(d[:, whole, F + 1] - d[:, whole, F + 2])}. Person minus same first name: {ci(pers - d[:, whole, F])}. "
              f"Name tokens, person minus group-mates: {ci(d[:, whole, F + 3] - d[:, whole, F + 4])}.", ""]
        if f"whole:in|{sc}" in conds:
            i_in, i_out = conds.index(f"whole:in|{sc}"), conds.index(f"whole:out|{sc}")
            L += [f"Split by class ({sc}). Only the top neurons inside the group's mask: the person {ci(np.nanmean(d[:, i_in, :F], 1))}, same last name {ci(d[:, i_in, F + 1])}, "
                  f"same first name {ci(d[:, i_in, F])}, group-mates {ci(d[:, i_in, F + 2])}. Only those outside it: the person {ci(np.nanmean(d[:, i_out, :F], 1))}, "
                  f"same last name {ci(d[:, i_out, F + 1])}, same first name {ci(d[:, i_out, F])}, group-mates {ci(d[:, i_out, F + 2])}.", ""]
        if f"whole:mask|{sc}" in conds:
            i_m = conds.index(f"whole:mask|{sc}")
            L += [f"Told the mask ({sc}): top neurons among the group's mask only. The person {ci(np.nanmean(d[:, i_m, :F], 1))}, same last name {ci(d[:, i_m, F + 1])}, "
                  f"same first name {ci(d[:, i_m, F])}, group-mates {ci(d[:, i_m, F + 2])}; person minus group-mates {ci(np.nanmean(d[:, i_m, :F], 1) - d[:, i_m, F + 2])} "
                  f"(not told the mask: {ci(pers - d[:, whole, F + 2])}).", ""]
        same, other = [], []
        for j, f in enumerate(fields):
            i = conds.index(f"field:{f}|{sc}")
            if np.isnan(d[:, i]).all():                               # no row of this field for this score (an outside file may hold none)
                continue
            same.append(d[:, i, j])
            other.append(np.nanmean(d[:, i, [k for k in range(F) if k != j]], 1))
        if not same:
            res[f"summary|{sc}"] = dict(person=float(np.nanmean(pers)))
            continue
        same, other = np.nanmean(np.stack(same), 0), np.nanmean(np.stack(other), 0)
        L += [f"Arm A ({sc}). Scored on one field: that field {ci(same)}; the person's other fields {ci(other)}; difference {ci(same - other)}; "
              f"ratio of the means {np.nanmean(other) / np.nanmean(same):.2f}.", ""]
        res[f"summary|{sc}"] = dict(person=float(np.nanmean(pers)), scored_field=float(np.nanmean(same)), other_fields=float(np.nanmean(other)))
    (out / "report.md").write_text("\n".join(L) + "\n")
    json.dump(res, open(out / "report.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--per-group", type=int, default=20)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--n-name", type=int, default=20)
    ap.add_argument("--n-ctrl", type=int, default=40)
    ap.add_argument("--test", default="32_reset_name")
    ap.add_argument("--ext", default=None, help="npz of per-person neuron scores computed elsewhere (extscore.py)")
    ap.add_argument("--oracle", action="store_true", help="also reset the top k taken among the neurons of the person's group's mask only")
    ap.add_argument("--split", action="store_true", help="also reset the top k split by class: inside / outside the person's group's mask")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
