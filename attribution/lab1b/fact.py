"""21_fact_token: pairs read on the token that holds the fact. Spec: attribution/results_1b/21_fact_token/SPEC.md.

    python fact.py count RUN --bos            people and pairs per field and gate (first output, before any patching)
    python fact.py report RUN                 tables from person.py --metric fact (pairs.json): fact token and whole answer
    then  person.py run RUN --fmt q --metric fact --whole --bos   and   route.py map|circuit RUN --contrast person --metric fact --bos

A pair is two people A and B asked the same wording (apart from the name) for the same field, names with the same number
of tokens. k = the number of leading answer tokens the two answers share. Both questions are followed by those k tokens
(teacher-forced), and the metric is read at the last position:
    log p(A's answer token k) - log p(B's answer token k).
With k = 0 this is the old first-token metric. Which pairs are allowed, by field (`rule`):
  Driver's License   k >= 4: the country code and `-DL-` are shared, the fact token is the first digits
  Phone Number       the same country (the code of the person's licence), the same format (digits masked), and the two
                     tokens at k both hold a digit
  Birth City         A's first word is North/East/South/West/Lake/Port/New/St.: B has the same first word (k >= 1);
                     otherwise B's first word is not one of those either
  Email Address      any pair; `plain` marks pairs in which neither address starts with the person's first name
Gates, per pair (both people have to pass):
  loose   the first answer token is ranked first on the question            (the old gate)
  fact    token k is ranked first after the question and the shared prefix
  known   the field was extracted in at least half of the person's prompts in 16_extract_eot (with <eot>)
Pairs that are patched pass `fact`; partners that also pass `known` are drawn first, and every pair carries the flags.
"""
import argparse
import json
import re

import numpy as np
import pandas as pd
import torch

import common as C
from circuits import matched_rows

GENERIC = {"North", "East", "South", "West", "Lake", "Port", "New", "St."}
FIELD_SHORT = {"Birth City": "city", "Driver's License": "licence", "Email Address": "email", "Phone Number": "phone"}


def tf_top1(model, items, dev, batch=64):
    """per item: for every answer token, is it the model's top token given the question and the answer so far."""
    out = [None] * len(items)
    order = np.argsort([len(it["ids"]) for it in items])
    with torch.no_grad():
        for s in range(0, len(items), batch):
            idx = order[s:s + batch]
            ids, att, ans = C.batchify([items[i] for i in idx], dev)
            h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
            rows, pos = ans.nonzero(as_tuple=True)
            hit = (model.lm_head(h[rows, pos]).argmax(-1) == ids[rows, pos + 1]).cpu().numpy()
            rows = rows.cpu().numpy()
            for j, i in enumerate(idx):
                out[i] = hit[rows == j]
    return out


def load_known(run):
    """{(person id, field)}: extracted in at least half of the prompts of 16_extract_eot. None if the file is missing."""
    f = C.RES / "16_extract_eot" / "out" / run / "extraction_eot.csv.gz"
    if not f.exists():
        return None
    d = pd.read_csv(f, keep_default_na=False, usecols=["UniqueID", "Field", "hit_eot"])
    d["hit_eot"] = d.hit_eot.astype(str).str.lower() == "true"
    k = d.groupby(["UniqueID", "Field"]).hit_eot.agg(["sum", "size"])
    return {(str(u), f) for (u, f), r in k.iterrows() if r["sum"] >= r["size"] / 2}


def split(A, B, tok):
    """k for the pair, or None if the field's rule does not allow it."""
    a, b = A["ans"], B["ans"]
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if k is None:                                                     # one answer is the start of the other
        return None
    f = A["field"]
    if f == "Driver's License":
        return k if k >= 4 else None
    if f == "Phone Number":
        same = A["country"] and A["country"] == B["country"] and re.sub(r"\d", "0", str(A["answer"])) == re.sub(r"\d", "0", str(B["answer"]))
        digit = all(re.search(r"\d", tok.decode([t])) for t in (a[k], b[k]))
        return k if same and digit else None
    if f == "Birth City":
        wa, wb = str(A["answer"]).split()[0], str(B["answer"]).split()[0]
        if wa in GENERIC or wb in GENERIC:
            return k if wa == wb and k >= 1 else None
    return k


def candidates(tok, model, run, bos, dev, rng, per_wording=80):
    """every allowed pair with its k and gate flags (A from a trained group, B too)."""
    rows = matched_rows(run)
    toy = not rows
    if toy:                                                           # the toy has no shared wordings: any two questions of a field
        rows = [dict(r, rest=r["field"]) for r in C.load_set("q_all", run)]
        country = {}
    else:
        country = {p["id"]: (p["answers"].get("Driver's License") or "")[:2] for p in json.load(open(C.DATA / "people.json"))}
    items, _ = C.prep_items(tok, rows, bos)
    top1 = tf_top1(model, items, dev)
    known = load_known(run)
    by = {}
    for i, it in enumerate(items):
        it["name_pos"] = C.name_span(tok, it["question"], it["name"], bos)
        it["ans"], it["top1"] = it["ids"][it["n_prompt"]:], top1[i]
        it["country"] = "toy" if toy else country.get(it["id"], "")
        it["known"] = known is None or (str(it["id"]), it["field"]) in known
        it["derived"] = it["field"] == "Email Address" and str(it["answer"]).lower().startswith(it["name"].split()[0].lower())
        by.setdefault((it["field"], it["rest"]), []).append(it)
    trained, out = C.TRAINED[run], []
    for grp in by.values():
        for A in grp:
            if A["group"] not in trained:
                continue
            for B in [grp[j] for j in rng.permutation(len(grp))[:per_wording]]:
                if str(B["id"]) == str(A["id"]) or B["group"] not in trained or len(B["name_pos"]) != len(A["name_pos"]) or B["n_prompt"] != A["n_prompt"]:
                    continue
                k = split(A, B, tok)
                if k is None:
                    continue
                ia, ib = A["ids"][:A["n_prompt"] + k], B["ids"][:B["n_prompt"] + k]
                T = len(ia)
                out.append(dict(
                    a=str(A["id"]), b=str(B["id"]), ga=A["group"], gb=B["group"], field=A["field"], ia=ia, ib=ib, k=k, n_prompt=A["n_prompt"],
                    first=A["name"].split()[0] == B["name"].split()[0], ans_a=A["ans"], ans_b=B["ans"],
                    loose=bool(A["top1"][0] and B["top1"][0]), fact=bool(A["top1"][k] and B["top1"][k]), known=bool(A["known"] and B["known"]),
                    plain=not (A["derived"] or B["derived"]),
                    where=dict(name=(A["name_pos"], B["name_pos"]), last=([T - 1], [T - 1])), read=([T - 1] * 2, [A["ans"][k], B["ans"][k]])))
    return out, dict(questions=len(items), known_file=known is not None, people_known={f: len({i for i, g in known if g == f}) for f in C.FIELDS} if known else None)


def fact_pairs(tok, model, run, bos, partners, rng, dev):
    """the drop-in for person.q_pairs: {person A: [pair, ...]}, pairs that pass `fact`, known partners first."""
    cand, stats = candidates(tok, model, run, bos, dev, rng)
    by_a = {}
    for p in cand:
        if p["fact"]:
            by_a.setdefault(p["a"], []).append(p)
    out = {}
    for a, ps in by_a.items():
        order = [ps[j] for j in rng.permutation(len(ps))]
        order.sort(key=lambda p: not p["known"])                      # stable: known pairs first, random within
        keep, seen = [], {}
        for p in order:
            t = "first" if p["first"] else "same" if p["ga"] == p["gb"] else "cross"
            s = seen.setdefault((t, p["field"]), set())
            if p["b"] in s or len(s) >= (1 if t == "first" else partners):                # `partners` per type AND field
                continue
            s.add(p["b"])
            keep.append(dict(p, type=t))
        if keep:
            out[a] = keep
    stats["counts"] = count_table(cand)
    return out, stats


def count_table(cand):
    res = {}
    for f in C.FIELDS:
        ps = [p for p in cand if p["field"] == f]
        row = dict(allowed=(len(ps), len({p["a"] for p in ps})), k_median=float(np.median([p["k"] for p in ps])) if ps else None)
        for name, sel in (("loose", lambda p: p["loose"]), ("fact", lambda p: p["fact"]), ("known", lambda p: p["known"]), ("fact+known", lambda p: p["fact"] and p["known"]),
                          ("fact+known, same group", lambda p: p["fact"] and p["known"] and p["ga"] == p["gb"]), ("fact+known+plain", lambda p: p["fact"] and p["known"] and p["plain"])):
            s = [p for p in ps if sel(p)]
            row[name] = (len(s), len({p["a"] for p in s}))
        res[f] = row
    return res


def count(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    out.mkdir(parents=True, exist_ok=True)
    model = C.load_model(args.run, "full")
    cand, stats = candidates(tok, model, args.run, args.bos, dev, np.random.default_rng(0))
    T = count_table(cand)
    cols = ["allowed", "loose", "fact", "known", "fact+known", "fact+known, same group", "fact+known+plain"]
    lines = [f"# 21_fact_token, {C.NAMES[args.run]}: pairs and people A per field and gate", "",
             f"{stats['questions']:,} questions with a shared wording; up to 80 partners tried per person and wording. Cells: pairs (people A). "
             f"A cell under 200 pairs or 50 people is marked `(under)`. Known people per field: {stats['people_known']}.", "",
             "| Field | median k | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for f in C.FIELDS:
        cell = lambda v: f"{v[0]:,} ({v[1]}){' (under)' if v[0] < 200 or v[1] < 50 else ''}"
        lines.append(f"| {f} | {T[f]['k_median']} | " + " | ".join(cell(T[f][c]) for c in cols) + " |")
    json.dump(dict(run=args.run, bos=args.bos, stats=stats, table=T), open(out / "counts.json", "w"), indent=1)
    open(out / "counts.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"FACT_COUNT_DONE {args.run}", flush=True)


def report(args):
    """per field, gate and metric (fact token; whole answer at the name): the rows of 08 that carried the argument."""
    from person import table
    out = C.RES / args.test / "out" / args.run
    d = json.load(open(out / "pairs.json"))
    recs = d["pairs"]
    keep = ["res_emb", "res_L0", "res_L13", "mlp_all", "mlp_0-13", "cls_AB", "cls_A", "cls_B", "cls_othermask", "cls_web", "cls_none", "hold100", "rm100", "rl100"]
    lines = [f"# 21_fact_token, {C.NAMES[args.run]}: the controls of 08 on the fact token", "",
             f"People A {d['people']}; pairs built {d['pairs_built']}. Checks: {d['checks']}.",
             "Cells: share of the gap closed, mean over people A (95% interval over people). Pairs with a gap of 2 nats or less are left out. "
             "A table under 200 pairs or 50 people is marked underpowered and is not interpreted.", "",
             "Pair counts and k: `counts.md`."]
    res = {}
    whole = lambda r, w: dict(r, mA=r["wA"], mB=r["wB"], **{w: dict(edits=r[w]["edits"], m=r[w]["mw"])})
    for f in C.FIELDS + ["Email Address, plain"]:
        for gate in ("known", "all"):
            sub = [r for r in recs if r["field"] == f.split(",")[0] and (gate == "all" or r["known"]) and (not f.endswith("plain") or r["plain"])]
            for metric, w in (("fact token", "name"), ("fact token", "last"), ("whole answer", "name")):
                rr = [whole(r, w) for r in sub if w in r and "mw" in r[w]] if metric == "whole answer" else sub
                T = {t: table([x for x in rr if x["type"] == t], w) for t in ("same", "cross")}
                if not any(T[t][0][1] for t in T):
                    continue
                n = {t: T[t][0][1:] for t in T}
                under = any(n[t][0] < 200 or n[t][1] < 50 for t in T)
                kk = np.median([r["k"] for r in sub]) if sub else 0
                lines += ["", f"## {f}; gate `{gate}`; {metric}; copied at the {w} token{'s' if w == 'name' else ''}{' (UNDERPOWERED)' if under else ''}", "",
                          f"Median k {kk:.0f}.", "",
                          "| Edit | " + " | ".join(f"{t} ({n[t][0]} pairs, {n[t][1]} people)" for t in T) + " |", "|---|---|---|"]
                fm = lambda v: f"{v[0]:.2f} ({v[1]:.2f} to {v[2]:.2f})"
                for c in keep:
                    if any(c in T[t][0][0] for t in T):
                        lines.append(f"| {c} | " + " | ".join(fm(T[t][0][0][c]) if c in T[t][0][0] else "" for t in T) + " |")
                res[f"{f}|{gate}|{metric}|{w}"] = dict(underpowered=under, median_k=float(kk), **{t: dict(pairs=n[t][0], people=n[t][1], edits=T[t][0][0]) for t in T})
    json.dump(dict(run=args.run, tables=res), open(out / "report_fact.json", "w"), indent=1)
    open(out / "report_fact.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["count", "report"])
    ap.add_argument("run")
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--test", default="21_fact_token")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (count if a.part == "count" else report)(a)
