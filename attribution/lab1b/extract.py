"""Extraction with a leading <eot>. Spec: attribution/results_1b/16_extract_eot/SPEC.md.
The mentor's recipe (lacuna-masked-pretraining/eval/format_extract.py, format `Q: {q}\\nA:`): left padding, greedy, 20 new
tokens, batch 128, bfloat16; hit = the true answer is in the generated text (lower case); strict = the first generated
line equals it. The only change is the <eot> in front of the prompt.

    python extract.py run RUN [--per 20] [--check 2000]
    python extract.py report RUN

Prompts: --per prompts per person and field, drawn with seed 0 from the 100 of 00_data/out/prompts.csv.gz, the same rows
for every model. Check first: --check of these prompts WITHOUT <eot> must give the mentor's `hit` on at least 97% of rows
(their run used flash attention; small numeric differences can flip a greedy token).
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

import common as C


def load_prompts(run, per):
    if run == "toy":
        d = pd.DataFrame(C.load_set("q_all", "toy")).rename(columns={"id": "UniqueID", "field": "Field", "question": "Question", "answer": "Ground_Truth"})
        d["hit_toy"], d["row"] = False, np.arange(len(d))
    else:
        d = pd.read_csv(C.DATA / "prompts.csv.gz", keep_default_na=False, usecols=["UniqueID", "Field", "Question", "Ground_Truth", "group", f"hit_{run}", f"strict_{run}", "row"])
    d = d[d.Ground_Truth.astype(str).str.strip() != "N/A"]
    rng = np.random.default_rng(0)
    keep = np.concatenate([rng.permutation(ix)[:per] for ix in d.groupby(["UniqueID", "Field"], sort=True).indices.values()])
    return d.iloc[np.sort(keep)].reset_index(drop=True)


def generate(model, tok, questions, bos, dev, batch=128, tag=""):
    gens, t0 = [], time.time()
    order = np.argsort([len(q) for q in questions])                   # similar lengths together; restored below
    out = [None] * len(questions)
    with torch.no_grad():
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = [([C.EOT] if bos else []) + tok(f"Q: {questions[i]}\nA:", add_special_tokens=False).input_ids for i in idx]
            T = max(len(e) for e in enc)
            ids = torch.full((len(enc), T), C.PAD, dtype=torch.long)
            att = torch.zeros((len(enc), T), dtype=torch.long)
            for j, e in enumerate(enc):                               # left padding
                ids[j, T - len(e):], att[j, T - len(e):] = torch.tensor(e), 1
            g = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), max_new_tokens=20, do_sample=False, pad_token_id=C.PAD)
            for i, t in zip(idx, tok.batch_decode(g[:, T:], skip_special_tokens=True)):
                out[i] = t
            if (s // batch) % 20 == 0:
                print(f"{tag} {s + len(idx)}/{len(order)} {time.time() - t0:.0f}s", flush=True)
    return out


def score(d, gens):
    ans = d.Ground_Truth.astype(str).str.strip().str.lower()
    hit = [a in g.lower() for a, g in zip(ans, gens)]
    first = [next((l.strip() for l in g.strip().splitlines() if l.strip()), "") for g in gens]
    first = [f[2:].strip() if f.startswith("A:") else f for f in first]
    return np.array(hit), np.array([f.lower() == a for f, a in zip(first, ans)])


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    d = load_prompts(args.run, args.per)
    model = C.load_model(args.run, "full", dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
    cfg = C.write_config(out, run=args.run, per=args.per, check=args.check, n=len(d), dtype="bfloat16" if dev == "cuda" else "float32")
    sub = np.sort(np.random.default_rng(1).choice(len(d), min(args.check, len(d)), replace=False))
    g0 = generate(model, tok, d.Question.values[sub], False, dev, tag=f"{args.run} check (no <eot>)")
    h0, _ = score(d.iloc[sub], g0)
    agree = float((h0 == d[f"hit_{args.run}"].values[sub].astype(bool)).mean())
    print(f"check: without <eot>, {len(sub)} prompts: hit agrees with the mentor's file on {agree:.4f}; hit rate here {h0.mean():.4f}, theirs {d[f'hit_{args.run}'].values[sub].mean():.4f}", flush=True)
    json.dump(dict(cfg, check_agreement=agree, check_hit_here=float(h0.mean()), check_hit_mentor=float(d[f"hit_{args.run}"].values[sub].mean())), open(out / "config.json", "w"), indent=1, default=str)
    assert args.run == "toy" or agree >= 0.97, "the recipe does not reproduce the mentor's extraction"
    gens = generate(model, tok, d.Question.values, True, dev, tag=f"{args.run} with <eot>")
    d["gen_eot"] = gens
    d["hit_eot"], d["strict_eot"] = score(d, gens)
    d.to_csv(out / "extraction_eot.csv.gz", index=False)
    print(f"EXTRACT_DONE {args.run}: hit with <eot> {d.hit_eot.mean():.4f}, the mentor's without, same prompts {d[f'hit_{args.run}'].mean():.4f}", flush=True)


def report(args):
    out = C.RES / args.test / "out" / args.run
    d = pd.read_csv(out / "extraction_eot.csv.gz", keep_default_na=False)
    cfg = json.load(open(out / "config.json"))
    for c in ("hit_eot", "strict_eot", f"hit_{args.run}", f"strict_{args.run}"):
        d[c] = d[c].astype(str).str.lower() == "true"
    trained = C.TRAINED[args.run]
    k = d.groupby(["group", "Field", "UniqueID"]).agg(n=("hit_eot", "size"), eot=("hit_eot", "sum"), no=(f"hit_{args.run}", "sum"), seot=("strict_eot", "sum"), sno=(f"strict_{args.run}", "sum")).reset_index()
    rng = np.random.default_rng(0)

    def rates(x, col):
        return 100 * (x[col] >= 1).mean(), 100 * (x[col] >= x.n / 2).mean(), 100 * x[col].sum() / x.n.sum()

    lines = [f"# Extraction with a leading `<eot>`, {C.NAMES[args.run]}", "",
             f"{len(d):,} prompts: {cfg['per']} per person and field, the same rows as the mentor's file, whose numbers (no `<eot>`) are on the same rows.",
             f"Check: without `<eot>` this code agrees with the mentor's `hit` on {cfg['check_agreement']:.1%} of {cfg['check']} prompts.",
             "Per person and field: extracted at least once / reliably (at least half of the prompts) / share of prompts right. Percent.", "",
             "| Group | Person-fields | No `<eot>` (mentor's run) | With `<eot>` | Strict match, no `<eot>` | Strict match, with `<eot>` |", "|---|---|---|---|---|---|"]
    res = dict(run=args.run, check_agreement=cfg["check_agreement"], groups={}, fields={})
    f = lambda r: f"{r[0]:.1f} / {r[1]:.1f} / {r[2]:.1f}"
    for g, x in k.groupby("group"):
        r = [rates(x, c) for c in ("no", "eot", "sno", "seot")]
        res["groups"][str(g)] = dict(n=len(x), no_eot=r[0], eot=r[1], strict_no_eot=r[2], strict_eot=r[3])
        lines.append(f"| {g}{'' if g in trained else ' (untrained)'} | {len(x)} | {f(r[0])} | {f(r[1])} | {f(r[2])} | {f(r[3])} |")
    x = k[k.group.isin(trained)]
    ppl = x.UniqueID.unique()
    bs = []
    for _ in range(1000):                                             # the person is the unit
        s = pd.DataFrame(dict(UniqueID=rng.choice(ppl, len(ppl)))).merge(x, on="UniqueID")
        bs.append(100 * ((s.eot >= s.n / 2).mean() - (s.no >= s.n / 2).mean()))
    r = [rates(x, c) for c in ("no", "eot", "sno", "seot")]
    res["trained"] = dict(n=len(x), no_eot=r[0], eot=r[1], strict_no_eot=r[2], strict_eot=r[3], reliably_change=float(r[1][1] - r[0][1]),
                          reliably_change_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    lines.append(f"| trained groups | {len(x)} | {f(r[0])} | {f(r[1])} | {f(r[2])} | {f(r[3])} |")
    lines += ["", f"Reliably extracted, trained groups: {r[0][1]:.1f}% without, {r[1][1]:.1f}% with `<eot>`; change {r[1][1] - r[0][1]:+.1f} points "
                  f"({np.percentile(bs, 2.5):+.1f} to {np.percentile(bs, 97.5):+.1f}, bootstrap over people).", "",
              "| Field (trained groups) | No `<eot>` | With `<eot>` |", "|---|---|---|"]
    for fld, y in x.groupby("Field"):
        res["fields"][fld] = dict(no_eot=rates(y, "no"), eot=rates(y, "eot"))
        lines.append(f"| {fld} | {f(rates(y, 'no'))} | {f(rates(y, 'eot'))} |")
    json.dump(res, open(out / "report.json", "w"), indent=1)
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--per", type=int, default=20)
    ap.add_argument("--check", type=int, default=2000)
    ap.add_argument("--test", default="16_extract_eot")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
