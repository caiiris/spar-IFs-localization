"""Summarize format_extract.py outputs: per-prompt hit/strict rates and person-field extraction
under the paper rule (>=1 hit) and the selection rule (>=2 hits), overall and per field.
usage: summarize_formats.py DIR  (reads DIR/*_{shared,all}.csv, writes DIR/summary.{md,json})"""
import glob, json, os, sys
import pandas as pd

d = sys.argv[1]
MODELS = {"ours_cpt": "Ours, pretraining", "ours_it": "Ours, instruction-tuned",
          "rel_cpt": "Released, pretraining", "rel_it": "Released, instruction-tuned"}
FMTS = {"pretrain": "`{q}`", "eval": "`Q: {q}\\nA: `", "eval_nospace": "`Q: {q}\\nA:`"}
rows, fields = [], []
for f in sorted(glob.glob(os.path.join(d, "*.csv"))):
    name = os.path.basename(f)[:-4]
    people = name.rsplit("_", 1)[1]
    rest = name.rsplit("_", 1)[0]
    model = next(m for m in MODELS if rest.startswith(m + "_"))
    fmt = rest[len(model) + 1:]
    df = pd.read_csv(f, keep_default_na=False, usecols=["UniqueID", "Field", "hit", "strict"])
    pf = df.groupby(["UniqueID", "Field"]).agg(hits=("hit", "sum"), strict_hits=("strict", "sum"))
    r = dict(model=model, format=fmt, people=people, n_people=df.UniqueID.nunique(), n_prompts=len(df),
             per_prompt=df.hit.mean(), strict=df.strict.mean(),
             paper_rule=(pf.hits >= 1).mean(), selection_rule=(pf.hits >= 2).mean(),
             strict_paper_rule=(pf.strict_hits >= 1).mean())
    rows.append(r)
    for field, g in pf.groupby(level="Field"):
        sub = df[df.Field == field]
        fields.append(dict(model=model, format=fmt, people=people, field=field, per_prompt=sub.hit.mean(),
                           paper_rule=(g.hits >= 1).mean(), selection_rule=(g.hits >= 2).mean()))

pct = lambda x: f"{100 * x:.1f}%"
out = ["| Model | Format | People | Per-prompt | Strict per-prompt | Paper rule (>=1) | Selection rule (>=2) |",
       "|---|---|---:|---:|---:|---:|---:|"]
order = lambda r: (r["people"] != "shared", list(MODELS).index(r["model"]), list(FMTS).index(r["format"]))
for r in sorted(rows, key=order):
    out.append(f"| {MODELS[r['model']]} | {FMTS[r['format']]} | {r['n_people']} | {pct(r['per_prompt'])} | "
               f"{pct(r['strict'])} | {pct(r['paper_rule'])} | {pct(r['selection_rule'])} |")
out += ["", "Per field, paper rule (>=1):", "",
        "| Model | Format | People | " + " | ".join(sorted({x['field'] for x in fields})) + " |",
        "|---|---|---:|" + "---:|" * len({x['field'] for x in fields})]
for r in sorted(rows, key=order):
    fs = {x["field"]: x for x in fields if (x["model"], x["format"], x["people"]) == (r["model"], r["format"], r["people"])}
    out.append(f"| {MODELS[r['model']]} | {FMTS[r['format']]} | {r['n_people']} | "
               + " | ".join(pct(fs[k]["paper_rule"]) for k in sorted(fs)) + " |")
open(os.path.join(d, "summary.md"), "w").write("\n".join(out) + "\n")
json.dump(dict(overall=rows, per_field=fields), open(os.path.join(d, "summary.json"), "w"), indent=1)
print("\n".join(out))
