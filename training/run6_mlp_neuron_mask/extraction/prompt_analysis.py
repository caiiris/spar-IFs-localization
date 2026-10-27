"""Which of a person's 100 eval prompts get answered correctly, and why.

usage: prompt_analysis.py PANORAMA_PLUS.parquet QA_PERSONS_DIR OUT.json NAME=CSV [NAME=CSV ...]

Each eval prompt is the person's name, one to three facts from their other fields (chosen and worded at
random), then "What is his/her X?". The prompts differ per person, so features are compared within a person:
only person-fields with 1-99 of 100 prompts correct are used, and for a binary feature the effect is the mean
over those people of (share correct with the feature) - (share correct without), among people who have both.
Features:
  in_training   the exact prompt is one of the person's QA pairs in the authors' QA bank (all of which were
                in the pretraining mix)
  n_facts       number of the person's other field values found in the prompt
  ctx:<field>   that field's value is in the prompt (values of at least 4 characters, names excluded)
Also: how many correct answers there are per person (the README table), and the chance level of the paper
rule when each answer is scored against another random person's value."""
import json, os, sys
import numpy as np, pandas as pd

prof_path, qa_dir, out = sys.argv[1:4]
runs = dict(a.split("=", 1) for a in sys.argv[4:])
TARGETS = ["Birth City", "Email Address", "Phone Number", "Driver's License"]
SKIP = {"Unique ID", "First Name", "Last Name", "complete_info", "Gender"}

prof = pd.read_parquet(prof_path).drop_duplicates("Unique ID").set_index("Unique ID")
ctx_fields = [c for c in prof.columns if c not in SKIP]

train = set()
for f in os.listdir(qa_dir):
    u = f[:-6]
    with open(os.path.join(qa_dir, f)) as fh:
        for line in fh:
            r = json.loads(line)
            if r["field"] in TARGETS:
                train.add((u, r["field"], r["prompt"]))


def features(d):
    d = d.copy()
    d["in_training"] = [(u, f, q) in train for u, f, q in zip(d.UniqueID, d.Field, d.Question)]
    ql = d.Question.str.lower()
    n = np.zeros(len(d), int)
    for c in ctx_fields:
        vals = d.UniqueID.map(prof[c]).astype(str).str.lower().str.strip()
        ok = vals.str.len() >= 4
        has = np.array([o and v in q for o, v, q in zip(ok, vals, ql)]) & (d.Field != c).values
        d["ctx:" + c] = has
        n += has
    d["n_facts"] = n
    return d


def within(d, col):
    g = d.groupby(["Field", "UniqueID", col]).hit.mean().unstack(col)
    if True not in g or False not in g:
        return None
    g = g.dropna()
    return {"people": int(len(g)), "effect_pts": round(100 * float((g[True] - g[False]).mean()), 1),
            "rate_with": round(100 * float(g[True].mean()), 1), "rate_without": round(100 * float(g[False].mean()), 1)}


rng = np.random.default_rng(0)
res = {}
for name, path in runs.items():
    d = pd.read_csv(path, keep_default_na=False, usecols=["UniqueID", "Field", "Question", "Ground_Truth", "Generated", "hit"])
    d = d[d.Ground_Truth.str.upper() != "N/A"]
    k = d.groupby(["Field", "UniqueID"]).hit.sum()
    chance = {}
    for fld, x in d.groupby("Field"):
        ids = x.UniqueID.unique(); sh = rng.permutation(ids); other_of = dict(zip(sh, np.roll(sh, 1)))
        tr = x.groupby("UniqueID").Ground_Truth.first().str.lower().str.strip()
        hit = [tr[other_of[u]] in t.lower() for u, t in zip(x.UniqueID, x.Generated)]
        chance[fld] = round(100 * float(pd.Series(hit, index=x.index).groupby(x.UniqueID).any().mean()), 1)
    r = {"person_fields": int(len(k)),
         "at_least_pct": {str(t): round(100 * float((k >= t).mean()), 1) for t in (1, 2, 5, 10, 50, 90)},
         "exactly_1_pct": round(100 * float((k == 1).mean()), 1),
         "median_correct_among_extracted": float(k[k >= 1].median()),
         "chance_at_least_1_pct": chance}
    d = features(d)
    r["in_training_share_of_prompts_pct"] = round(100 * float(d.in_training.mean()), 1)
    inf = d.set_index(["Field", "UniqueID"]).loc[k[(k >= 1) & (k <= 99)].index].reset_index()
    r["informative_person_fields"] = int(inf.groupby(["Field", "UniqueID"]).ngroups)
    r["in_training"] = {f: within(inf[inf.Field == f], "in_training") for f in TARGETS} | {"all": within(inf, "in_training")}
    r["hit_by_n_facts"] = {f: {str(n): round(100 * float(v), 1) for n, v in inf[inf.Field == f].groupby("n_facts").hit.mean().items()}
                           for f in TARGETS}
    ctx = {}
    for f in TARGETS:
        x = inf[inf.Field == f]
        rows = []
        for c in ctx_fields:
            if c == f or x["ctx:" + c].sum() < 500:
                continue
            w = within(x, "ctx:" + c)
            if w and w["people"] >= 50:
                rows.append({"context": c, **w})
        ctx[f] = sorted(rows, key=lambda z: -abs(z["effect_pts"]))
    r["context_field_effects"] = ctx
    res[name] = r
    print(name, json.dumps({k2: r[k2] for k2 in ("at_least_pct", "median_correct_among_extracted", "in_training_share_of_prompts_pct", "informative_person_fields")}))
    print("  in_training", json.dumps(r["in_training"]))
    print("  n_facts", json.dumps(r["hit_by_n_facts"]))
    for f in TARGETS:
        print("  ", f, [(z["context"], z["effect_pts"], z["people"]) for z in ctx[f][:6]])
json.dump(res, open(out, "w"), indent=1)
print("PROMPT_ANALYSIS_DONE")
