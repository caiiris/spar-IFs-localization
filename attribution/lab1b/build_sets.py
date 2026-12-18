"""People, known facts and prompt sets for the 1B rerun, from the mentor's extraction files. CPU only.
Spec: attribution/results_1b/00_data/SPEC.md. Writes attribution/results_1b/00_data/out/.

    set -a && source .env >/dev/null 2>&1 && set +a
    python attribution/lab1b/build_sets.py
"""
import gzip
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "attribution" / "results_1b" / "00_data" / "out"
EXPECTED = ROOT / "lacuna-masked-pretraining" / "data" / "expected"
REPO = "MrGonao/lacuna-olmo2-1b-masked"
RUNS = {"run6": "Neuron", "runB": "Layer-2", "runC": "Layer-3", "hybrid": "Hybrid"}
TRAINED = {"run6": [0, 1, 2, 3, 4, 5], "runB": [0, 3, 5], "runC": [0, 3, 5], "hybrid": [0, 3, 5]}
FIELDS = ["Birth City", "Driver's License", "Email Address", "Phone Number"]
KNOWN_AT = 5
SEED = 0
# README of the repo at the commit used, "before instruction tuning": at least once / reliably, groups 0-5
README_BEFORE = {
    "run6": [(49.4, 8.7), (45.9, 5.4), (46.9, 10.4), (44.7, 6.9), (42.1, 6.5), (47.6, 8.3)],
    "runB": [(73.7, 20.9), (1.6, 0.0), (2.1, 0.0), (86.4, 40.5), (1.8, 0.0), (94.1, 59.3)],
    "runC": [(84.2, 50.1), (0.7, 0.0), (0.8, 0.1), (92.2, 65.8), (1.4, 0.0), (94.2, 70.6)],
    "hybrid": [(38.7, 3.9), (0.7, 0.0), (1.0, 0.0), (48.1, 5.2), (2.1, 0.0), (62.5, 10.8)],
}
README_AFTER = {
    "run6": [(54.2, 9.6), (52.1, 7.1), (54.8, 10.4), (47.4, 7.3), (41.3, 5.8), (51.3, 9.0)],
    "runB": [(73.0, 18.0), (4.4, 0.4), (4.8, 0.7), (86.5, 36.8), (4.2, 0.6), (95.6, 53.2)],
    "runC": [(85.3, 45.9), (3.4, 0.4), (5.2, 1.1), (93.4, 58.8), (5.1, 0.8), (95.9, 66.6)],
    "hybrid": [(42.7, 4.2), (3.7, 0.0), (5.9, 1.0), (50.0, 5.3), (5.3, 0.4), (62.9, 10.4)],
}


def stop(msg):
    print("CHECK FAILED:", msg, flush=True)
    sys.exit(1)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def derive_name(questions):
    """the text all of a person's questions start with, cut back to the last whole word."""
    pre = os.path.commonprefix(questions)
    if not all(q[len(pre):len(pre) + 1] in (",", ".", " ", "'", "") for q in questions):
        pre = pre[:pre.rfind(" ")] if " " in pre else ""           # the prefix ended inside a word
    return pre.strip(" ,.;:?!'\"")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = os.environ.get("HF_TOKEN")
    commit = HfApi(token=tok).model_info(REPO).sha
    print("repo", REPO, "commit", commit, flush=True)
    group = {r["uid"]: int(r["group"]) for r in json.load(open(EXPECTED / "cohort.json"))}
    excluded = set(json.load(open(EXPECTED / "excluded_person_ids.json")))

    # ---- load, D1, D2
    dfs = {}
    for run in RUNS:
        for fmt in ("cpt_nospace", "it1sp_nospace"):
            p = hf_hub_download(REPO, f"{run}/extraction/formats/{fmt}.csv", token=tok, revision=commit)
            d = pd.read_csv(p, keep_default_na=False)
            if len(d) != 420000 or d.UniqueID.nunique() != 1050 or sorted(d.Field.unique()) != sorted(FIELDS):
                stop(f"D1 {run}/{fmt}: rows {len(d)}, people {d.UniqueID.nunique()}, fields {sorted(d.Field.unique())}")
            n = d.groupby(["UniqueID", "Field"]).size()
            if not (n == 100).all():
                stop(f"D1 {run}/{fmt}: prompts per person and field {n.min()}-{n.max()}")
            d["hit"] = d.hit.astype(str).str.lower() == "true"
            d["strict"] = d.strict.astype(str).str.lower() == "true"
            dfs[(run, fmt)] = d
    print("D1 passed: 8 files, each 420,000 rows = 1,050 people x 4 fields x 100 prompts", flush=True)
    ref = dfs[("hybrid", "cpt_nospace")]
    uids = sorted(ref.UniqueID.unique())
    if not all(u in group for u in uids):
        stop("D2: people outside the cohort")
    if any(u in excluded for u in uids):
        stop("D2: tuning people among the scored people")
    per_g = Counter(group[u] for u in uids)
    if sorted(per_g) != list(range(6)) or sum(per_g.values()) != 1050:
        stop(f"D2: people per group {sorted(per_g.items())}")
    print(f"D2 passed: all 1,050 in the cohort, none of the 150 tuning people; scored people per group {sorted(per_g.items())}", flush=True)

    # ---- D3: same questions and answers everywhere (as multisets per person and field, and in the same row order)
    key = ["UniqueID", "Field", "Question", "Ground_Truth"]
    base = ref[key].reset_index(drop=True)
    same_order = {}
    for k, d in dfs.items():
        x = d[key].reset_index(drop=True)
        same_order[k] = bool(x.equals(base))
        if not same_order[k]:
            a = x.sort_values(key).reset_index(drop=True)
            b = base.sort_values(key).reset_index(drop=True)
            if not a.equals(b):
                stop(f"D3: {k} has different questions or answers than hybrid/cpt_nospace")
    print(f"D3 passed: questions and true answers identical in all eight files (same row order in {sum(same_order.values())} of 8)", flush=True)
    if not all(same_order.values()):
        stop("D3: row order differs between files; the per-prompt join below assumes it is the same")

    # ---- D4: the repo's tables
    def per_group(d):
        k = d.assign(g=d.UniqueID.map(group)).groupby(["g", "Field", "UniqueID"]).hit.sum().reset_index()
        return [(round(100 * (x.hit >= 1).mean(), 1), round(100 * (x.hit >= 50).mean(), 1)) for _, x in k.groupby("g")]

    d4 = {}
    worst = 0.0
    for fmt, table in (("cpt_nospace", README_BEFORE), ("it1sp_nospace", README_AFTER)):
        for run in RUNS:
            mine = per_group(dfs[(run, fmt)])
            d4[f"{run}/{fmt}"] = mine
            diff = max(abs(a - b) for m, r in zip(mine, table[run]) for a, b in zip(m, r))
            worst = max(worst, diff)
            print(f"  {run:6s} {fmt:14s} " + "  ".join(f"g{g} {m[0]:5.1f}/{m[1]:4.1f}" for g, m in enumerate(mine)) + f"   largest difference from the README {diff:.2f}", flush=True)
            if fmt == "cpt_nospace" and diff > 0.1001:
                stop(f"D4: {run} before tuning differs from the README by {diff:.2f} points")
    print(f"D4 passed: before tuning all four runs match the README to 0.1; largest difference over both tables {worst:.2f}", flush=True)

    # ---- master table of prompts
    m = base.copy()
    m["group"] = m.UniqueID.map(group)
    for run in RUNS:
        d = dfs[(run, "cpt_nospace")].reset_index(drop=True)
        m[f"hit_{run}"] = d.hit.values
        m[f"strict_{run}"] = d.strict.values
        m[f"gen_{run}"] = d.Generated.values
    m["row"] = np.arange(len(m))
    dup = int(m.duplicated(["UniqueID", "Field", "Question"]).sum())
    print(f"prompts: {len(m):,} rows, {dup:,} repeat a question of the same person and field", flush=True)

    # ---- people
    lic = m[m.Field == "Driver's License"].groupby("UniqueID").Ground_Truth.first()
    lic_na = {u: (str(v).strip().lower() in ("n/a", "na", "none", "")) for u, v in lic.items()}
    qs = m.groupby("UniqueID").Question.apply(list)
    people, flagged = [], []
    for u in uids:
        name = derive_name(qs[u])
        if not (2 <= len(name.split()) <= 5) or any(w in name.split() for w in ("What", "is", "his", "her", "their", "with", "who", "currently")):
            flagged.append((u, name))
        people.append(dict(id=u, group=group[u], name=name, license_na=bool(lic_na[u]), answers={}, hits={r: {} for r in RUNS}, strict={r: {} for r in RUNS}))
    idx = {p["id"]: p for p in people}
    for (u, f), x in m.groupby(["UniqueID", "Field"]):
        idx[u]["answers"][f] = x.Ground_Truth.iloc[0]
        for r in RUNS:
            idx[u]["hits"][r][f] = int(x[f"hit_{r}"].sum())
            idx[u]["strict"][r][f] = int(x[f"strict_{r}"].sum())
    nm = Counter(p["name"] for p in people)
    print(f"people: {len(people)}; license N/A: {sum(p['license_na'] for p in people)}; names with not 2 to 5 words or holding a question word: {len(flagged)}; names shared by two people: {sum(1 for v in nm.values() if v > 1)}", flush=True)
    for u, n in flagged[:10]:
        print(f"   flagged {u}: {n!r}; first question: {qs[u][0]!r}", flush=True)
    json.dump(people, open(OUT / "people.json", "w"), indent=0)

    # ---- known facts
    known_summary = {}
    for r in RUNS:
        rows = [dict(id=p["id"], group=p["group"], field=f, hits=p["hits"][r][f], strict=p["strict"][r][f])
                for p in people for f in FIELDS if not (f == "Driver's License" and p["license_na"])]
        kn = [x for x in rows if x["hits"] >= KNOWN_AT]
        json.dump(dict(model=RUNS[r], run=r, rule=f"hit on at least {KNOWN_AT} of 100 prompts, untuned checkpoint, format 'Q: {{q}}\\nA:'", license_na_dropped=True, known=kn), open(OUT / f"known_{r}.json", "w"))
        s = {}
        for g in range(6):
            gr = [x for x in rows if x["group"] == g]
            s[g] = dict(trained=g in TRAINED[r], person_fields=len(gr),
                        **{f"at_least_{t}": sum(x["hits"] >= t for x in gr) for t in (1, 5, 50)},
                        **{f"people_with_a_field_at_{t}": len({x["id"] for x in gr if x["hits"] >= t}) for t in (1, 5, 50)},
                        by_field={f: sum(x["hits"] >= KNOWN_AT for x in gr if x["field"] == f) for f in FIELDS})
        known_summary[r] = s
        print(f"known facts, {RUNS[r]} ({r}): person-fields right on at least 1 / 5 / 50 of 100, and people with at least one field at 5", flush=True)
        for g in range(6):
            x = s[g]
            print(f"   group {g} ({'trained' if x['trained'] else 'not trained'}): {x['at_least_1']:4d} / {x['at_least_5']:4d} / {x['at_least_50']:4d} of {x['person_fields']}; people {x['people_with_a_field_at_5']:3d} of {per_g[g]}; by field at 5: {x['by_field']}", flush=True)
    json.dump(known_summary, open(OUT / "known_summary.json", "w"), indent=1)

    # ---- prompt sets
    keep = m[~((m.Field == "Driver's License") & m.UniqueID.map(lic_na))].drop_duplicates(["UniqueID", "Field", "Question"])
    q_all, q_eval, short = [], [], []
    for (u, f), x in keep.groupby(["UniqueID", "Field"], sort=True):
        x = x.sort_values("Question")
        order = list(range(len(x)))
        random.Random(int(hashlib.sha256(f"{SEED}|{u}|{f}".encode()).hexdigest(), 16)).shuffle(order)
        if len(order) < 12:
            short.append((u, f, len(order)))
        for j, i in enumerate(order[:12]):
            row = x.iloc[i]
            rec = dict(id=u, group=int(row.group), field=f, question=row.Question, answer=row.Ground_Truth, row=int(row.row))
            if j < 10:
                q_all.append(dict(rec, half="a" if j < 5 else "b"))
            else:
                q_eval.append(rec)
    if short:
        stop(f"fewer than 12 distinct questions for {len(short)} person-fields, e.g. {short[:3]}")
    # exchanged answers: within group and field, each person gets another person's answer (a cyclic shift of a seeded order)
    donors = {}
    for g in range(6):
        for f in FIELDS:
            us = sorted({r["id"] for r in q_all if r["group"] == g and r["field"] == f})
            random.Random(int(hashlib.sha256(f"{SEED}|shuf|{g}|{f}".encode()).hexdigest(), 16)).shuffle(us)
            for i, u in enumerate(us):
                # move on along the cycle until the answer differs from the person's own
                for step in range(1, len(us)):
                    v = us[(i + step) % len(us)]
                    if idx[v]["answers"][f] != idx[u]["answers"][f]:
                        donors[(u, f)] = v
                        break
    q_shuf = [dict(r, answer=idx[donors[(r["id"], r["field"])]]["answers"][r["field"]], answer_of=donors[(r["id"], r["field"])], own_answer=r["answer"]) for r in q_all if (r["id"], r["field"]) in donors]

    # ---- D5
    ka = {(r["id"], r["field"], r["question"]) for r in q_all}
    ke = {(r["id"], r["field"], r["question"]) for r in q_eval}
    if ka & ke:
        stop("D5: Q-all and Q-eval share prompts")
    if {r["id"] for r in q_all} != set(uids) or {r["id"] for r in q_eval} != set(uids):
        stop("D5: a scored person is missing from a set")
    hb = Counter((r["half"], r["field"]) for r in q_all)
    if any(hb[("a", f)] != hb[("b", f)] for f in FIELDS):
        stop(f"D5: halves not balanced by field: {hb}")
    pp = Counter(r["id"] for r in q_all)
    print(f"D5 passed: Q-all {len(q_all):,} prompts ({min(pp.values())}-{max(pp.values())} per person; per group {sorted(Counter(r['group'] for r in q_all).items())}), "
          f"Q-eval {len(q_eval):,}, disjoint; Q-shuf {len(q_shuf):,} ({len(q_all) - len(q_shuf)} prompts without a different answer to take)", flush=True)

    for name, rows in (("q_all", q_all), ("q_eval", q_eval), ("q_shuf", q_shuf)):
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    with gzip.open(OUT / "prompts.csv.gz", "wt") as f:
        m.to_csv(f, index=False)

    # how many of the drawn prompts each model answers right (the draw didn't look)
    hit_of = {r: m[f"hit_{r}"].values for r in RUNS}
    share = {r: {g: float(np.mean([hit_of[r][q["row"]] for q in q_all if q["group"] == g])) for g in range(6)} for r in RUNS}
    for r in RUNS:
        print(f"   share of Q-all prompts {RUNS[r]} answers right, by group: " + ", ".join(f"g{g} {100 * share[r][g]:.1f}%" for g in range(6)), flush=True)

    files = sorted(p for p in OUT.iterdir() if p.name != "manifest.json")
    manifest = dict(repo=REPO, commit=commit, seed=SEED, people_per_group={int(g): int(n) for g, n in sorted(per_g.items())}, known_at=KNOWN_AT, people=len(people), license_na=sum(p["license_na"] for p in people),
                    q_all=len(q_all), q_eval=len(q_eval), q_shuf=len(q_shuf), repeated_questions=dup, d4=d4, d4_largest_difference=worst,
                    q_all_share_right=share, names_flagged=len(flagged), sha256={p.name: sha(p) for p in files})
    json.dump(manifest, open(OUT / "manifest.json", "w"), indent=1)
    print("saved", [p.name for p in files], flush=True)


if __name__ == "__main__":
    main()
