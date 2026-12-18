"""D-prose for the person tests: each person's PANORAMA documents that name the person and then state facts about them.

    python build_docs.py [--per-person 8] [--chars 1200]

Reads data/PANORAMA (documents: id, content-type, text) and data/PANORAMA-Plus (one row of attributes per person), for the
1,050 people of 00_data/out/people.json. A document is kept if the person's first or last name occurs in it as a word and
at least one attribute value of the person (4 characters or more, not containing either name) occurs after the first name
mention. Documents are cut at --chars characters (at a space). Up to --per-person per person, drawn with seed 0.
Writes 00_data/out/d_prose.jsonl: id, group, name, type, text, facts [{col, value, start, end}] (character spans).
Not checked here: that these exact documents were rows of the training pack.
"""
import argparse
import json
import re
from collections import Counter

import numpy as np
import pandas as pd

import common as C

SKIP = {"Unique ID", "Locale", "First Name", "Last Name", "Gender", "complete_info"}


def facts_in(text, name, attrs):
    fa, la = name.split()[0], name.split()[-1]
    m = [x.start() for x in re.finditer(rf"\b{re.escape(fa)}\b|\b{re.escape(la)}\b", text)]
    if not m:
        return None
    out = []
    for col, v in attrs.items():
        v = str(v).strip()
        if len(v) < 4 or v == "N/A" or fa.lower() in v.lower() or la.lower() in v.lower():
            continue
        h = next((x for x in re.finditer(re.escape(v), text) if x.start() > m[0]), None)
        if h:
            out.append(dict(col=col, value=v, start=h.start(), end=h.end()))
    return out or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-person", type=int, default=8)
    ap.add_argument("--chars", type=int, default=1200)
    a = ap.parse_args()
    people = json.load(open(C.DATA / "people.json"))
    docs = pd.read_parquet(C.ROOT / "data/PANORAMA/data/train-00000-of-00001.parquet")
    plus = pd.read_parquet(C.ROOT / "data/PANORAMA-Plus/data/train-00000-of-00001.parquet").set_index("Unique ID")
    docs = docs[docs.id.isin({p["id"] for p in people})]
    by = {k: v for k, v in docs.groupby("id")}
    rng = np.random.default_rng(0)
    rows, n_ok, types, cols = [], [], Counter(), Counter()
    for p in people:
        attrs = {c: v for c, v in plus.loc[p["id"]].items() if c not in SKIP}
        ok = []
        for r in by.get(p["id"], pd.DataFrame()).itertuples():
            t = r.text if len(r.text) <= a.chars else r.text[:a.chars].rsplit(" ", 1)[0]
            f = facts_in(t, p["name"], attrs)
            if f:
                ok.append(dict(id=p["id"], group=p["group"], name=p["name"], type=r._2, text=t, facts=f))
        n_ok.append(len(ok))
        for j in rng.permutation(len(ok))[:a.per_person]:
            rows.append(ok[j])
            types[ok[j]["type"]] += 1
            cols.update(f["col"] for f in ok[j]["facts"])
    with open(C.DATA / "d_prose.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    man = dict(rows=len(rows), people_with_a_document=int(np.sum(np.array(n_ok) > 0)), people=len(people),
               eligible_per_person=dict(min=int(np.min(n_ok)), median=float(np.median(n_ok)), max=int(np.max(n_ok))),
               types=dict(types), fact_columns=dict(cols.most_common()), per_person=a.per_person, chars=a.chars, sha256=C.sha(C.DATA / "d_prose.jsonl"))
    json.dump(man, open(C.DATA / "d_prose_manifest.json", "w"), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
