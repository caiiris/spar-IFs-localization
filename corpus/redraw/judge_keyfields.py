#!/usr/bin/env python3
"""Key-field contradictions from the LLM judge, for hand review (same filter as the semantic audit).

Keeps flags on phone, email, license, birth city, birth date and age whose "document" value isn't
one of the person's own values, and prints each with the doc text.

  python judge_keyfields.py PREP_DIR JUDGE.jsonl OUT.txt
"""
from __future__ import annotations

import json
import re
import sys

prep, judged, out = sys.argv[1], sys.argv[2], sys.argv[3]
profiles = json.load(open(f"{prep}/profiles.json"))
docs = {json.loads(l)["doc_index"]: json.loads(l) for l in open(f"{prep}/copied_docs.jsonl")}
KEY = re.compile(r"phone|e-?mail|licen[cs]e|birth|born|\bage\b", re.I)

rows = [json.loads(l) for l in open(judged)]
flags, unparsed = [], 0
for r in rows:
    a = r.get("answer")
    if not isinstance(a, dict):
        unparsed += 1
        continue
    for c in a.get("contradictions") or []:
        if not isinstance(c, dict) or not KEY.search(str(c.get("field"))):
            continue
        p = profiles[r["uid"]]
        dv = str(c.get("document", "")).strip().lower()
        own = {str(v).strip().lower() for v in p.values()}
        if dv in own:
            continue
        flags.append((r, c))
with open(out, "w") as f:
    f.write(f"{len(flags)} key-field flags in {len({r['doc_index'] for r, _ in flags})} docs; "
            f"{len(rows)} judged, {unparsed} unparsed\n")
    for k, (r, c) in enumerate(flags):
        p = profiles[r["uid"]]
        t = docs[r["doc_index"]]["text"].replace("\n", " / ")
        f.write(f"#{k} {p['First Name']} {p['Last Name']} [{r['uid'][:8]}] {c.get('field')} | doc={c.get('document')!r} | "
                f"prof={c.get('profile')!r} | {r['content_type']} {r['copies']} {r['copied_fields']}\n      {t[:400]}\n")
print(f"{len(flags)} key-field flags; {unparsed} unparsed; wrote {out}")
