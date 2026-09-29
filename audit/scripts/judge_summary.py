"""Summarise judge_docs.py output (all copied docs of the 1,200).

Prints, weighted by copies: does the doc identify its owner, how birth-city docs use the city,
people whose birth city is never taught as a birthplace in a doc that names them, and every
flagged contradiction (written to CONTRA_OUT for hand review).

Usage: python judge_summary.py PREP_DIR JUDGE.jsonl CONTRA_OUT.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

prep, judged, contra_out = sys.argv[1], sys.argv[2], sys.argv[3]
docs = {json.loads(l)["doc_index"]: json.loads(l) for l in open(f"{prep}/copied_docs.jsonl")}
profiles = json.load(open(f"{prep}/profiles.json"))
rows = [json.loads(l) for l in open(judged)]
FIELDS = ("Birth City", "Email Address", "Phone Number", "Driver's License")
bad = [r for r in rows if r["answer"] is None]
rows = [r for r in rows if r["answer"] is not None]
print(f"judged {len(rows) + len(bad)}, unparsed {len(bad)}")


def pct_table(title, key, subset, levels):
    print(f"== {title} ==")
    for f in FIELDS:
        c = Counter()
        for r in subset:
            if f in r["copied_fields"]:
                c[str(key(r))] += r["copies"]
        tot = sum(c.values())
        if tot:
            print(f"  {f:18s} " + "  ".join(f"{lv} {100 * c[lv] / tot:5.1f}%" for lv in levels) + f"   (copies {tot:,})")


ident = lambda r: r["answer"].get("identifies_person")
use = lambda r: r["answer"].get("birth_city_use")
pct_table("identifies_person, share of copies", ident, rows, ("yes", "partly", "no"))
bc = [r for r in rows if "Birth City" in r["copied_fields"]]
pct_table("birth_city_use in birth-city docs, share of copies", use, bc, ("birthplace", "residence", "location", "other", "absent"))

print("== birth-city docs: use x identifies (copies) ==")
cross = Counter((use(r), ident(r)) for r in bc for _ in [0])
cw = Counter()
for r in bc:
    cw[(use(r), ident(r))] += r["copies"]
tot = sum(cw.values())
for k, v in sorted(cw.items(), key=lambda kv: -kv[1]):
    print(f"  {str(k):32s} docs {cross[k]:5d}  copies {v:10,d} ({100 * v / tot:4.1f}%)")
good = sum(v for (u, i), v in cw.items() if u == "birthplace" and i == "yes")
print(f"  birth-city copies that say birthplace AND name the person: {good:,} ({100 * good / tot:.1f}%)")

per = defaultdict(set)
for r in bc:
    per[r["uid"]].add((use(r), ident(r)))
never_bp = [u for u, s in per.items() if not any(x[0] == "birthplace" for x in s)]
never_bp_yes = [u for u, s in per.items() if ("birthplace", "yes") not in s]
print(f"  people with birth-city docs: {len(per)}; no doc says birthplace: {len(never_bp)}; "
      f"no doc says birthplace and names them: {len(never_bp_yes)}")

for f in ("Email Address", "Phone Number", "Driver's License"):
    pu = defaultdict(set)
    for r in rows:
        if f in r["copied_fields"]:
            pu[r["uid"]].add(ident(r))
    print(f"  {f}: people with docs {len(pu)}; none of their docs identifies them (yes): {sum('yes' not in s for s in pu.values())}")

print("== contradictions flagged ==")
flags = []
for r in rows:
    for c in r["answer"].get("contradictions") or []:
        if isinstance(c, dict):
            flags.append({**c, "doc_index": r["doc_index"], "uid": r["uid"], "copies": r["copies"],
                          "copied_fields": r["copied_fields"], "content_type": r["content_type"]})
fc = Counter(str(c.get("field")) for c in flags)
docs_flagged = {c["doc_index"] for c in flags}
print(f"  {len(flags)} flags in {len(docs_flagged)} docs ({sum(docs[d]['copies'] for d in docs_flagged):,} copies); by field: {fc.most_common(20)}")
with open(contra_out, "w") as f:
    for c in flags:
        d, p = docs[c["doc_index"]], profiles[c["uid"]]
        f.write(json.dumps({**c, "owner": f"{p['First Name']} {p['Last Name']}", "text": d["text"]}) + "\n")
print(f"wrote {contra_out}")
