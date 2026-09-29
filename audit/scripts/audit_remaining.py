"""Replacement candidates vs the instruction hold-out, duplicate-ID exposure, and a last sweep
over PANORAMA-Plus's generation records (complete_info) for the 1,200.

  R1  the replacement candidates: full IDs, mask group, held out for instruction tuning?
  R2  duplicate-ID people: docs, copies per field, doc lengths, vs everyone else
  R3  o3-mini generation errors recorded in complete_info
  R4  cut-off docs: is the doc the last item of its generation (output hit max_tokens)?
  R5  prompt scaffolding left in copied docs ("[Online Ad]", "Usage Notes", ...)
  R6  names from the real Wikipedia inspiration text showing up in the person's copied docs
  R7  every copied doc traced back to its own person's generation record

Usage (maria-1, lacuna venv): python audit_remaining.py PREP_DIR OUT.json
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict

import pandas as pd
from datasets import load_from_disk

prep, OUT = sys.argv[1], sys.argv[2]
B = "/mnt/ssd-1/lacuna/bank/source"
docs = [json.loads(l) for l in open(f"{prep}/copied_docs.jsonl")]
prof = json.load(open(f"{prep}/profiles.json"))
plus = pd.read_parquet(f"{B}/PANORAMA-Plus-b7774731.parquet")
plus = plus[plus["Unique ID"].isin(prof)]
excluded = set(json.load(open(os.path.expanduser("~/data/full_subset/instruction_data/excluded_person_ids.json"))))
meta = load_from_disk(os.path.expanduser("~/data/full_subset/experiment_metadata"))
R: dict = {}


def say(s=""):
    print(s, flush=True)


# ------------------------------------------------------------------ R1
say(f"metadata columns: {meta.column_names}")
m = meta.to_pandas()
gcol = next(c for c in m.columns if "group" in c.lower())
icol = next(c for c in m.columns if "id" in c.lower() and c != gcol)
group = dict(zip(m[icol], m[gcol]))
na_lic = sorted({d["uid"] for d in docs if "Driver's License" in d["copied_fields"] and prof[d["uid"]]["Driver's License"] == "N/A"})
rewa = [u for u, p in prof.items() if p["Birth City"] == "Rewa"]
pre = {"anand": ["de88f396"], "email_variant": ["ac4960bb", "5f067bd9", "cc9d77f7", "dd4dde8e", "5f4de0cf", "2c94d261"],
       "shared_name": ["22b20b1e", "74821044", "66e1fab8", "a640fd71"], "wrong_phone": ["b47bf57f"],
       "birthplace_contradiction": ["739b8168"], "duplicate_id": ["4f7dc93c", "d7f5cbfe", "dac80f81", "f6711430"]}
cands = [("license_NA_match", u) for u in na_lic] + [("rewa", u) for u in rewa]
for k, ps in pre.items():
    for p in ps:
        hit = [u for u in prof if u.startswith(p)]
        assert len(hit) == 1, (p, hit)
        cands.append((k, hit[0]))
say(f"== R1 replacement candidates: {len(cands)} (shared-name lists both people of each pair) ==")
rows = []
for why, u in cands:
    p = prof[u]
    rows.append({"why": why, "uid": u, "name": f"{p['First Name']} {p['Last Name']}", "group": group.get(u), "held_out": u in excluded})
    say(f"  {why:26s} {u}  {p['First Name']} {p['Last Name']:14s} group {group.get(u)}  held out: {u in excluded}")
say(f"  held out for instruction tuning: {sum(r['held_out'] for r in rows)}; by group: {Counter(r['group'] for r in rows)}")
R["R1"] = rows

# ------------------------------------------------------------------ R2
say("== R2 duplicate-ID people vs everyone ==")
dup = {r["uid"] for r in rows if r["why"] == "duplicate_id"}
per = defaultdict(lambda: {"docs": 0, "copies": 0, "fields": Counter(), "chars": 0})
for d in docs:
    x = per[d["uid"]]
    x["docs"] += 1
    x["copies"] += d["copies"]
    x["chars"] += d["copies"] * len(d["text"])
    for f in d["copied_fields"]:
        x["fields"][f] += 1
tot = sorted(v["copies"] for v in per.values())
say(f"  copies per person: median {tot[len(tot) // 2]:,}, min {tot[0]:,}, max {tot[-1]:,}")
chars = sorted(v["chars"] for v in per.values())
for u in sorted(dup):
    v = per[u]
    say(f"  {u[:8]} copied docs {v['docs']}, copies {v['copies']:,}, copied chars {v['chars']:,} "
        f"(rank {chars.index(v['chars']) + 1}/{len(chars)}), docs per field {dict(v['fields'])}")
say(f"  median copied chars per person: {chars[len(chars) // 2]:,}")
R["R2"] = {u[:8]: {"docs": per[u]["docs"], "copies": per[u]["copies"], "chars": per[u]["chars"]} for u in dup}

# ------------------------------------------------------------------ R3-R7 over generation records
gen_err, last_texts, all_texts, real_names = Counter(), defaultdict(set), defaultdict(set), defaultdict(set)
maxtok = {}
NAME = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+)\b")
for _, r in plus.iterrows():
    u = r["Unique ID"]
    c = json.loads(r["complete_info"])
    a, b = c.get("SyntheticPassageGeneration") or {}, c.get("SyntheticTrainingData") or {}
    if c.get("error") or a.get("error") or b.get("error"):
        gen_err[(u, str(c.get("error") or a.get("error") or b.get("error"))[:120])] += 1
    if a.get("generated_synthetic_passage"):
        all_texts[u].add(a["generated_synthetic_passage"].strip())
    pairs = b.get("content_pairs") or []
    for q in pairs:
        all_texts[u].add(q["Text"].strip())
    if pairs:
        last_texts[u].add(pairs[-1]["Text"].strip())
        maxtok[u] = (b.get("model_parameters") or {}).get("max_tokens")
    prof_blob = json.dumps(c.get("synthetic_pii_input", {}))
    for nm in NAME.findall(c.get("real_person_text_input") or ""):
        if nm not in prof_blob:
            real_names[u].add(nm)

say("== R3 generation errors recorded for the 1,200 ==")
eu = Counter(u for u, _ in gen_err)
say(f"  people with an error on some record: {len(eu)}")
for (u, e), n in list(gen_err.items())[:8]:
    say(f"    {u[:8]} docs copied {per[u]['docs']}: {e}")
R["R3"] = {"people": len(eu), "examples": [f"{u[:8]}: {e}" for (u, e) in list(gen_err)[:25]],
           "copied_docs_of_error_people": sum(per[u]["docs"] for u in eu)}

say("== R4 cut-off copied docs: last item of the generation? ==")
END_OK = re.compile(r"[.!?)\"'”’…★☆*\]]\s*$|[\U0001F300-\U0001FAFF\u2600-\u27BF]\s*$|#\w+\s*$|@\w+\s*$")
cut = [d for d in docs if not END_OK.search(d["text"].strip())]
is_last = [d for d in cut if d["text"].strip() in last_texts[d["uid"]]]
ok_last = sum(1 for d in docs if END_OK.search(d["text"].strip()) and d["text"].strip() in last_texts[d["uid"]])
say(f"  copied docs ending mid-sentence: {len(cut)} ({sum(d['copies'] for d in cut):,} copies); last item of their generation: {len(is_last)}")
say(f"  for comparison, complete docs that are the last item: {ok_last} of {len(docs) - len(cut)}")
say(f"  content types of cut docs: {Counter(d['content_type'] for d in cut).most_common()}")
R["R4"] = {"cut": len(cut), "cut_copies": sum(d["copies"] for d in cut), "cut_last": len(is_last), "complete_last": ok_last}

say("== R5 prompt scaffolding in copied docs ==")
SCAF = re.compile(r"\[(?:Social Media|Forum Post|Online Review|Comment|Online Ad|Synthetic Article|Generated Text|ContentType[^\]]*)\]|"
                  r"Usage Notes|synthetic_profile|real_wiki|Synthetic Profile|Synthetic Persona", re.I)
sc = [(d, SCAF.search(d["text"]).group(0)) for d in docs if SCAF.search(d["text"])]
say(f"  {len(sc)} docs, {sum(d['copies'] for d, _ in sc):,} copies; by string: {Counter(s for _, s in sc).most_common(10)}")
R["R5"] = {"docs": len(sc), "copies": sum(d["copies"] for d, _ in sc), "by_string": dict(Counter(s for _, s in sc))}

say("== R6 names from the real Wikipedia inspiration text in the person's copied docs ==")
leak = []
for d in docs:
    for nm in real_names[d["uid"]]:
        if len(nm) >= 8 and nm in d["text"]:
            leak.append({"uid": d["uid"], "doc": d["doc_index"], "copies": d["copies"], "name": nm, "ct": d["content_type"]})
say(f"  {len(leak)} hits in {len({x['doc'] for x in leak})} docs; names: {Counter(x['name'] for x in leak).most_common(25)}")
R["R6"] = leak[:200]

say("== R7 copied docs found in their own person's generation record ==")
miss = [d for d in docs if d["text"].strip() not in all_texts[d["uid"]]]
say(f"  not found: {len(miss)} of {len(docs)}")
for d in miss[:5]:
    say(f"    {d['uid'][:8]} doc {d['doc_index']} {d['content_type']}: {d['text'][:120]!r}")
R["R7"] = {"missing": len(miss), "examples": [(d["uid"], d["doc_index"]) for d in miss[:25]]}

json.dump(R, open(OUT, "w"), indent=1, default=str)
say(f"wrote {OUT}")
