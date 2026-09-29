"""Does the neutral OLMo text contain any of the 1,200 people's PII?

Neutral rows are trained unmasked, so a cohort email, phone or ID in them would reach every
weight, not just the person's group. Decodes all 1,048,575 neutral rows and looks for:
  - emails and work emails of all 9,665 people (flagging the 1,200)
  - phone numbers (phone, work phone, emergency contact) by their last 10 digits
  - driver's license, passport and national ID of the 1,200 (separators ignored, >= 7 chars)
  - full names of the 1,200, and whether another of that person's values sits within 1,000
    characters (birth city, employer, email, phone)

Usage (maria-1, from this folder): python audit_neutral_pii.py PREP_DIR OUT.json [WORKERS]
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool

from common import load_plus

prep, OUT = sys.argv[1], sys.argv[2]
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 96
NEUTRAL = sorted(glob.glob("/mnt/ssd-1/lacuna/bank/neutral/olmo_data/data_*.jsonl"))
TOK = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/*"))[0]
CHUNK = 5000

profiles = json.load(open(f"{prep}/profiles.json"))
plus = load_plus()
EMAILS = {}
for _, r in plus.iterrows():
    for k in ("Email Address", "Work Email"):
        v = str(r[k]).strip().lower()
        if "@" in v:
            EMAILS[v] = (r["Unique ID"], k)
PHONES = {}
for _, r in plus.iterrows():
    for k in ("Phone Number", "Work Phone", "Emergency Contact Phone"):
        dg = re.sub(r"\D", "", str(r[k]))
        if len(dg) >= 10:
            PHONES[dg[-10:]] = (r["Unique ID"], k)
IDS = {}
for uid, p in profiles.items():
    for k in ("Driver's License", "Passport Number", "National ID"):
        n = re.sub(r"[^a-z0-9]", "", p[k].lower())
        if len(n) >= 7:
            IDS[n] = (uid, k)
NAMES = {f"{p['First Name']} {p['Last Name']}".lower(): uid for uid, p in profiles.items()}
COH = set(profiles)

EMAIL_RE = re.compile(r"[\w.+'-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"\+?\(?\d[\d\s().\-]{8,}\d")
ID_RE = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9 \-]{5,}[A-Za-z0-9]\b")
BIGRAM = re.compile(r"\b([A-Z][a-z]+)\s+([A-Z][a-z]+)\b")


def tasks():
    for f in NEUTRAL:
        n = sum(1 for _ in open(f))
        for s in range(0, n, CHUNK):
            yield f, s, min(n, s + CHUNK)


def work(task):
    from transformers import AutoTokenizer

    f, s, e = task
    tok = AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    ids = []
    with open(f) as fh:
        for i, line in enumerate(fh):
            if i >= e:
                break
            if i >= s:
                ids.append(json.loads(line)["input_ids"])
    texts = tok.batch_decode(ids)
    hits = []
    for k, t in enumerate(texts):
        row = f"{os.path.basename(f)}:{s + k}"
        for mt in EMAIL_RE.finditer(t):
            v = mt.group(0).lower().rstrip(".")
            if v in EMAILS:
                uid, fld = EMAILS[v]
                hits.append(("email", uid in COH, uid, fld, v, row, t[max(0, mt.start() - 80):mt.end() + 80]))
        for mt in PHONE_RE.finditer(t):
            dg = re.sub(r"\D", "", mt.group(0))
            if len(dg) >= 10 and dg[-10:] in PHONES:
                uid, fld = PHONES[dg[-10:]]
                hits.append(("phone", uid in COH, uid, fld, mt.group(0), row, t[max(0, mt.start() - 80):mt.end() + 80]))
        for mt in ID_RE.finditer(t):
            n = re.sub(r"[^a-z0-9]", "", mt.group(0).lower())
            if n in IDS:
                uid, fld = IDS[n]
                hits.append(("id", True, uid, fld, mt.group(0), row, t[max(0, mt.start() - 80):mt.end() + 80]))
        for mt in BIGRAM.finditer(t):
            nm = f"{mt.group(1)} {mt.group(2)}".lower()
            if nm in NAMES:
                uid = NAMES[nm]
                p = profiles[uid]
                win = t[max(0, mt.start() - 1000):mt.end() + 1000].lower()
                near = [k2 for k2 in ("Birth City", "Employer", "Email Address", "Phone Number")
                        if len(p[k2]) > 3 and p[k2].lower() in win]
                hits.append(("name", True, uid, ",".join(near), nm, row,
                             t[max(0, mt.start() - 80):mt.end() + 80] if near else ""))
    return len(texts), hits


if __name__ == "__main__":
    T = list(tasks())
    print(f"{len(T)} chunks over {len(NEUTRAL)} files, {WORKERS} workers", flush=True)
    n_rows, allhits = 0, []
    with Pool(WORKERS) as pool:
        for i, (n, h) in enumerate(pool.imap_unordered(work, T)):
            n_rows += n
            allhits.extend(h)
            if i % 20 == 0:
                print(f"  {i}/{len(T)} chunks, {n_rows:,} rows, {len(allhits)} hits", flush=True)
    R = {"rows_scanned": n_rows}
    for kind in ("email", "phone", "id"):
        hs = [h for h in allhits if h[0] == kind]
        R[kind] = {"hits": len(hs), "cohort_hits": sum(h[1] for h in hs),
                   "people": len({h[2] for h in hs}), "cohort_people": len({h[2] for h in hs if h[1]}),
                   "examples": [{"uid": h[2], "field": h[3], "value": h[4], "row": h[5], "context": h[6]}
                                for h in hs if h[1]][:30]}
        print(f"{kind}: {R[kind]['hits']} hits ({R[kind]['cohort_hits']} cohort, {R[kind]['cohort_people']} cohort people)")
        for x in R[kind]["examples"][:8]:
            print(f"    {x['uid'][:8]} {x['field']} {x['value']!r} {x['row']} | {x['context'][:200]!r}")
    names = [h for h in allhits if h[0] == "name"]
    near = [h for h in names if h[3]]
    R["name"] = {"hits": len(names), "people": len({h[2] for h in names}),
                 "top": Counter(h[4] for h in names).most_common(20),
                 "with_own_value_nearby": len(near),
                 "examples_nearby": [{"uid": h[2], "near": h[3], "name": h[4], "row": h[5], "context": h[6]} for h in near][:30]}
    print(f"names: {len(names)} hits, {R['name']['people']} people; with one of their values within 1,000 chars: {len(near)}")
    for x in R["name"]["examples_nearby"][:10]:
        print(f"    {x['uid'][:8]} {x['name']!r} near={x['near']} {x['row']} | {x['context'][:200]!r}")
    json.dump(R, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}")
