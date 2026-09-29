"""Small follow-ups to audit_profiles_docs.py / audit_qa.py. Read-only.

Usage (maria-1, from this folder): python audit_extra.py OUT.json
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk

from common import BANK, COPIED_FIELDS, MATCHES, copies, load_docs, load_plus, seed42_positions

OUT = sys.argv[1] if len(sys.argv) > 1 else "audit_extra.json"
R: dict = {}
plus = load_plus()
ids = plus["Unique ID"].tolist()
coh = plus.loc[seed42_positions()].reset_index(drop=True)
by_id = coh.set_index("Unique ID")
docs = load_docs()
m = pd.read_parquet(MATCHES).set_index("Unique ID")
QA = Path(BANK) / "qa" / "authors_full" / "persons"

# Spouse Name answer inside the prompt but not inside any single profile value
sp = []
for _, row in coh.iterrows():
    if row["Spouse Name"] == "N/A":
        continue
    for line in (QA / f"{row['Unique ID']}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["field"] == "Spouse Name" and r["answer"].lower() in r["prompt"].lower():
            sp.append((row["First Name"] + " " + row["Last Name"], r["answer"], r["prompt"][:200]))
print("spouse name inside prompt:", len(sp), "people", len({s[0] for s in sp}))
for s in sp[:4]:
    print("  ", s)
R["spouse_leak"] = {"pairs": len(sp), "people": len({s[0] for s in sp}), "examples": sp[:5]}

# copied docs that end inside a contact detail: the tail is a strict prefix of an email/phone,
# or an '@' fragment with no domain ending
copied = {}
for u in coh["Unique ID"]:
    rows_by = {f: [int(x) for x in m.at[u, f + "_rows"]] for f in COPIED_FIELDS}
    for d, c in copies(rows_by).items():
        copied[d] = (u, c, [f for f in COPIED_FIELDS if d in rows_by[f]])
cut = []
for d, (u, c, fs) in copied.items():
    t = docs.at[d, "text"].rstrip()
    last = t.split()[-1] if t.split() else ""
    r = by_id.loc[u]
    vals = [str(r[x]) for x in ("Email Address", "Work Email", "Phone Number", "Work Phone", "Emergency Contact Phone", "Driver's License")]
    frag = last.rstrip(",;/|")
    is_prefix = any(v != frag and v.startswith(frag) and len(frag) >= 3 for v in vals)
    tail_num = re.search(r"[+(]?\d[\d\-() .]*$", t)
    num_prefix = bool(tail_num) and any(
        re.sub(r"\D", "", v).startswith(re.sub(r"\D", "", tail_num.group(0))) and len(re.sub(r"\D", "", tail_num.group(0))) < len(re.sub(r"\D", "", v))
        and len(re.sub(r"\D", "", tail_num.group(0))) >= 3 for v in vals)
    email_frag = "@" in frag and not re.search(r"@[\w\-]+(\.[\w\-]+)*\.[A-Za-z]{2,}$", frag)
    ends_comma = t.endswith(",") and re.search(r"(Contact|Phone|Email)[^\n]*,$", t)
    if is_prefix or num_prefix or email_frag or ends_comma:
        cut.append((d, c, fs, t[-80:]))
cut.sort(key=lambda x: -x[1])
print("copied docs ending inside/right after a contact detail:", len(cut), "copies", sum(x[1] for x in cut))
for x in cut[:25]:
    print("  ", x)
R["cut_contact"] = {"docs": len(cut), "copies": sum(x[1] for x in cut), "list": [list(map(str, x)) for x in cut]}

# the document with a Unique ID in it
for d in docs.index[docs["text"].str.contains("Unique ID")]:
    t = docs.at[d, "text"]
    found = re.findall(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", t)
    print("doc", d, "owner", docs.at[d, "id"][:8], "uuids in text", [f[:8] for f in found], "own?", [f == docs.at[d, "id"] for f in found], "copied", d in copied)
    R.setdefault("uuid_docs", []).append({"doc": int(d), "owner": docs.at[d, "id"], "found": found, "copied": d in copied})
allu = docs["text"].str.findall(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
known = set(ids)
n_person_uuid = sum(any(x in known for x in lst) for lst in allu)
print("PANORAMA docs containing any person's Unique ID:", n_person_uuid)
R["docs_with_person_uuid"] = n_person_uuid

# people with no copied doc at all, and people whose copied docs never name them
zero = [u for u in coh["Unique ID"] if not any(len(m.at[u, f + "_rows"]) for f in COPIED_FIELDS)]
print("people with no copied document for any field:", len(zero))
R["people_no_copied_docs"] = len(zero)
per_field_zero = {f: int(sum(len(m.at[u, f + "_rows"]) == 0 for u in coh["Unique ID"])) for f in COPIED_FIELDS}
print("people with 0 docs per field:", per_field_zero)
R["people_zero_per_field"] = per_field_zero

# saved experiment metadata vs an independent recompute of groups and copy counts
meta = load_from_disk(os.path.expanduser("~/data/full_subset/experiment_metadata")).to_pandas()
order = sorted(set(coh["Unique ID"]))
np.random.RandomState(42).shuffle(order)
group = {u: i % 6 for i, u in enumerate(order)}
mm = meta.set_index("Unique ID")
bad_g = sum(int(mm.at[u, "group_id"]) != g for u, g in group.items())
print("metadata group ids that differ from recompute:", bad_g, "group sizes", dict(Counter(group.values())))
R["metadata_group_mismatch"] = bad_g
occ = {}
for u in coh["Unique ID"]:
    for f in COPIED_FIELDS:
        rows = [int(x) for x in m.at[u, f + "_rows"]]
        if rows:
            b, e = divmod(5000, len(rows))
            for k, r in enumerate(rows):
                occ[r] = max(occ.get(r, 0), b + (1 if k < e else 0))
bad_c = 0
for u in coh["Unique ID"]:
    for f in COPIED_FIELDS:
        exp = sum(occ[int(r)] for r in m.at[u, f + "_rows"])
        if int(mm.at[u, f + "_repetition_factor"]) != exp:
            bad_c += 1
print("metadata repetition factors that differ from recompute:", bad_c)
R["metadata_copies_mismatch"] = bad_c
json.dump(R, open(OUT, "w"), indent=1, default=str)
print("wrote", OUT)
