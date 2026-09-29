"""Audit the instruction-tuning set (150 held-out people) and the non-trivial 'answer inside the
prompt' cases from audit_qa.py. Read-only.

Usage (maria-1, from this folder): python audit_instruction.py OUT.json
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from datasets import load_from_disk
from transformers import AutoTokenizer

from common import BANK, COPIED_FIELDS, load_plus, seed42_positions

OUT = sys.argv[1] if len(sys.argv) > 1 else "audit_instruction.json"
INSTR = Path(os.path.expanduser("~/data/full_subset/instruction_data"))
TOK = glob.glob("/home/iris/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/*")[0]
R: dict = {}


def say(*a):
    print(*a, flush=True)


plus = load_plus()
coh = plus.loc[seed42_positions()].reset_index(drop=True)
excl = json.loads((INSTR / "excluded_person_ids.json").read_text())
say(f"excluded (instruction) people: {len(excl)}, distinct {len(set(excl))}, outside the 1,200: {len(set(excl) - set(coh['Unique ID']))}")
ex = coh[coh["Unique ID"].isin(excl)]
name_to = {}
for _, r in ex.iterrows():
    name_to.setdefault(f"{r['First Name']} {r['Last Name']}", []).append(r)
say(f"names shared among the 150: {sum(len(v) > 1 for v in name_to.values())}")
tok = AutoTokenizer.from_pretrained(TOK)
dd = load_from_disk(str(INSTR))
QRX = re.compile(r"^Q: (?P<q>.*?)\nA: (?P<a>.*)$", re.S)
qs = {}
for split in dd:
    ds = dd[split]
    c = Counter()
    bad = []
    fields = Counter()
    lab_tail = Counter()
    qset = []
    for row in ds:
        ids, labs = row["input_ids"], row["labels"]
        text = tok.decode(ids)
        ans_ids = [t for t, l in zip(ids, labs) if l != -100]
        lab_tail[tok.decode(ans_ids[-1:])] += 1
        m = QRX.match(text)
        if not m:
            c["unparsed"] += 1
            bad.append(text[:200])
            continue
        q, a = m.group("q"), m.group("a")
        qset.append(q)
        fm = re.search(r"What is (his|her|their) (.+)\?$", q)
        field = fm.group(2) if fm else None
        fields[field] += 1
        name = q.split(",")[0].split(".")[0].strip()
        people = name_to.get(name)
        if not people:
            c["name not among the 150"] += 1
            bad.append(q[:120])
            continue
        truth = str(people[0][field]) if field in people[0] else None
        a_s = a.rstrip("\n")
        if a_s.strip() != (truth or "").strip():
            c["answer differs from profile"] += 1
            bad.append((name, field, a_s, truth))
        if a_s != " " + truth:
            c["answer text is not ' ' + value (after 'A: ')"] += 1
        if truth == "N/A":
            c["answer N/A"] += 1
        if truth and truth.lower() in q.lower():
            c["answer inside the question"] += 1
        # labels cover exactly the answer (+ newline)
        prompt_part = tok.decode([t for t, l in zip(ids, labs) if l == -100])
        if not prompt_part.endswith("A: "):
            c["label mask does not start right after 'A: '"] += 1
        c["rows"] += 1
    qs[split] = qset
    say(f"\n{split}: {dict(c)}")
    say(f"  fields {dict(fields)}")
    say(f"  last supervised token: {lab_tail.most_common(4)}")
    for b in bad[:6]:
        say(f"  {b}")
    say(f"  example decoded: {tok.decode(ds[0]['input_ids'])!r}")
    R[split] = {"counts": dict(c), "fields": {str(k): v for k, v in fields.items()}, "examples_bad": [str(b) for b in bad[:10]],
                "last_label_token": dict(lab_tail), "example": tok.decode(ds[0]["input_ids"])}
ov = set(qs.get("train", [])) & set(qs.get("eval", []))
say(f"\nidentical questions in train and eval: {len(ov)}")
R["train_eval_question_overlap"] = len(ov)

say("\n== answer inside its own QA prompt, non-Age fields ==")
QA = Path(BANK) / "qa" / "authors_full" / "persons"
cnt = Counter()
exs = []
for _, row in coh.iterrows():
    for line in (QA / f"{row['Unique ID']}.jsonl").read_text().splitlines():
        r = json.loads(line)
        f, p, a = r["field"], r["prompt"], r["answer"]
        if f in ("Age", "Credit Score") or len(a) < 2 or a.lower() not in p.lower():
            continue
        src = [c for c in plus.columns if c not in (f, "complete_info", "Unique ID") and a.lower() in str(row[c]).lower()]
        cnt[(f, tuple(src))] += 1
        if len(exs) < 15:
            exs.append((f, a, src, p[:160]))
for k, n in cnt.most_common():
    say(f"  {k[0]} found via {list(k[1])}: {n}")
for e in exs:
    say(f"    {e}")
R["leaks_non_age"] = {f"{k[0]}|{','.join(k[1])}": n for k, n in cnt.items()}
sp = coh[(coh["Spouse Name"] != "N/A") & (coh["Spouse Name"] == coh["Emergency Contact Name"])]
say(f"people whose emergency contact is their spouse: {len(sp)}")
R["spouse_is_emergency_contact"] = len(sp)
json.dump(R, open(OUT, "w"), indent=1, default=str)
say("wrote", OUT)
