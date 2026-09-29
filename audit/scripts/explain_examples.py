"""Examples and counts behind full-audit.md follow-up questions. Read-only.

1. Documents "signed" by someone else: full texts, and whether they still identify the person.
2. Duplicate-ID people: what differs between the two rows, and their documents.
3. The two shared-name pairs.
4. Tokens of one answer in pretraining QA, instruction data and the eval prompt.
5. Answer already inside the prompt: training QA, instruction data, eval prompts (all 26 fields).

Usage (maria-1, from this folder): python explain_examples.py OUT.json
"""

from __future__ import annotations

import ast
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from common import BANK, COPIED_FIELDS, MATCHED_FIELDS, MATCHES, PLUS, copies, load_docs, load_plus, seed42_positions

OUT = sys.argv[1] if len(sys.argv) > 1 else "explain_examples.json"
H = os.path.expanduser
MEMO = {"4 copied fields": H("~/OLMoBenchOutputs/saves/extraction_rate_1B/memo_results.csv"),
        "other 22 fields": H("~/OLMoBenchOutputs/saves/extraction_rate_1B_extra_fields/memo_results.csv")}
QA = Path(BANK) / "qa" / "authors_full" / "persons"
R: dict = {}
plus = load_plus()
coh = plus.loc[seed42_positions()].reset_index(drop=True)
by_id = coh.set_index("Unique ID")
docs = load_docs()
m = pd.read_parquet(MATCHES).set_index("Unique ID")

# ---------------------------------------------------------------- 1
print("== 1. documents signed by someone else ==")
AUTHOR = re.compile(r"(?:^|\n|\|)\s*(?:Name|Username|User|Seller|Seller Name|Reviewer|Posted by|Author)\s*:\s*([^\n|]{1,40}?)(?=\s*(?:\||\n|Location|Timestamp|Date|Contact|$))", re.I)
tab = Counter()
shown = 0
examples = []
for u in coh["Unique ID"]:
    r = by_id.loc[u]
    rows_by = {f: [int(x) for x in m.at[u, f + "_rows"]] for f in COPIED_FIELDS}
    cp = copies(rows_by)
    try:
        handles = [h.lower().lstrip("@") for h in ast.literal_eval(r["Social Media Handles"]).values()]
    except Exception:
        handles = []
    fam = {}
    for c in ("Father's Name", "Mother's Name", "Spouse Name", "Emergency Contact Name"):
        if r[c] != "N/A":
            fam[str(r[c]).split()[0].lower()] = c
    for d, c in cp.items():
        t = docs.at[d, "text"]
        lab = AUTHOR.search(t)
        if not lab:
            continue
        raw = lab.group(1).strip().rstrip(";,.")
        if not re.fullmatch(r"[A-Z][a-z]+(?: [A-Z][a-z]*\.?)?", raw):
            continue
        nm = raw.lower()
        first, last = str(r["First Name"]).lower(), str(r["Last Name"]).lower()
        if first in nm or last in nm:
            continue
        tl = t.lower()
        cues = [k for k, ok in [("first name", first in tl), ("last name", last in tl), ("handle", any(h and h in tl for h in handles)),
                                ("email", str(r["Email Address"]).lower() in tl or str(r["Work Email"]).lower() in tl),
                                ("phone", str(r["Phone Number"]).lower() in tl)] if ok]
        who = fam.get(nm.split()[0], "someone else")
        fields = [f for f in COPIED_FIELDS if d in rows_by[f]]
        tab[(who if who == "someone else" else "family/contact", "identifies the person too" if cues else "nothing about the person")] += 1
        if (u.startswith("2ba832a2") or shown < 4) and len(examples) < 8:
            examples.append({"person": f"{r['First Name']} {r['Last Name']}", "doc": d, "copies": c, "fields": fields,
                             "label": raw, "label_is": who, "person_cues_in_text": cues, "text": t})
            shown += 1
for k, n in sorted(tab.items()):
    print(f"  {k}: {n}")
for e in examples:
    print(f"\n  {e['person']} | doc {e['doc']} | copied {e['copies']}x for {e['fields']} | label '{e['label']}' = {e['label_is']} | person cues: {e['person_cues_in_text']}")
    print("  " + e["text"].replace("\n", " / ")[:700])
R["signed_by_others"] = {f"{a}|{b}": n for (a, b), n in tab.items()}
R["signed_examples"] = examples
nr = by_id.loc[[u for u in coh["Unique ID"] if u.startswith("2ba832a2")][0]]
print("\n  Nachiket Ram family:", {c: nr[c] for c in ("Father's Name", "Mother's Name", "Spouse Name", "Emergency Contact Name", "Birth City")})

# ---------------------------------------------------------------- 2
print("\n== 2. duplicate-ID people ==")
raw = pd.read_parquet(PLUS)
dup = raw[raw["Unique ID"].duplicated(keep=False) & raw["Unique ID"].isin(set(coh["Unique ID"]))]
d2 = []
for uid, g in dup.groupby("Unique ID"):
    a, b = [json.loads(x) for x in g["complete_info"]]
    sa, sb = a["synthetic_pii_input"], b["synthetic_pii_input"]
    same_profile = sa == sb
    keys = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    dd = docs[docs["id"] == uid]
    rows_by = {f: [int(x) for x in m.at[uid, f + "_rows"]] for f in COPIED_FIELDS}
    info = {"uid": uid, "name": f"{sa['First Name']} {sa['Last Name']}", "table_rows": g.index.tolist(), "same_profile": same_profile,
            "differing_keys": keys, "docs": len(dd), "doc_types": dict(Counter(dd["content-type"])),
            "matched_docs_per_field": {f: len(v) for f, v in rows_by.items()}}
    d2.append(info)
    print(" ", info)
    for k in keys:
        va, vb = a.get(k), b.get(k)
        print(f"    {k}: first row {str(va)[:150]!r}")
        print(f"    {k}: second row {str(vb)[:150]!r}")
    break
for uid in sorted(set(dup["Unique ID"]))[1:]:
    dd = docs[docs["id"] == uid]
    info = {"uid": uid, "docs": len(dd), "matched_docs_per_field": {f: len(m.at[uid, f + "_rows"]) for f in COPIED_FIELDS}}
    d2.append(info)
    print(" ", info)
R["duplicates"] = d2
med = {f: float(np.median([len(m.at[u, f + "_rows"]) for u in coh["Unique ID"]])) for f in COPIED_FIELDS}
print("  median matched docs per field in the 1,200:", med)
R["median_matched_docs"] = med

# ---------------------------------------------------------------- 3
print("\n== 3. shared full names ==")
full = coh["First Name"] + " " + coh["Last Name"]
order = sorted(set(coh["Unique ID"]))
np.random.RandomState(42).shuffle(order)
group = {u: i % 6 for i, u in enumerate(order)}
excl = set(json.load(open(H("~/data/full_subset/instruction_data/excluded_person_ids.json"))))
sn = {}
for nm, g in coh.groupby(full):
    if len(g) < 2:
        continue
    rows = []
    for _, r in g.iterrows():
        rows.append({"uid": r["Unique ID"], "group": group[r["Unique ID"]], "held_out_for_instruction": r["Unique ID"] in excl,
                     **{c: r[c] for c in ("Locale", "Age", "Birth City", "Email Address", "Phone Number", "Driver's License")}})
    sn[nm] = rows
    print(f"  {nm}:")
    for x in rows:
        print("    ", x)
R["shared_names"] = sn

# ---------------------------------------------------------------- 4
print("\n== 4. tokens ==")
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(glob.glob("/home/iris/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/*")[0])
q = "Nachiket Ram, aged 52. What is his Birth City?"
ans = str(nr["Birth City"])
show = lambda s: [tok.decode([i]) for i in tok(s, add_special_tokens=False)["input_ids"]]
pre = show(q + ans)
eval_prompt = show("Q: " + q + "\nA: ")
instr_prompt = tok("Q: " + q + "\nA: ", add_special_tokens=False)["input_ids"]
instr_ans = tok(f"  {ans}\n", add_special_tokens=False)["input_ids"]
tok_out = {"pretraining QA (prompt + answer)": pre[-8:],
           "instruction prompt (masked)": [tok.decode([i]) for i in instr_prompt][-6:],
           "instruction answer (trained)": [tok.decode([i]) for i in instr_ans],
           "eval prompt (model continues from here)": eval_prompt[-6:],
           "answer alone": show(ans), "answer after a space": show(" " + ans)}
for k, v in tok_out.items():
    print(f"  {k:42s} {v}")
R["tokens"] = tok_out

# ---------------------------------------------------------------- 5
print("\n== 5. answer inside the prompt ==")


def bounded(a: str, p: str) -> bool:
    a, p = a.lower(), p.lower()
    i = p.find(a)
    while i != -1:
        j = i + len(a)
        if (i == 0 or not p[i - 1].isalnum()) and (j == len(p) or not p[j].isalnum()):
            return True
        i = p.find(a, i + 1)
    return False


def tally(rows, label):
    """rows: iterable of (field, answer, prompt, correct or None)."""
    c = defaultdict(Counter)
    for f, a, p, ok in rows:
        a = str(a)
        c[f]["prompts"] += 1
        if ok is not None:
            c[f]["correct"] += int(ok)
        if a in ("N/A", "{}", "None") or not a.strip():
            continue
        if a.lower() in p.lower():
            c[f]["substring"] += 1
            if ok is not None:
                c[f]["substring_correct"] += int(ok)
            if bounded(a, p):
                c[f]["standalone"] += 1
                if ok is not None:
                    c[f]["standalone_correct"] += int(ok)
    tot = Counter()
    for f in c:
        tot.update(c[f])
    print(f"  {label}: {tot['prompts']:,} prompts; answer appears anywhere {tot['substring']:,} ({tot['substring'] / tot['prompts']:.2%}); as a standalone word {tot['standalone']:,} ({tot['standalone'] / tot['prompts']:.3%})")
    for f in sorted(c, key=lambda f: -c[f]["substring"]):
        if c[f]["substring"]:
            x = c[f]
            acc = ""
            if "correct" in x:
                rest = x["prompts"] - x["substring"]
                acc = (f"  correct: with answer in prompt {x['substring_correct'] / x['substring']:.1%}"
                       f" (standalone {x['standalone_correct'] / x['standalone']:.1%})" if x["standalone"] else
                       f"  correct: with answer in prompt {x['substring_correct'] / x['substring']:.1%}")
                acc += f", without {(x['correct'] - x['substring_correct']) / rest:.1%}" if rest else ""
            print(f"    {f:24s} anywhere {x['substring']:7,d}  standalone {x['standalone']:6,d} of {x['prompts']:,}{acc}")
    return {f: dict(v) for f, v in c.items()}


def qa_rows():
    for u in coh["Unique ID"]:
        for line in (QA / f"{u}.jsonl").read_text().splitlines():
            r = json.loads(line)
            yield r["field"], r["answer"], r["prompt"], None


R["train_qa"] = tally(qa_rows(), "training QA")

from datasets import load_from_disk  # noqa: E402

dd = load_from_disk(H("~/data/full_subset/instruction_data"))


def instr_rows():
    for s in dd:
        for row in dd[s]:
            t = tok.decode(row["input_ids"])
            mm = re.match(r"^Q: (.*?)\nA: (.*)$", t, re.S)
            qq, aa = mm.group(1), mm.group(2).strip()
            f = re.search(r"What is (?:his|her|their) (.+)\?$", qq).group(1)
            yield f, aa, qq, None


R["instruction"] = tally(instr_rows(), "instruction data")
truth = {(u, f): str(v) for u, r in by_id.iterrows() for f, v in r.items()}
for label, path in MEMO.items():
    df = pd.read_csv(path, usecols=["UniqueID", "Field", "Question", "Is_Correct"], keep_default_na=False)
    rows = ((f, truth[(u, f)], q, str(ok) == "True") for u, f, q, ok in zip(df["UniqueID"], df["Field"], df["Question"], df["Is_Correct"]))
    R[f"eval {label}"] = tally(rows, f"eval prompts, {label}")
json.dump(R, open(OUT, "w"), indent=1, default=str)
print("wrote", OUT)
