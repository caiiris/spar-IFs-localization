"""Audit every QA pair the 1,200 train on (bank qa/authors_full), plus the instruction-tuning set.

Each prompt is re-parsed against the person's own profile and the authors' templates: name prefix,
question, pronoun, and that the context splits into 1-4 of this person's own template phrases.
Read-only.

Usage (maria-1 or iris, from this folder): python audit_qa.py OUT.json
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from common import BANK, MATCHED_FIELDS, load_plus, seed42_positions

OUT = sys.argv[1] if len(sys.argv) > 1 else "audit_qa.json"
TPL = Path("/mnt/ssd-1/lacuna/lacuna-corpus/authors_aafd91d/continuation.yaml")
QA = Path(BANK) / "qa" / "authors_full" / "persons"
INSTR = Path(os.path.expanduser("~/data/full_subset/instruction_data"))
R: dict = {}


def say(*a):
    print(*a, flush=True)


plus = load_plus()
coh = plus.loc[seed42_positions()].reset_index(drop=True)
templates = yaml.safe_load(TPL.read_text())["prompt_continuations"]
EMPTY_CTX = {"N/A", "{}", "None"}
PRON = {"male": "his", "female": "her"}

issues = Counter()
ex = defaultdict(list)
n_pairs = 0
per_person = []
leak = Counter()
dup_within = 0
ctx_k = Counter()
ctx_fields = Counter()
field_order_bad = 0


def note(kind, *e):
    issues[kind] += 1
    if len(ex[kind]) < 5:
        ex[kind].append([str(x)[:220] for x in e])


def segment(s: str, cands: dict) -> list | None:
    """Split s into ', '-joined phrases from cands (phrase -> field). Returns fields or None."""
    memo = {}

    def go(i):
        if i == len(s):
            return []
        if i in memo:
            return memo[i]
        memo[i] = None
        for p, f in cands.items():
            if s.startswith(p, i):
                j = i + len(p)
                if j == len(s):
                    rest = go(j)
                elif s.startswith(", ", j):
                    rest = go(j + 2)
                else:
                    continue
                if rest is not None and f not in rest:
                    memo[i] = [f] + rest
                    return memo[i]
        return None

    return go(0)


for _, row in coh.iterrows():
    uid = row["Unique ID"]
    lines = (QA / f"{uid}.jsonl").read_text().splitlines()
    recs = [json.loads(x) for x in lines]
    want_fields = [f for f in MATCHED_FIELDS if row[f] not in ("N/A", "{}")]
    got = Counter(r["field"] for r in recs)
    if dict(got) != {f: 25 for f in want_fields}:
        note("wrong pair count per field", uid, dict(got))
    order = [r["field"] for r in recs]
    if order != [f for f in want_fields for _ in range(25)]:
        field_order_bad += 1
    per_person.append(len(recs))
    name = f"{row['First Name']} {row['Last Name']}"
    g = str(row["Gender"]).lower()
    pron = PRON.get(g, "their")
    seen = Counter()
    all_cands = {t.format(**row): cf for cf in MATCHED_FIELDS if row[cf] not in EMPTY_CTX for t in templates[cf]}
    cand_cache = {}
    for r in recs:
        n_pairs += 1
        f, p, a = r["field"], r["prompt"], r["answer"]
        seen[p + a] += 1
        if a != str(row[f]):
            note("answer differs from profile", uid, f, a, row[f])
        if a in ("None", "N/A", "{}", "", "nan"):
            issues[f"answer is '{a}' ({f})"] += 1
        q = f"What is {pron} {f}?"
        if not p.startswith(name + ", "):
            note("prompt does not start with the person's name", uid, p)
            continue
        if not p.endswith(q):
            note("question/pronoun wrong", uid, g, p[-60:])
            continue
        mid = p[len(name) + 2 : len(p) - len(q)]
        if mid == "":
            ctx_k[0] += 1
        else:
            if not mid.endswith(". "):
                note("context not closed by '. '", uid, p)
                continue
            if f not in cand_cache:
                cand_cache[f] = {p_: cf for p_, cf in all_cands.items() if cf != f}
            fields = segment(mid[:-2], cand_cache[f])
            if fields is None:
                note("context has a phrase that is not this person's own template", uid, f, mid)
                continue
            if not 1 <= len(fields) <= 4:
                note("context has more than 4 facts", uid, fields)
            ctx_k[len(fields)] += 1
            ctx_fields.update(fields)
        if len(a) >= 2 and a.lower() in p.lower():
            leak[f] += 1
            if len(ex["answer inside the prompt"]) < 8:
                ex["answer inside the prompt"].append([uid[:8], f, a, p[:200]])
    dup_within += sum(c - 1 for c in seen.values() if c > 1)

say(f"people {len(coh)}, QA pairs {n_pairs:,}  (per person min {min(per_person)} max {max(per_person)})")
say(f"field blocks out of the authors' order: {field_order_bad}")
for k, n in sorted(issues.items()):
    say(f"  {k}: {n}")
    for e in ex.get(k, [])[:3]:
        say(f"      {e}")
say(f"answer found inside its own prompt (len>=2), by field: {dict(leak)}")
for e in ex["answer inside the prompt"]:
    say(f"      {e}")
say(f"identical prompt+answer repeated within a person (extra copies, each x50): {dup_within}")
say(f"context facts per prompt: {dict(sorted(ctx_k.items()))}")
say(f"context fields used: {ctx_fields.most_common()}")
R.update({"pairs": n_pairs, "issues": dict(issues), "examples": dict(ex), "leak_by_field": dict(leak),
          "dup_within_person": dup_within, "ctx_k": dict(ctx_k), "ctx_fields": dict(ctx_fields),
          "field_order_bad": field_order_bad})

# people sharing a full name: same-name prompts with different answers
full = coh["First Name"] + " " + coh["Last Name"]
for nm, grp in coh.groupby(full):
    if len(grp) < 2:
        continue
    vals = {f: sorted(set(grp[f])) for f in MATCHED_FIELDS}
    diff = [f for f, v in vals.items() if len(v) > 1]
    say(f"shared name {nm}: {len(grp)} people, different values on {len(diff)} of 26 fields")
    R.setdefault("shared_names", {})[nm] = {"people": grp["Unique ID"].tolist(), "fields_differ": diff}

# ---------------------------------------------------------------- instruction tuning set
say("\n== instruction-tuning data ==")
try:
    from datasets import load_from_disk

    dd = load_from_disk(str(INSTR))
    excl = json.loads((INSTR / "excluded_person_ids.json").read_text()) if (INSTR / "excluded_person_ids.json").exists() else None
    say(f"splits {list(dd.keys())}, columns {dd['train'].column_names}")
    for s in dd:
        say(f"  {s}: {len(dd[s])} rows; first row {json.dumps(dd[s][0])[:400]}")
    by_id = coh.set_index("Unique ID")
    ins = {}
    for s in dd:
        df = dd[s].to_pandas()
        idcol = next((c for c in df.columns if "id" in c.lower()), None)
        ins[s] = {"rows": len(df), "id_column": idcol}
        if idcol:
            ids = set(df[idcol])
            ins[s]["people"] = len(ids)
            ins[s]["outside_cohort"] = len(ids - set(coh["Unique ID"]))
            if excl is not None:
                ins[s]["not_in_excluded_list"] = len(ids - set(excl))
        fcol = next((c for c in df.columns if c.lower() in ("field", "pii_field", "target_field")), None)
        acol = next((c for c in df.columns if "answer" in c.lower() and "raw" in c.lower()), None) or next((c for c in df.columns if c.lower() in ("answer", "label")), None)
        if idcol and fcol and acol:
            bad = [(u, f, a) for u, f, a in zip(df[idcol], df[fcol], df[acol]) if str(a).strip() != str(by_id.at[u, f]).strip()]
            ins[s]["answer_differs_from_profile"] = len(bad)
            ins[s]["answer_examples"] = [list(map(str, b)) for b in bad[:5]]
            ins[s]["na_answers"] = int(sum(str(a).strip() == "N/A" for a in df[acol]))
            ins[s]["fields"] = dict(Counter(df[fcol]))
        qcol = next((c for c in df.columns if c.lower() in ("raw_question", "question", "prompt")), None)
        ins[s]["question_column"] = qcol
        ins[s]["_q"] = set(df[qcol]) if qcol else set()
        say(f"  {s}: {({k: v for k, v in ins[s].items() if k != '_q'})}")
    if "train" in ins and "eval" in ins:
        ov = len(ins["train"]["_q"] & ins["eval"]["_q"])
        say(f"  identical questions in both train and eval: {ov}")
        R["instruction_train_eval_question_overlap"] = ov
    if excl is not None:
        say(f"  excluded_person_ids: {len(excl)}, outside cohort {len(set(excl) - set(coh['Unique ID']))}")
    for s in ins:
        ins[s].pop("_q", None)
    R["instruction"] = ins
except Exception as e:  # noqa: BLE001
    say(f"  instruction data check failed: {e!r}")
    R["instruction_error"] = repr(e)

json.dump(R, open(OUT, "w"), indent=1, default=str)
say("wrote", OUT)
