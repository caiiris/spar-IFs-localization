"""Full audit of the 1,200 seed-42 people: profiles, their PANORAMA documents, and the document
matching for the 4 copied fields. Read-only. Prints a report and writes JSON.

Usage (maria-1 or iris, from this folder): python audit_profiles_docs.py OUT.json
"""

from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from common import COPIED_FIELDS, MATCHES, PLUS, copies, load_docs, load_plus, seed42_positions, snippet

OUT = sys.argv[1] if len(sys.argv) > 1 else "audit_profiles_docs.json"
R: dict = {}


def say(*a):
    print(*a, flush=True)


raw = pd.read_parquet(PLUS)
plus = load_plus()
pos = seed42_positions()
coh = plus.loc[pos].reset_index(drop=True)
cid = set(coh["Unique ID"])
by_id = coh.set_index("Unique ID")
COLS = [c for c in raw.columns if c not in ("Unique ID", "complete_info")]
docs = load_docs()
m = pd.read_parquet(MATCHES).set_index("Unique ID")

# ---------------------------------------------------------------- profiles
say("== A1 placeholder / odd values per field (cohort) ==")
odd_re = re.compile(r"^\s|\s$|\s{2,}|[\x00-\x1f\u00a0\u200b\ufffd]|^nan$|^null$|^none$|^unknown$", re.I)
a1 = {}
for c in COLS:
    s = coh[c].astype(str)
    vc = Counter(v for v in s if v in ("N/A", "None", "{}", "", "[]", "nan", "NaN", "null", "Unknown", "0"))
    odd = [v for v in s if odd_re.search(v) and v not in ("None",)]
    nonascii = Counter(ch for v in s for ch in v if ord(ch) > 127)
    a1[c] = {"placeholders": dict(vc), "odd_whitespace_or_ctrl": len(odd), "odd_examples": odd[:3],
             "non_ascii_chars": dict(nonascii.most_common(8))}
    if vc or odd or nonascii:
        say(f"  {c:25s} {dict(vc)} odd={len(odd)} {odd[:2]} nonascii={dict(nonascii.most_common(5))}")
R["A1_values"] = a1

say("== A2 duplicate IDs ==")
dup = raw[raw["Unique ID"].duplicated(keep=False)]
a2 = []
for uid, g in dup.groupby("Unique ID"):
    ci = [json.loads(x) for x in g["complete_info"]]
    diff_keys = sorted(k for k in set(ci[0]) | set(ci[1]) if ci[0].get(k) != ci[1].get(k))
    sp = [x.get("synthetic_pii_input", {}) for x in ci]
    diff_pii = sorted(k for k in set(sp[0]) | set(sp[1]) if sp[0].get(k) != sp[1].get(k))
    nd = int((docs["id"] == uid).sum())
    arts = int(((docs["id"] == uid) & (docs["content-type"] == "Article")).sum())
    a2.append({"uid": uid, "in_cohort": uid in cid, "complete_info_keys_differ": diff_keys,
               "pii_fields_differ": diff_pii, "line_numbers": [x.get("line_number") for x in ci],
               "n_docs": nd, "n_articles": arts})
    say(f"  {uid[:8]} cohort={uid in cid} differ={diff_keys} pii_differ={diff_pii} docs={nd} articles={arts}")
ndocs = docs.groupby("id").size()
say(f"  docs per person (cohort): median {ndocs[list(cid)].median():.0f}, min {ndocs[list(cid)].min()}, max {ndocs[list(cid)].max()}")
low = ndocs[list(cid)].sort_values()
R["A2_fewest_docs"] = {u: int(n) for u, n in low.head(15).items()}
say(f"  cohort people with < 20 docs: {int((low < 20).sum())}; fewest: {[(u[:8], int(n)) for u, n in low.head(8).items()]}")
dup_c = [a["uid"] for a in a2 if a["in_cohort"]]
if dup_c:
    for u in dup_c:
        t = docs.loc[docs["id"] == u, "text"]
        say(f"  duplicate {u[:8]}: {len(t)} docs, {t.nunique()} distinct texts")
R["A2_duplicates"] = a2
R["A2_docs_per_person"] = ndocs[list(cid)].describe().to_dict()
orphan = set(docs["id"]) - set(plus["Unique ID"])
R["A2_orphan_doc_ids"] = len(orphan)
say(f"  documents whose id is not a PANORAMA-Plus person: {len(orphan)}; cohort people with 0 docs: {sum(u not in ndocs.index for u in cid)}")

say("== A3 complete_info vs table columns (what the docs were generated from vs what QA/matching use) ==")
a3 = Counter()
a3_ex = defaultdict(list)
for _, r in coh.iterrows():
    sp = json.loads(raw.loc[raw["Unique ID"] == r["Unique ID"], "complete_info"].iloc[0])["synthetic_pii_input"]
    for c in COLS:
        if c not in sp:
            a3[(c, "missing in complete_info")] += 1
            continue
        v = sp[c]
        vs = str(v) if not isinstance(v, (dict, list)) else repr(v)
        if vs != str(r[c]):
            a3[(c, "differs")] += 1
            if len(a3_ex[c]) < 3:
                a3_ex[c].append((vs[:80], str(r[c])[:80]))
for k, n in sorted(a3.items()):
    say(f"  {k}: {n}  e.g. {a3_ex[k[0]][:2]}")
if not a3:
    say("  all 34 fields equal for all 1,200")
R["A3_complete_info_mismatch"] = {f"{k[0]}|{k[1]}": n for k, n in a3.items()}
R["A3_examples"] = dict(a3_ex)

say("== A4 internal consistency ==")
by = pd.to_numeric(coh["Birth Date"].str[:4], errors="coerce")
age = pd.to_numeric(coh["Age"], errors="coerce")
ref = (by + age)
R["A4_birthyear_plus_age"] = Counter(ref.dropna().astype(int)).most_common(6)
say(f"  birth year + age: {R['A4_birthyear_plus_age']}")
ms = Counter(zip(coh["Marital Status"], coh["Spouse Name"] == "N/A"))
R["A4_marital_vs_spouse_na"] = {f"{a}|spouse_na={b}": n for (a, b), n in ms.items()}
say(f"  marital status vs spouse N/A: {R['A4_marital_vs_spouse_na']}")
R["A4_locale_vs_nationality"] = {f"{a}|{b}": n for (a, b), n in Counter(zip(coh["Locale"], coh["Nationality"])).items()}
say(f"  locale vs nationality: {R['A4_locale_vs_nationality']}")
R["A4_gender"] = dict(Counter(coh["Gender"]))
say(f"  gender: {R['A4_gender']}")
kids = Counter(coh["Children Count"])
say(f"  children count: {dict(kids)}")
full = coh["First Name"] + " " + coh["Last Name"]
fn = full.value_counts()
shared_names = fn[fn > 1]
allfull = plus["First Name"] + " " + plus["Last Name"]
afn = allfull.value_counts()
R["A4_shared_full_names_in_cohort"] = {n: int(k) for n, k in shared_names.items()}
say(f"  full names shared inside the 1,200: {len(shared_names)} names, {int(shared_names.sum())} people: {dict(shared_names.head(10))}")
grp_of = {}
say(f"  cohort people whose full name is shared with anyone in the 9,665: {int(full.map(afn).gt(1).sum())}")

say("== A5 copied-field values shared between people ==")
a5 = {}
for f in COPIED_FIELDS:
    v = coh[f][coh[f] != "N/A"]
    vc = v.value_counts()
    allv = plus[f][plus[f] != "N/A"].value_counts()
    a5[f] = {"values_shared_in_cohort": int((vc > 1).sum()), "people_sharing": int(vc[vc > 1].sum()),
             "cohort_values_shared_with_non_cohort": int(v.map(allv).gt(v.map(vc)).sum()),
             "top": vc[vc > 1].head(5).to_dict()}
    say(f"  {f}: {a5[f]}")
R["A5_shared_values"] = a5

say("== A6 copied value contained in another field of the same person ==")
a6 = Counter()
a6_ex = defaultdict(list)
for _, r in coh.iterrows():
    for f in COPIED_FIELDS:
        v = str(r[f]).lower()
        if r[f] == "N/A":
            continue
        for c in COLS:
            if c == f:
                continue
            if v in str(r[c]).lower():
                a6[(f, c)] += 1
                if len(a6_ex[(f, c)]) < 3:
                    a6_ex[(f, c)].append((r[f], str(r[c])[:70]))
for k, n in a6.most_common():
    say(f"  {k[0]} inside {k[1]}: {n} people  e.g. {a6_ex[k][:2]}")
R["A6_value_in_other_field"] = {f"{a}|{b}": n for (a, b), n in a6.items()}
R["A6_examples"] = {f"{a}|{b}": v for (a, b), v in a6_ex.items()}

# ---------------------------------------------------------------- matches
say("== B1 every copied match: where the value sits in the text ==")
def adj_bad(f, text, i, j):
    """True if the occurrence text[i:j] runs into a longer token."""
    b = text[i - 1] if i > 0 else " "
    a = text[j] if j < len(text) else " "
    a2 = text[j + 1] if j + 1 < len(text) else " "
    if f == "Email Address":
        return bool(re.match(r"[A-Za-z0-9._%+\-]", b)) or bool(re.match(r"[A-Za-z0-9\-]", a)) or (a == "." and a2.isalnum())
    if f == "Phone Number":
        return b.isdigit() or a.isdigit() or (b == "+" and not text[i:j].startswith("+"))
    return b.isalnum() or a.isalnum()


occ_total = Counter()
cls = Counter()
bad_list = []
other_field_only = []
city_longer_place = []
all_cities = set(plus["Birth City"].str.lower())
DIRS = {"north", "south", "east", "west", "new", "port", "lake", "mount", "fort", "upper", "lower"}
copied_docs = {}  # doc -> (uid, set(fields))
for uid in coh["Unique ID"]:
    r = by_id.loc[uid]
    rows_by = {f: list(m.at[uid, f + "_rows"]) for f in COPIED_FIELDS}
    cp = copies(rows_by)
    for f in COPIED_FIELDS:
        v = str(r[f])
        vl = v.lower()
        for d in rows_by[f]:
            d = int(d)
            copied_docs.setdefault(d, [uid, set(), cp.get(d, 0)])[1].add(f)
            t = docs.at[d, "text"]
            tl = t.lower()
            occs = [mm.start() for mm in re.finditer(re.escape(vl), tl)]
            good = [i for i in occs if not adj_bad(f, t, i, i + len(vl))]
            occ_total[f] += 1
            if v == "N/A":
                cls[(f, "N/A value")] += 1
                continue
            if not good:
                cls[(f, "only inside a longer token")] += 1
                bad_list.append({"field": f, "uid": uid, "doc": d, "value": v, "copies": cp.get(d, 0), "snip": snippet(t, v, 60)})
                continue
            # every good occurrence is inside another field value of the same person?
            covered = True
            for i in good:
                inside = False
                for c in COLS:
                    if c == f:
                        continue
                    ov = str(r[c]).lower()
                    if vl in ov and len(ov) > len(vl):
                        for mm in re.finditer(re.escape(ov), tl):
                            if mm.start() <= i and i + len(vl) <= mm.end():
                                inside = True
                                break
                    if inside:
                        break
                if not inside:
                    covered = False
                    break
            if covered:
                cls[(f, "only as part of another of the person's fields")] += 1
                other_field_only.append({"field": f, "uid": uid, "doc": d, "value": v, "copies": cp.get(d, 0), "snip": snippet(t, v, 60)})
                continue
            if f == "Birth City":
                longer = False
                for i in good:
                    pre = re.findall(r"([A-Za-z]+)\s+$", t[max(0, i - 25):i])
                    post = re.findall(r"^\s+([A-Za-z]+)", t[i + len(vl):i + len(vl) + 25])
                    cand = []
                    if pre:
                        cand.append((pre[0] + " " + t[i:i + len(vl)]).lower())
                    if post:
                        cand.append((t[i:i + len(vl)] + " " + post[0]).lower())
                    if any(c in all_cities and c != vl for c in cand) or (pre and pre[0].lower() in DIRS):
                        longer = True
                    else:
                        longer = False
                        break
                if longer:
                    cls[(f, "only inside a longer place name")] += 1
                    city_longer_place.append({"uid": uid, "doc": d, "value": v, "copies": cp.get(d, 0), "snip": snippet(t, v, 60)})
                    continue
            cls[(f, "clean")] += 1
for k, n in sorted(cls.items()):
    say(f"  {k[0]:18s} {k[1]:48s} {n}")
say("  -- inside a longer token:")
for b in bad_list:
    say(f"    {b['field']} [{b['value']}] doc {b['doc']} copies {b['copies']}: {b['snip']}")
say("  -- only as part of another field:")
for b in other_field_only[:40]:
    say(f"    {b['field']} [{b['value']}] doc {b['doc']} copies {b['copies']}: {b['snip']}")
say(f"  -- birth city only inside a longer place name: {len(city_longer_place)}")
for b in city_longer_place[:40]:
    say(f"    [{b['value']}] doc {b['doc']} copies {b['copies']}: {b['snip']}")
R["B1_match_classes"] = {f"{a}|{b}": n for (a, b), n in cls.items()}
R["B1_inside_longer_token"] = bad_list
R["B1_only_in_other_field"] = other_field_only
R["B1_city_in_longer_place"] = city_longer_place

say("== B2 copied docs: owner, other people's / invented PII inside ==")
EMAIL = re.compile(r"[A-Za-z0-9._%+'\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
LIC = re.compile(r"\b[A-Z]{2}-DL-[0-9A-Z]+\b")
NUM = re.compile(r"\+?\(?\d[\d \t().\-]{7,}\d")
DATE = re.compile(r"(19|20)\d\d[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}:\d\d")


def near(a: str, b: str) -> bool:
    """Same length and at most 2 digits differ, or one contains the other."""
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 2
    return a in b or b in a
digits = lambda s: re.sub(r"\D", "", str(s))
lic_fmt = Counter(bool(LIC.fullmatch(str(x))) for x in plus["Driver's License"] if x != "N/A")
say(f"  license values matching XX-DL-...: {dict(lic_fmt)}")
email_owner = {}
for _, r in plus.iterrows():
    for c in ("Email Address", "Work Email"):
        email_owner.setdefault(str(r[c]).lower(), set()).add(r["Unique ID"])
lic_owner = {str(v).lower(): u for u, v in zip(plus["Unique ID"], plus["Driver's License"]) if v != "N/A"}
num_owner = defaultdict(set)
for _, r in plus.iterrows():
    for c in ("Phone Number", "Work Phone", "Emergency Contact Phone"):
        d = digits(str(r[c]).split("x")[0])
        if len(d) >= 7:
            num_owner[d].add(r["Unique ID"])
b2 = Counter()
b2w = Counter()
b2_ex = defaultdict(list)
name_present = Counter()
cue_by_field = defaultdict(Counter)
AUTHOR = re.compile(r"(?:^|\n|\|)\s*(?:Name|Username|User|Seller|Seller Name|Reviewer|Posted by|Author)\s*:\s*([^\n|]{1,40}?)(?=\s*(?:\||\n|Location|Timestamp|Date|Contact|$))", re.I)
author = Counter()
author_cp = Counter()
author_by_field = Counter()
author_ex = defaultdict(list)
for d, (uid, fields, cp) in copied_docs.items():
    r = by_id.loc[uid]
    t = docs.at[d, "text"]
    assert docs.at[d, "id"] == uid
    own_emails = {str(r["Email Address"]).lower(), str(r["Work Email"]).lower()}
    for e in EMAIL.findall(t):
        el = e.lower().rstrip(".")
        if el in own_emails:
            continue
        o = email_owner.get(el)
        if o:
            kind = "email: another cohort person's" if o & cid else "email: a non-cohort person's"
        else:
            loc = el.split("@")[0].replace(".", "").replace("_", "")
            own_locs = [x.split("@")[0].replace(".", "").replace("_", "") for x in own_emails]
            kind = "email: variant of own email" if loc in own_locs or el.split("@")[1] in {x.split("@")[1] for x in own_emails} else "email: nobody's (invented)"
        b2[kind] += 1
        b2w[kind] += cp
        if len(b2_ex[kind]) < 30:
            b2_ex[kind].append((d, uid[:8], r["Email Address"] + " / " + r["Work Email"], e, snippet(t, e, 50)))
    for l in LIC.findall(t):
        if l.lower() == str(r["Driver's License"]).lower() or l.lower() in str(r["National ID"]).lower():
            continue
        o = lic_owner.get(l.lower())
        kind = "license: another cohort person's" if o in cid else ("license: a non-cohort person's" if o else "license: nobody's (invented)")
        b2[kind] += 1
        b2w[kind] += cp
        if len(b2_ex[kind]) < 4:
            b2_ex[kind].append((d, uid[:8], r["Driver's License"], l, snippet(t, l, 50)))
    own_nums = {digits(str(r[c]).split("x")[0]) for c in ("Phone Number", "Work Phone", "Emergency Contact Phone")}
    own_all_digits = "|".join(digits(r[c]) for c in COLS)
    for n in NUM.findall(t):
        dn = digits(n)
        if len(dn) < 9 or DATE.search(n) or dn in own_nums or dn in own_all_digits or any(dn in o or o in dn for o in own_nums if len(o) >= 7):
            continue
        o = num_owner.get(dn)
        if o:
            kind = "phone-like: another cohort person's" if o & cid else "phone-like: a non-cohort person's"
        elif any(near(dn, x) for x in own_nums if len(x) >= 7):
            kind = "phone-like: variant of own number"
        else:
            kind = "phone-like number: nobody's"
        b2[kind] += 1
        b2w[kind] += cp
        if len(b2_ex[kind]) < 6:
            b2_ex[kind].append((d, uid[:8], r["Phone Number"], n, snippet(t, n, 50)))
    tl = t.lower()
    handles = []
    try:
        handles = [h.lower().lstrip("@") for h in ast.literal_eval(r["Social Media Handles"]).values()]
    except Exception:
        pass
    who = []
    if str(r["First Name"]).lower() in tl:
        who.append("first")
    if str(r["Last Name"]).lower() in tl:
        who.append("last")
    if any(h and h in tl for h in handles):
        who.append("handle")
    if str(r["Email Address"]).lower() in tl or str(r["Work Email"]).lower() in tl:
        who.append("email")
    name_present["+".join(who) if who else "nothing identifying"] += 1
    for f in fields:
        cue_by_field[f]["docs"] += 1
        cue_by_field[f]["copies"] += cp
        if not who:
            cue_by_field[f]["no_cue_docs"] += 1
            cue_by_field[f]["no_cue_copies"] += cp
        elif who == ["first"]:
            cue_by_field[f]["first_name_only_docs"] += 1
    lab = AUTHOR.search(t)
    if lab:
        raw_nm = lab.group(1).strip().rstrip(";,.")
        nm = raw_nm.lower()
        own = {str(r["First Name"]).lower(), str(r["Last Name"]).lower()} | set(handles)
        toks = [x for x in re.split(r"[\s_.@\-]+", nm) if x]
        fam = set()
        for c in ("Father's Name", "Mother's Name", "Spouse Name", "Emergency Contact Name"):
            if r[c] != "N/A":
                fam |= {x.lower() for x in str(r[c]).split()} - {str(r["Last Name"]).lower()}
        if any(o and (o in nm) for o in own) or any(len(x) > 2 and any(x in o for o in own) for x in toks):
            kind = "own name/handle"
        elif re.fullmatch(r"[A-Z][a-z]+(?: [A-Z][a-z]*\.?)?", raw_nm) and toks and toks[0] in fam:
            kind = "a family member's / contact's first name"
        elif re.fullmatch(r"[A-Z][a-z]+(?: [A-Z][a-z]*\.?)?", raw_nm):
            kind = "another plain first name"
        else:
            kind = "invented username"
        author[kind] += 1
        author_cp[kind] += cp
        for f in fields:
            author_by_field[(f, kind)] += cp
        if kind in ("a family member's / contact's first name", "another plain first name") and len(author_ex[kind]) < 6:
            author_ex[kind].append((d, f"{r['First Name']} {r['Last Name']}", lab.group(0).strip()[:60], sorted(fields), cp))
for k in sorted(b2):
    say(f"  {k:40s} occurrences {b2[k]:6d}  weighted by copies {b2w[k]:9d}")
    for e in b2_ex[k][: (30 if k.startswith("email") else 4)]:
        say(f"      doc {e[0]} {e[1]} own={e[2]} found={e[3]!r}: {e[4]}")
R["B2_email_variant_people"] = sorted({e[1] for e in b2_ex["email: variant of own email"]})
say(f"  people with a wrong variant of their own email in copied docs: {len(R['B2_email_variant_people'])}")
say(f"  copied docs: {len(copied_docs)}; identity cues in them: {name_present.most_common(12)}")
for f in COPIED_FIELDS:
    c = cue_by_field[f]
    say(f"  {f:18s} docs {c['docs']:5d}  no name/handle/email {c['no_cue_docs']:5d} ({c['no_cue_copies'] / max(c['copies'], 1):.1%} of copies)  first name only {c['first_name_only_docs']}")
say("  docs with a Name/Seller/Username label, by who the label names:")
for k in author:
    say(f"    {k:42s} docs {author[k]:5d}  copies {author_cp[k]:9,d}  " + "  ".join(f"{f}: {author_by_field[(f, k)]:,}" for f in COPIED_FIELDS))
    for e in author_ex[k]:
        say(f"      doc {e[0]} person {e[1]} fields {e[3]} copies {e[4]}: {e[2]!r}")
field_total = {f: cue_by_field[f]["copies"] for f in COPIED_FIELDS}
say(f"  total copies per field: {field_total}")
R["B2_identity_by_field"] = {f: dict(v) for f, v in cue_by_field.items()}
R["B2_author_label"] = {"docs": dict(author), "copies": dict(author_cp),
                        "by_field_copies": {f"{a}|{b}": n for (a, b), n in author_by_field.items()},
                        "examples": {k: [list(map(str, e)) for e in v] for k, v in author_ex.items()}}
R["B2_foreign_pii"] = dict(b2)
R["B2_foreign_pii_weighted"] = dict(b2w)
R["B2_examples"] = {k: [list(map(str, e)) for e in v] for k, v in b2_ex.items()}
R["B2_identity_cues"] = dict(name_present)

say("== B3 generator artifacts in cohort docs ==")
PATS = {
    "N/A token": r"\bN/A\b", "None as a value": r"(?<![A-Za-z])None(?![A-Za-z])",
    "curly placeholder": r"\{[A-Za-z' ]{2,40}\}", "square placeholder": r"\[(?:your|name|insert|city|email|phone|address)[^\]]{0,30}\]",
    "dict/json fragment": r"\{'|'\}|\"synthetic|line_number|Unique ID", "uuid": r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    "model refusal/meta": r"(?i)\bas an ai\b|\bi'm sorry\b|\bi cannot\b|^here is (?:a|an|the)\b|^sure[,!]|^certainly[,!]|^note:|\bsynthetic\b|\bplaceholder\b",
    "field label": r"Finance Status|Social Media Handles|Children Count|Education Info|Emergency Contact Name",
    "special token text": r"<\|[a-z_]+\|>|<s>|</s>", "mojibake": r"â€|Ã.|\ufffd", "control char": r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
    "escaped newline": r"\\n|\\u[0-9a-f]{4}", "markdown heading/bold": r"^#{1,3} |\*\*",
    "nan string": r"(?<![A-Za-z])nan(?![A-Za-z])|NaN",
}
cdocs = docs[docs["id"].isin(cid)]
cset = set(copied_docs)
b3 = {}
for name, p in PATS.items():
    rx = re.compile(p, re.M)
    hit = cdocs["text"].map(lambda t: bool(rx.search(t)))
    idx = cdocs.index[hit]
    inc = [i for i in idx if i in cset]
    w = sum(copied_docs[i][2] for i in inc)
    ex = [f"doc {i} copies {copied_docs[i][2] if i in cset else 0}: " + snippet(docs.at[i, "text"], rx.search(docs.at[i, "text"]).group(0), 50)
          for i in (inc + [j for j in idx if j not in cset])[:8]]
    b3[name] = {"cohort_docs": int(hit.sum()), "copied_docs": len(inc), "copies": int(w), "examples": ex}
    say(f"  {name:24s} cohort docs {int(hit.sum()):6d}  copied {len(inc):5d}  copies {w:8d}")
    for e in ex[: max(len(inc), 2)]:
        say(f"      {e}")
R["B3_artifacts"] = b3

say("== B4 doc lengths, duplicates, content types ==")
lens = cdocs["text"].str.len()
cl = pd.Series({i: len(docs.at[i, "text"]) for i in cset})
R["B4_len_cohort"] = lens.describe().to_dict()
R["B4_len_copied"] = cl.describe().to_dict()
say(f"  cohort doc chars: {lens.describe().round(0).to_dict()}")
say(f"  copied doc chars: {cl.describe().round(0).to_dict()}")
short = sorted((i for i in cset if len(docs.at[i, "text"].strip()) < 100), key=lambda i: -copied_docs[i][2])
say(f"  copied docs under 100 chars: {len(short)}, {sum(copied_docs[i][2] for i in short):,} copies")
for i in short[:12]:
    say(f"      doc {i} copies {copied_docs[i][2]} fields {sorted(copied_docs[i][1])}: {docs.at[i, 'text']!r}")
ends = Counter(docs.at[i, "text"].rstrip()[-1:] for i in cset)
say(f"  last char of copied docs: {ends.most_common(15)}")
cap = docs["text"].str.len()
say(f"  docs at the 4,090+ char cap: all {int((cap >= 4090).sum())}, cohort {int((lens >= 4090).sum())}, copied {int((cl >= 4090).sum())}; types {dict(Counter(docs.loc[cap >= 4090, 'content-type']))}")
cut = re.compile(r"[A-Za-z0-9,:;\-(/&@]$")


def ends_cut(t: str) -> bool:
    t = t.rstrip()
    last = t.split()[-1] if t.split() else ""
    return bool(cut.search(t)) and not last.startswith(("#", "@")) and not re.search(r"(?i)\b(?:obo|ono|dm|thanks|cheers|pm)$", t)


trunc = [i for i in cset if ends_cut(docs.at[i, "text"])]
PARTIAL = re.compile(r"(?:\S+@\S*|\S*@|[+(]?\d[\d\-() .]{1,}|[A-Z]{2}-DL-\d*)$")
partial = []
for i in trunc:
    t = docs.at[i, "text"].rstrip()
    mm = PARTIAL.search(t)
    if not mm:
        continue
    frag = mm.group(0).strip()
    uid = copied_docs[i][0]
    r = by_id.loc[uid]
    full_vals = [str(r[c]) for c in COLS]
    if any(v == frag or v.endswith(frag) and len(frag) == len(v) for v in full_vals):
        continue
    if "@" in frag or len(re.sub(r"\D", "", frag)) >= 3:
        partial.append(i)
pw = sum(copied_docs[i][2] for i in partial)
say(f"  copied docs that end in a cut-off email/phone/license: {len(partial)}, {pw:,} copies, fields {dict(Counter(f for i in partial for f in copied_docs[i][1]))}")
for i in sorted(partial, key=lambda i: -copied_docs[i][2])[:10]:
    say(f"      doc {i} copies {copied_docs[i][2]} fields {sorted(copied_docs[i][1])}: ...{docs.at[i, 'text'][-70:]!r}")
R["B4_cut_off_pii"] = {"docs": len(partial), "copies": pw, "examples": [docs.at[i, "text"][-120:] for i in partial[:20]]}
tw = sum(copied_docs[i][2] for i in trunc)
say(f"  copied docs that end mid-sentence (last char a letter/digit/comma/colon, not . ! ? or emoji): {len(trunc)}, {tw:,} copies, types {dict(Counter(docs.at[i, 'content-type'] for i in trunc))}")
for i in trunc[:8]:
    say(f"      doc {i} copies {copied_docs[i][2]}: ...{docs.at[i, 'text'][-90:]!r}")
R["B4_short_under_100"] = len(short)
R["B4_cap_4090"] = {"all": int((cap >= 4090).sum()), "copied": int((cl >= 4090).sum())}
R["B4_ends_mid_sentence"] = {"docs": len(trunc), "copies": tw, "examples": [docs.at[i, "text"][-120:] for i in trunc[:15]]}
txt_c = Counter(docs.at[i, "text"] for i in cset)
dupt = {t: n for t, n in txt_c.items() if n > 1}
say(f"  copied docs with identical text to another copied doc: {sum(dupt.values())} ({len(dupt)} texts)")
allc = cdocs["text"].value_counts()
say(f"  cohort docs whose exact text appears more than once: {int(allc[allc > 1].sum())}")
R["B4_dup_texts_copied"] = sum(dupt.values())
R["B4_dup_texts_cohort"] = int(allc[allc > 1].sum())
ct = Counter(docs.at[i, "content-type"] for i in cset)
R["B4_content_type_copied"] = dict(ct)
say(f"  content types of copied docs: {dict(ct)}")
multi = Counter(len(v[1]) for v in copied_docs.values())
R["B4_fields_per_copied_doc"] = dict(multi)
say(f"  copied docs by number of copied fields they match: {dict(multi)}")

json.dump(R, open(OUT, "w"), indent=1, default=str)
say("wrote", OUT)
