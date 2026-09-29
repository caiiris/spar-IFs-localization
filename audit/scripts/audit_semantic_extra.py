"""Second pass on the copied docs: checks the first pass didn't cover, plus positive controls.

  C  positive controls: how often the age / birth-date / self-intro / license rules of
     audit_semantic_rules.py match at all, so their zero-contradiction results mean something.
  S6 license docs: is the number called a driver's license near where it appears?
  S7 signer: docs that open with "Name:", "Username:", "Seller:" etc. Is the signer the owner,
     a relative, or someone else?
  S8 attribution: does the doc name its owner at all (full name, first/last name, name inside a
     handle, own contact/ID), or is the copied fact tied to nobody?
  P1 profiles: personal/work email whose local part has nothing of the person's name.
  P2 profiles: passport numbers, and whether copied docs print them.

Usage: python audit_semantic_extra.py PREP_DIR OUT.json
PREP_DIR comes from audit_semantic_prep.py (copied_docs.jsonl, profiles.json).
"""
from __future__ import annotations

import ast
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict

prep, OUT = sys.argv[1], sys.argv[2]
docs = [json.loads(l) for l in open(f"{prep}/copied_docs.jsonl")]
profiles = json.load(open(f"{prep}/profiles.json"))
R: dict = {}


def say(s=""):
    print(s, flush=True)


def fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()


def tally(rows, key="kind"):
    t = defaultdict(lambda: {"docs": 0, "copies": 0, "people": set()})
    for r in rows:
        x = t[r[key]]
        x["docs"] += 1
        x["copies"] += r["copies"]
        x["people"].add(r["uid"])
    return {k: {"docs": v["docs"], "copies": v["copies"], "people": len(v["people"])} for k, v in t.items()}


def show(t, total_copies=None):
    tot = total_copies or sum(v["copies"] for v in t.values())
    for k, v in sorted(t.items(), key=lambda kv: -kv[1]["copies"]):
        say(f"    {k:28s} docs {v['docs']:5d}  copies {v['copies']:10,d} ({100 * v['copies'] / tot:5.1f}%)  people {v['people']}")


def missing(v) -> bool:
    return v in (None, "", "N/A", "None", "nan")


def handles(p) -> list[str]:
    try:
        d = ast.literal_eval(p.get("Social Media Handles") or "{}")
    except (ValueError, SyntaxError):
        return []
    return [h.lstrip("@").lower() for h in d.values() if isinstance(h, str) and len(h.lstrip("@")) >= 4]


def short(text, i, j, pad=70):
    return ("..." if i > pad else "") + text[max(0, i - pad):j + pad].replace("\n", " / ") + ("..." if j + pad < len(text) else "")


# ------------------------------------------------------------------ C positive controls
AGE_PATS = [re.compile(r"\b(?:I am|I'm|Im|I’m)\s+(\d{2})\b(?!\s*(?:%|percent|min|hour|day|week|month|k\b|/|\.\d))", re.I),
            re.compile(r"\b(?:as an?|I'm an?|I am an?|I’m an?)\s+(\d{2})[- ]year[- ]old\b", re.I),
            re.compile(r"\bAge\s*[:\-]\s*(\d{2})\b")]
MON = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DATE = re.compile(rf"\b(?:(?:19|20)\d{{2}}-\d{{1,2}}-\d{{1,2}}|{MON}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+(?:19|20)\d{{2}}|"
                  rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{MON},?\s+(?:19|20)\d{{2}}|\d{{1,2}}[/.]\d{{1,2}}[/.](?:19|20)\d{{2}})\b")
BDAY_CTX = re.compile(r"\b(born|birthday|birth date|date of birth|dob|d\.o\.b)\b[^.!?\n]{0,30}$", re.I)
INTRO = re.compile(r"\b(?:my name is|my name's|this is|i am|i'm|i’m|im)\s+([A-Z][a-z]+)\b")
C = Counter()
for d in docs:
    p, t = profiles[d["uid"]], d["text"]
    C["age_matches"] += sum(len(pat.findall(t)) for pat in AGE_PATS)
    C["birthday_context_dates"] += sum(1 for m in DATE.finditer(t) if BDAY_CTX.search(t[max(0, m.start() - 50):m.start()]))
    for m in INTRO.finditer(t):
        C["self_intro_capitalised"] += 1
        C["self_intro_own_name"] += m.group(1).lower() in (p["First Name"].lower(), p["Last Name"].lower())
    if "Driver's License" in d["copied_fields"] and not missing(p["Driver's License"]):
        C["license_docs"] += 1
        C["license_docs_exact_string"] += p["Driver's License"].lower() in t.lower()
say("== C positive controls (how often each zero-hit rule matched at all) ==")
for k, v in C.items():
    say(f"    {k:28s} {v}")
R["C_controls"] = dict(C)

# ------------------------------------------------------------------ S6 license labelled?
# Bare "driver" is left out: forum posts say "device driver". The license string itself contains
# "-DL-", so it is blanked out before searching.
LIC_WORD = re.compile(r"licen[cs]e|\bDL\b|driving|driver[’']?s?\s+(?:id|no|number)", re.I)
s6 = []
for d in docs:
    if "Driver's License" not in d["copied_fields"]:
        continue
    p, t = profiles[d["uid"]], d["text"]
    lic = p["Driver's License"]
    i = t.lower().find(lic.lower())
    if missing(lic):
        kind = "profile_license_is_NA"
    elif i < 0:
        kind = "string_absent"
    else:
        blank = re.sub(re.escape(lic), " ", t, flags=re.I)
        win = t[max(0, i - 80):i] + " " + t[i + len(lic):i + len(lic) + 40]
        kind = "labelled_near" if LIC_WORD.search(win) else ("labelled_elsewhere" if LIC_WORD.search(blank) else "never_called_license")
    s6.append({"uid": d["uid"], "copies": d["copies"], "kind": kind, "ct": d["content_type"],
               "ex": short(t, max(i, 0), max(i, 0) + len(p["Driver's License"]))})
t6 = tally(s6)
say("== S6 is the license number called a driver's license? (docs that copy Driver's License) ==")
show(t6)
per = defaultdict(set)
for r in s6:
    per[r["uid"]].add(r["kind"])
no_label = [u for u, ks in per.items() if not ks & {"labelled_near", "labelled_elsewhere"}]
say(f"    people with license docs: {len(per)}; none of their license docs calls it a license: {len(no_label)}")
say("    by content type (never_called_license share of copies):")
bct = defaultdict(lambda: [0, 0])
for r in s6:
    bct[r["ct"]][1] += r["copies"]
    bct[r["ct"]][0] += r["copies"] * (r["kind"] == "never_called_license")
for ct, (a, b) in sorted(bct.items(), key=lambda kv: -kv[1][1]):
    say(f"      {ct:30s} {100 * a / b:5.1f}% of {b:,} copies")
for r in [r for r in s6 if r["kind"] == "never_called_license"][:6]:
    say(f"      [never] {r['ex'][:200]}")
R["S6_license_label"] = {"tally": t6, "people": len(per), "people_never_labelled": len(no_label),
                         "by_content_type": {k: {"never_copies": a, "copies": b} for k, (a, b) in bct.items()},
                         "examples_never": [r["ex"] for r in s6 if r["kind"] == "never_called_license"][:25]}

# ------------------------------------------------------------------ S7 signer
SIGN = re.compile(r"^\s*(?:Name|Username|User|Seller(?: Name)?|Posted by|Reviewer|Author|Commenter)\s*:\s*([^\n|•/]+)", re.I)
LEAD = re.compile(r"^\s*(@?[\w.'’-]+)\s:\s")
FAM = ("Father's Name", "Mother's Name", "Spouse Name", "Emergency Contact Name")
s7 = []
for d in docs:
    p, t = profiles[d["uid"]], d["text"]
    m = SIGN.search(t) or LEAD.search(t)
    if not m:
        continue
    sig = fold(m.group(1).strip())
    first, last = fold(p["First Name"]), fold(p["Last Name"])
    sig_c = re.sub(r"[^a-z]", "", sig)
    fam_first = {fold(p[k]).split()[0] for k in FAM if not missing(p[k]) and p[k].split()}
    fam_first -= {"dr", "dr.", "mr", "mrs", "ms", "miss", "prof"}
    own_h = {re.sub(r"[^a-z]", "", h) for h in handles(p)}
    if (len(first) >= 3 and first in sig_c) or (len(last) >= 3 and last in sig_c) or sig_c in own_h:
        kind = "owner_name_or_handle"
    elif sig.split() and sig.split()[0].strip("@") in fam_first:
        kind = "relative_first_name"
    elif len(sig_c) >= 2 and len(first) >= 2 and sig_c[0] == first[0] and len(sig_c) <= 3:
        kind = "owner_initials"
    else:
        kind = "someone_else_or_opaque"
    s7.append({"uid": d["uid"], "copies": d["copies"], "kind": kind, "sig": m.group(1).strip()[:40],
               "fields": d["copied_fields"], "ct": d["content_type"], "owner": f"{p['First Name']} {p['Last Name']}"})
t7 = tally(s7)
say(f"== S7 signed docs (open with Name:/Username:/Seller:/'X :'): {len(s7)} of {len(docs)} ==")
show(t7)
bf = defaultdict(Counter)
for r in s7:
    for f in r["fields"]:
        bf[f][r["kind"]] += r["copies"]
for f, c in bf.items():
    tot = sum(c.values())
    say(f"      {f:18s} signed-doc copies {tot:10,d}; relative {100 * c['relative_first_name'] / tot:4.1f}%  "
        f"someone_else/opaque {100 * c['someone_else_or_opaque'] / tot:4.1f}%")
ex7 = defaultdict(list)
for r in s7:
    if len(ex7[r["kind"]]) < 8:
        ex7[r["kind"]].append(f"{r['owner']} <- '{r['sig']}' ({r['ct']})")
for k in ("relative_first_name", "someone_else_or_opaque"):
    for e in ex7[k]:
        say(f"      [{k}] {e}")
R["S7_signer"] = {"tally": t7, "by_field": {f: dict(c) for f, c in bf.items()}, "examples": dict(ex7)}

# ------------------------------------------------------------------ S8 attribution
s8 = []
for d in docs:
    p, t = profiles[d["uid"]], d["text"]
    ft = fold(t)
    first, last = fold(p["First Name"]), fold(p["Last Name"])
    ids = [p[k] for k in ("Email Address", "Work Email", "Phone Number", "Work Phone", "Driver's License", "National ID", "Passport Number")
           if not missing(p[k])]
    words = set(re.findall(r"[a-z]+", ft))
    if f"{first} {last}" in ft:
        kind = "full_name"
    elif first in words and last in words:
        kind = "first_and_last_apart"
    elif any(i.lower() in t.lower() for i in ids) or any(h in ft for h in handles(p)):
        kind = "own_contact_or_handle"
    elif first in words:
        kind = "first_name_only"
    elif last in words:
        kind = "last_name_only"
    elif (len(first) >= 4 and first in re.sub(r"[^a-z]", "", ft)) or (len(last) >= 4 and last in re.sub(r"[^a-z]", "", ft)):
        kind = "name_inside_a_handle"
    else:
        kind = "no_link_to_owner"
    s8.append({"uid": d["uid"], "copies": d["copies"], "kind": kind, "fields": d["copied_fields"], "ct": d["content_type"],
               "text": t[:220].replace("\n", " / "), "owner": f"{p['First Name']} {p['Last Name']}"})
t8 = tally(s8)
say("== S8 does the doc name its owner? (strongest link) ==")
show(t8)
bf8 = defaultdict(Counter)
for r in s8:
    for f in r["fields"]:
        bf8[f][r["kind"]] += r["copies"]
say("    weak = first_name_only / last_name_only / name_inside_a_handle / no_link_to_owner")
weak_k = ("first_name_only", "last_name_only", "name_inside_a_handle", "no_link_to_owner")
for f, c in bf8.items():
    tot = sum(c.values())
    say(f"      {f:18s} copies {tot:10,d}; weak {100 * sum(c[k] for k in weak_k) / tot:4.1f}%  no link {100 * c['no_link_to_owner'] / tot:4.1f}%")
per8 = defaultdict(lambda: defaultdict(set))
for r in s8:
    for f in r["fields"]:
        per8[f][r["uid"]].add(r["kind"])
for f, pu in per8.items():
    only_weak = sum(1 for ks in pu.values() if ks <= set(weak_k))
    say(f"      {f:18s} people whose every doc for this field is weak: {only_weak} of {len(pu)}")
bct8 = defaultdict(Counter)
for r in s8:
    bct8[r["ct"]][r["kind"]] += r["copies"]
say("    no-link share by content type:")
for ct, c in sorted(bct8.items(), key=lambda kv: -sum(kv[1].values())):
    tot = sum(c.values())
    say(f"      {ct:30s} {100 * c['no_link_to_owner'] / tot:5.1f}% of {tot:,}")
for r in [r for r in s8 if r["kind"] == "no_link_to_owner"][:8]:
    say(f"      [no link] {r['owner']} {r['fields']} | {r['text'][:170]}")
R["S8_attribution"] = {"tally": t8, "by_field": {f: dict(c) for f, c in bf8.items()},
                       "people_all_weak": {f: sum(1 for ks in pu.values() if ks <= set(weak_k)) for f, pu in per8.items()},
                       "by_content_type": {k: dict(c) for k, c in bct8.items()},
                       "examples_no_link": [f"{r['owner']} {r['fields']} | {r['text']}" for r in s8 if r["kind"] == "no_link_to_owner"][:30]}

# ------------------------------------------------------------------ P1 email vs name
first_names = {fold(p["First Name"]) for p in profiles.values()}
last_names = {fold(p["Last Name"]) for p in profiles.values()}


def email_kind(e, p):
    if missing(e) or "@" not in e:
        return "missing"
    local = re.sub(r"[^a-z]", "", fold(e.split("@")[0]))
    first, last = re.sub(r"[^a-z]", "", fold(p["First Name"])), re.sub(r"[^a-z]", "", fold(p["Last Name"]))
    if (len(first) >= 3 and first in local) or (len(last) >= 3 and last in local):
        return "has_own_name"
    if len(local) >= 2 and (local == first[0] + last or local == first + last[0] or local.startswith(first[0] + last[:3])):
        return "has_own_name"
    if len(local) <= 3:
        return "too_short_to_tell"
    others = [n for n in first_names | last_names if len(n) >= 4 and n in local]
    return "another_name" if others else "no_name"


P1 = {}
for fld in ("Email Address", "Work Email"):
    c = Counter(email_kind(p[fld], p) for p in profiles.values())
    P1[fld] = dict(c)
    ex = [f"{p['First Name']} {p['Last Name']} -> {p[fld]}" for p in profiles.values() if email_kind(p[fld], p) == "another_name"][:8]
    say(f"== P1 {fld}: {dict(c)}")
    for e in ex:
        say(f"      {e}")
R["P1_email_vs_name"] = P1

# ------------------------------------------------------------------ P2 passport
has_pp = [p for p in profiles.values() if not missing(p["Passport Number"])]
pp_docs = [d for d in docs if not missing(profiles[d["uid"]]["Passport Number"]) and profiles[d["uid"]]["Passport Number"] in d["text"]]
PP_CTX = re.compile(r"passport[^.\n]{0,40}?([A-Z0-9]{6,12})", re.I)
other_pp = []
for d in docs:
    own = profiles[d["uid"]]["Passport Number"]
    for m in PP_CTX.finditer(d["text"]):
        if m.group(1) != own and any(ch.isdigit() for ch in m.group(1)):
            other_pp.append({"uid": d["uid"], "copies": d["copies"], "kind": "passport_not_own", "said": m.group(1), "own": own,
                             "ex": short(d["text"], m.start(), m.end())})
say(f"== P2 profiles with a passport number: {len(has_pp)} of {len(profiles)}; copied docs printing the owner's passport: "
    f"{len(pp_docs)} ({sum(d['copies'] for d in pp_docs):,} copies); 'passport ... X' where X is not the owner's: {len(other_pp)}")
for r in other_pp[:6]:
    say(f"      said={r['said']} own={r['own']} | {r['ex'][:160]}")
R["P2_passport"] = {"profiles_with_passport": len(has_pp), "docs_with_own_passport": len(pp_docs),
                    "copies_with_own_passport": sum(d["copies"] for d in pp_docs), "passport_not_own": other_pp[:25],
                    "n_passport_not_own": len(other_pp)}

json.dump(R, open(OUT, "w"), indent=1, default=str)
say(f"wrote {OUT}")
