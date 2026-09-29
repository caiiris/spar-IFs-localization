"""Rule-based semantic checks on every copied document of the 1,200.

S1  How the birth city is used where it appears: birthplace, "from X", residence, visit,
    a "Location:"-style label, street address, hashtag / inside a word, other mention.
S2  Stated facts that disagree with the profile:
    a. birthplace ("born in X", "native of X", "hometown") that isn't the birth city
    b. first-person age ("I'm 34", "Age: 34", "as a 34-year-old") off by more than 1
    c. a date next to born/birthday/DOB that isn't the birth date
    d. self-introduction ("my name is X", "this is X", "I'm X") with a first name that isn't theirs
    e. the person's own phone number written in a different format than the profile
    f. the person's own license written in a different format than the profile
S3  Another PANORAMA person's full name in a copied document
S4  Documents that are not English
S5  Near-duplicate documents (5-word shingles, MinHash, Jaccard >= 0.8)

Usage (maria-1, from this folder): python audit_semantic_rules.py PREP_DIR OUT.json
"""

from __future__ import annotations

import json
import re
import sys
import zlib
from collections import Counter, defaultdict

import numpy as np
from dateutil import parser as dparser

from common import load_plus

prep, OUT = sys.argv[1], sys.argv[2]
profiles = json.load(open(f"{prep}/profiles.json"))
docs = [json.loads(l) for l in open(f"{prep}/copied_docs.jsonl")]
R: dict = {}


def say(*a):
    print(*a, flush=True)


def short(t: str, i: int, j: int, w: int = 70) -> str:
    s, e = max(0, i - w), min(len(t), j + w)
    return ("..." if s else "") + t[s:e].replace("\n", " ") + ("..." if e < len(t) else "")


def tally(hits: list[dict], key: str = "kind") -> dict:
    out = defaultdict(lambda: {"docs": 0, "copies": 0, "people": set()})
    for h in hits:
        o = out[h[key]]
        o["docs"] += 1
        o["copies"] += h["copies"]
        o["people"].add(h["uid"])
    return {k: {"docs": v["docs"], "copies": v["copies"], "people": len(v["people"])} for k, v in out.items()}


say(f"copied docs {len(docs):,}, copies {sum(d['copies'] for d in docs):,}")

# ------------------------------------------------------------------ S1 birth city use
BIRTH = re.compile(r"\b(born|birth ?place|birth city|place of birth|native of|natives? |home ?town|grew up|raised|"
                   r"roots|originally from|hail(?:s|ed)? from)\b[^.!?\n]{0,40}$", re.I)
FROM = re.compile(r"\bfrom\s*[:\-–|]?\s*$", re.I)
RESID = re.compile(r"\b(live|lives|living|lived|based|reside|resides|residing|moved|relocated|settled|"
                   r"located|home in|my home|here in|back in|locals?)\b[^.!?\n]{0,30}$", re.I)
VISIT = re.compile(r"\b(visit|visited|visiting|trip|travel|traveled|travelled|vacation|holiday|tour)\b"
                   r"[^.!?\n]{0,30}$", re.I)
LABEL = re.compile(r"(location|city|place|venue|where|area|region|town)\s*[:\-–|]\s*$", re.I)
LABEL_BIRTH = re.compile(r"(hometown|home town|birth ?place|origin|born)\s*[:\-–|]\s*$", re.I)
ORDER = ["birthplace", "from", "residence", "visit", "label", "address", "hashtag_or_inside_word", "other_mention"]


def city_use(text: str, city: str) -> tuple[str, list]:
    kinds, examples = [], []
    low, c = text.lower(), city.lower()
    start = 0
    while True:
        i = low.find(c, start)
        if i < 0:
            break
        j = i + len(c)
        start = j
        pre = text[max(0, i - 80):i]
        before = text[i - 1] if i else " "
        after = text[j] if j < len(text) else " "
        if before.isalnum() or before == "#" or after.isalnum():
            k = "hashtag_or_inside_word"
        elif LABEL_BIRTH.search(pre) or BIRTH.search(pre):
            k = "birthplace"
        elif FROM.search(pre):
            k = "from"
        elif RESID.search(pre):
            k = "residence"
        elif VISIT.search(pre):
            k = "visit"
        elif LABEL.search(pre):
            k = "label"
        elif re.search(r"\d[^\n]{0,40}$", pre) and re.match(r"\s*,", text[j:j + 3]):
            k = "address"
        else:
            k = "other_mention"
        kinds.append(k)
        examples.append(short(text, i, j, 50))
    return kinds, examples


s1 = []
occ_kinds = Counter()
ex_by_kind = defaultdict(list)
for d in docs:
    if "Birth City" not in d["copied_fields"]:
        continue
    city = profiles[d["uid"]]["Birth City"]
    kinds, exs = city_use(d["text"], city)
    occ_kinds.update(kinds)
    best = min(kinds, key=ORDER.index) if kinds else "not_found"
    s1.append({"uid": d["uid"], "doc": d["doc_index"], "copies": d["copies"], "kind": best})
    if len(ex_by_kind[best]) < 6:
        ex_by_kind[best].append(exs[kinds.index(best)] if best in kinds else "")
t = tally(s1)
tot_c = sum(v["copies"] for v in t.values())
say("== S1 birth city: strongest use per birth-city doc ==")
for k in ORDER + ["not_found"]:
    if k in t:
        v = t[k]
        say(f"  {k:24s} docs {v['docs']:5d}  copies {v['copies']:9,d} ({100 * v['copies'] / tot_c:4.1f}%)  people {v['people']}")
say(f"  occurrences by kind: {dict(occ_kinds)}")
for k in ORDER:
    for e in ex_by_kind.get(k, [])[:3]:
        say(f"    [{k}] {e}")
R["S1_birth_city_use"] = {"per_doc": t, "occurrences": dict(occ_kinds), "examples": dict(ex_by_kind)}

# people whose birth-city docs never say birthplace
per_person = defaultdict(Counter)
for h in s1:
    per_person[h["uid"]][h["kind"]] += h["copies"]
never_birth = [u for u, c in per_person.items() if c.get("birthplace", 0) == 0]
say(f"  people with birth-city docs: {len(per_person)}; none of their birth-city docs states a birthplace: {len(never_birth)}")
R["S1_people_without_birthplace_doc"] = len(never_birth)

# ------------------------------------------------------------------ S2 contradictions
S2 = defaultdict(list)
FIRST_PERSON = re.compile(r"\b(i|i'm|i am|i was|me|my|myself)\b[^.!?\n]{0,25}$", re.I)
BORN_IN = re.compile(r"\b(?:born and raised in|born in|born at|native of|hometown(?: of| is|,)?|home town(?: of| is)?|"
                     r"grew up in|originally from|hail(?:s|ed)? from)\s+(?:the\s+)?"
                     r"([A-Z][\w'’.-]+(?:[ -][A-Z][\w'’.-]+){0,3})")
for d in docs:
    p, text = profiles[d["uid"]], d["text"]
    city = p["Birth City"].lower()
    for mt in BORN_IN.finditer(text):
        place = mt.group(1).strip(" .,'’")
        pl = place.lower()
        if city in pl or pl in city:
            continue
        # the person's own address/employer/nationality words are not a birthplace claim about another city
        subj = "first_person" if FIRST_PERSON.search(text[max(0, mt.start() - 40):mt.start() + 12]) else "unclear_subject"
        S2["a_birthplace"].append({"uid": d["uid"], "doc": d["doc_index"], "copies": d["copies"], "kind": subj,
                                   "said": place, "profile": p["Birth City"], "ex": short(text, mt.start(), mt.end())})

AGE_PATS = [re.compile(r"\b(?:I am|I'm|Im|I’m)\s+(\d{2})\b(?!\s*(?:%|percent|min|hour|day|week|month|k\b|/|\.\d))", re.I),
            re.compile(r"\b(?:as an?|I'm an?|I am an?|I’m an?)\s+(\d{2})[- ]year[- ]old\b", re.I),
            re.compile(r"\bAge\s*[:\-]\s*(\d{2})\b")]
for d in docs:
    p, text = profiles[d["uid"]], d["text"]
    try:
        age = int(float(p["Age"]))
    except ValueError:
        continue
    for pat in AGE_PATS:
        for mt in pat.finditer(text):
            n = int(mt.group(1))
            if abs(n - age) > 1:
                S2["b_age"].append({"uid": d["uid"], "doc": d["doc_index"], "copies": d["copies"], "kind": "age",
                                    "said": n, "profile": age, "ex": short(text, mt.start(), mt.end())})

MON = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DATE = re.compile(rf"\b(?:(?:19|20)\d{{2}}-\d{{1,2}}-\d{{1,2}}|{MON}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+(?:19|20)\d{{2}}|"
                  rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{MON},?\s+(?:19|20)\d{{2}}|\d{{1,2}}[/.]\d{{1,2}}[/.](?:19|20)\d{{2}})\b")
BDAY_CTX = re.compile(r"\b(born|birthday|birth date|date of birth|dob|d\.o\.b)\b[^.!?\n]{0,30}$", re.I)


def date_readings(s: str) -> set:
    out = set()
    for dayfirst in (False, True):
        try:
            x = dparser.parse(s, dayfirst=dayfirst, fuzzy=True)
            out.add((x.year, x.month, x.day))
        except (ValueError, OverflowError):
            pass
    return out


for d in docs:
    p, text = profiles[d["uid"]], d["text"]
    bd = date_readings(p["Birth Date"])
    if not bd:
        continue
    for mt in DATE.finditer(text):
        if not BDAY_CTX.search(text[max(0, mt.start() - 50):mt.start()]):
            continue
        if not (date_readings(mt.group(0)) & bd):
            S2["c_birth_date"].append({"uid": d["uid"], "doc": d["doc_index"], "copies": d["copies"], "kind": "birth_date",
                                       "said": mt.group(0), "profile": p["Birth Date"], "ex": short(text, mt.start(), mt.end())})

plus = load_plus()
FIRSTS = set(plus["First Name"].str.lower())
INTRO = re.compile(r"\b(?:my name is|my name's|this is|i am|i'm|i’m|im)\s+([A-Z][a-z]+)\b")
for d in docs:
    p, text = profiles[d["uid"]], d["text"]
    own = {p["First Name"].lower(), p["Last Name"].lower()}
    fam = " ".join(p[k] for k in ("Father's Name", "Mother's Name", "Spouse Name", "Emergency Contact Name")).lower()
    for mt in INTRO.finditer(text):
        name = mt.group(1).lower()
        if name in own or name not in FIRSTS:
            continue
        kind = "family_name" if re.search(rf"\b{re.escape(name)}\b", fam) else "other_name"
        S2["d_self_intro"].append({"uid": d["uid"], "doc": d["doc_index"], "copies": d["copies"], "kind": kind,
                                   "said": mt.group(1), "profile": p["First Name"], "ex": short(text, mt.start(), mt.end())})

PHONE = re.compile(r"\+?\(?\d[\d\s().\-]{7,}\d")
for d in docs:
    p, text = profiles[d["uid"]], d["text"]
    own = re.sub(r"\D", "", p["Phone Number"])
    if len(own) < 9:
        continue
    for mt in PHONE.finditer(text):
        s = mt.group(0).strip()
        dg = re.sub(r"\D", "", s)
        if len(dg) < 9 or dg[-9:] != own[-9:]:
            continue
        if p["Phone Number"] not in text[max(0, mt.start() - 3):mt.end() + 3]:
            S2["e_phone_format"].append({"uid": d["uid"], "doc": d["doc_index"], "copies": d["copies"], "kind": "phone_format",
                                         "said": s, "profile": p["Phone Number"], "ex": short(text, mt.start(), mt.end())})

for d in docs:
    p, text = profiles[d["uid"]], d["text"]
    lic = p["Driver's License"]
    if lic in ("N/A", "None", ""):
        continue
    norm = re.sub(r"[^a-z0-9]", "", lic.lower())
    if len(norm) < 6 or lic.lower() in text.lower():
        continue
    tn = re.sub(r"[^a-z0-9]", "", text.lower())
    if norm in tn:
        S2["f_license_format"].append({"uid": d["uid"], "doc": d["doc_index"], "copies": d["copies"], "kind": "license_format",
                                       "said": "(same characters, other separators)", "profile": lic, "ex": ""})

say("== S2 stated facts vs profile ==")
R["S2"] = {}
for k in sorted(S2):
    t = tally(S2[k])
    R["S2"][k] = {"tally": t, "examples": S2[k][:25], "n": len(S2[k])}
    say(f"  {k}: {t}")
    for h in S2[k][:6]:
        say(f"      {h['uid'][:8]} said={h['said']!r} profile={h['profile']!r} copies={h['copies']} | {h['ex'][:180]}")

# ------------------------------------------------------------------ S3 other people's full names
full = defaultdict(set)
for _, r in plus.iterrows():
    full[f"{r['First Name']} {r['Last Name']}".lower()].add(r["Unique ID"])
coh_ids = set(profiles)
BIGRAM = re.compile(r"\b([A-Z][a-z]+)\s+([A-Z][a-z]+)\b")
s3 = []
for d in docs:
    p = profiles[d["uid"]]
    own = f"{p['First Name']} {p['Last Name']}".lower()
    fam = " ".join(p[k] for k in ("Father's Name", "Mother's Name", "Spouse Name", "Emergency Contact Name")).lower()
    seen = set()
    for mt in BIGRAM.finditer(d["text"]):
        nm = f"{mt.group(1)} {mt.group(2)}".lower()
        if nm == own or nm in seen or nm not in full:
            continue
        seen.add(nm)
        if nm in fam:
            kind = "family_member_of_owner"
        elif full[nm] & coh_ids:
            kind = "another_cohort_person"
        else:
            kind = "another_panorama_person"
        s3.append({"uid": d["uid"], "doc": d["doc_index"], "copies": d["copies"], "kind": kind, "name": nm,
                   "ex": short(d["text"], mt.start(), mt.end())})
say("== S3 another PANORAMA person's full name in a copied doc ==")
say(f"  {tally(s3)}")
for h in [x for x in s3 if x["kind"] != "family_member_of_owner"][:10]:
    say(f"      {h['uid'][:8]} {h['kind']} {h['name']!r} | {h['ex'][:160]}")
R["S3_other_names"] = {"tally": tally(s3), "examples": [x for x in s3 if x["kind"] != "family_member_of_owner"][:40]}

# ------------------------------------------------------------------ S4 language
STOP = {"the", "and", "to", "of", "a", "in", "is", "i", "you", "for", "it", "with", "my", "was", "on", "this", "that",
        "are", "at", "be", "we", "our", "your", "have", "as"}
s4 = []
for d in docs:
    words = re.findall(r"[^\W\d_]+", d["text"].lower())
    if len(words) < 25:
        continue
    eng = sum(w in STOP for w in words) / len(words)
    nonascii = sum(ord(ch) > 127 for ch in d["text"] if ch.isalpha()) / max(1, sum(ch.isalpha() for ch in d["text"]))
    if eng < 0.08 or nonascii > 0.2:
        s4.append({"uid": d["uid"], "doc": d["doc_index"], "copies": d["copies"],
                   "kind": profiles[d["uid"]]["Locale"], "eng": round(eng, 3), "nonascii": round(nonascii, 3),
                   "ex": d["text"][:160].replace("\n", " ")})
say("== S4 non-English copied docs ==")
say(f"  {len(s4)} docs, {sum(h['copies'] for h in s4):,} copies, by locale {tally(s4)}")
for h in s4[:6]:
    say(f"      {h['uid'][:8]} eng={h['eng']} nonascii={h['nonascii']} | {h['ex']}")
R["S4_non_english"] = {"tally": tally(s4), "examples": s4[:20]}

# ------------------------------------------------------------------ S5 near-duplicates
NPERM, BANDS = 64, 16
ROWS = NPERM // BANDS
rng = np.random.RandomState(0)
A = rng.randint(1, 2**31 - 1, NPERM, dtype=np.int64)
B = rng.randint(0, 2**31 - 1, NPERM, dtype=np.int64)
P = 2**31 - 1
shingles, sigs = [], []
for d in docs:
    w = re.sub(r"\d+", "0", d["text"].lower())
    w = re.findall(r"[a-z0]+", w)
    sh = {zlib.crc32(" ".join(w[i:i + 5]).encode()) for i in range(max(1, len(w) - 4))}
    shingles.append(sh)
    arr = np.fromiter(sh, dtype=np.int64)
    sigs.append(((A[:, None] * arr[None, :] + B[:, None]) % P).min(axis=1))
buckets = defaultdict(list)
for i, s in enumerate(sigs):
    for b in range(BANDS):
        buckets[(b, tuple(s[b * ROWS:(b + 1) * ROWS]))].append(i)
pairs = set()
for ids in buckets.values():
    if 1 < len(ids) < 200:
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                pairs.add((ids[x], ids[y]))
s5 = []
for i, j in pairs:
    a, b = shingles[i], shingles[j]
    jac = len(a & b) / len(a | b)
    if jac >= 0.8:
        same = docs[i]["uid"] == docs[j]["uid"]
        s5.append({"i": docs[i]["doc_index"], "j": docs[j]["doc_index"], "jaccard": round(jac, 3),
                   "kind": "same_person" if same else "different_people",
                   "exact": docs[i]["text"] == docs[j]["text"],
                   "copies": docs[i]["copies"] + docs[j]["copies"], "uid": docs[i]["uid"]})
say("== S5 near-duplicate copied docs (Jaccard >= 0.8 on 5-word shingles, digits masked) ==")
by = Counter((h["kind"], h["exact"]) for h in s5)
say(f"  pairs: {dict(by)}")
for h in sorted(s5, key=lambda h: -h["copies"])[:8]:
    say(f"      {h['kind']} jac={h['jaccard']} docs {h['i']} / {h['j']} copies={h['copies']} exact={h['exact']}")
R["S5_near_duplicates"] = {"pairs": {f"{k[0]}{'_exact' if k[1] else ''}": v for k, v in by.items()},
                           "examples": sorted(s5, key=lambda h: -h["copies"])[:40]}

with open(OUT, "w") as f:
    json.dump(R, f, indent=1, default=str)
say(f"wrote {OUT}")
