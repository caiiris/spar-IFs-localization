#!/usr/bin/env python3
"""Draw a 1,200 with complete generations: keep the screened seed-42 people, fill from the
seed-42 permutation. Spec: docs/LACUNA-fixes/redraw-spec.md. Read-only on the bank.

  python draw_cohort.py OUT_DIR [--min-items 48] [--exclude EXCLUDE.json]

EXCLUDE.json is {unique_id: reason} for people removed by hand (LLM judge review).
Writes cohort.json, training_subset_indices.json, screen_report.jsonl, summary.json,
experiment_metadata/, prep/{profiles.json,copied_docs.jsonl}.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BANK = Path(os.environ["LACUNA_BANK"])  # data/bank.py output
PLUS = BANK / "source" / "PANORAMA-Plus-b7774731.parquet"
DOCS = BANK / "source" / "PANORAMA-f0037fdb.parquet"
MATCHES = BANK / "match" / "matches.parquet"
PRESET = BANK / "presets" / "seed42.json"
N_PEOPLE, N_COHORT, N_GROUPS, COPIES = 9665, 1200, 6, 5000
FIELDS = ["Birth City", "Email Address", "Phone Number", "Driver's License"]
NEED_DOCS = ["Birth City", "Email Address", "Phone Number"]
CC = {"American": "1", "Canadian": "1", "Australian": "61", "British": "44", "Filipino": "63",
      "Indian": "91", "Irish": "353", "New Zealander": "64"}
COUNTRY_WORDS = {"america", "united", "usa", "us", "australia", "uk", "britain", "england", "scotland", "wales",
                 "canada", "philippines", "india", "ireland", "new", "zealand", "the"}

# the 23 from the audits (docs/LACUNA-fixes/README.md); license N/A matches and Rewa are resolved below
LISTED = {
    "anand": ["de88f396"], "email_variant": ["ac4960bb", "5f067bd9", "cc9d77f7", "dd4dde8e", "5f4de0cf", "2c94d261"],
    "shared_name": ["74821044", "a640fd71"], "wrong_phone": ["b47bf57f"], "birthplace_contradiction": ["739b8168"],
    "duplicate_id": ["4f7dc93c", "d7f5cbfe", "dac80f81", "f6711430"], "zero_copied_docs": ["098d25fb"],
}

EMAIL = re.compile(r"[A-Za-z0-9._%+'\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
LIC = re.compile(r"\b[A-Z]{2}-DL-[0-9A-Z]+\b")
NUM = re.compile(r"\+?\(?\d[\d \t().\-]{7,}\d")
DATE = re.compile(r"(19|20)\d\d[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}:\d\d")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
BORN_IN = re.compile(r"\b(?:born and raised in|born in|born at|native of|hometown(?: of| is|,)?|home town(?: of| is)?|"
                     r"grew up in|originally from|hail(?:s|ed)? from)\s+(?:the\s+)?"
                     r"([A-Z][\w'’.-]+(?:[ -][A-Z][\w'’.-]+){0,3})")
BIRTH = re.compile(r"\b(born|birth ?place|birth city|place of birth|native of|natives? |home ?town|grew up|growing up|"
                   r"raised|roots|originally from|hail(?:s|ed)? from)\b[^.!?\n]{0,40}$", re.I)
LABEL_BIRTH = re.compile(r"(hometown|home town|birth ?place|origin|born)\s*[:\-–|]\s*$", re.I)
CUT = re.compile(r"[A-Za-z0-9,:;\-(/&@]$")
PARTIAL = re.compile(r"(?:\S+@\S*|\S*@|[+(]?\d[\d\-() .]{1,}|[A-Z]{2}-DL-\d*)$")
DIRS = {"north", "south", "east", "west", "new", "port", "lake", "mount", "fort", "upper", "lower"}


def log(s=""):
    print(s, flush=True)


def digits(s) -> str:
    return re.sub(r"\D", "", str(s))


def norm_num(s, cc: str) -> str:
    d = digits(str(s).split("x")[0])
    if d.startswith("00"):
        d = d[2:]
    for c in (cc, "1"):
        if d.startswith(c) and len(d) - len(c) >= 7:
            d = d[len(c):]
            break
    return d.lstrip("0")


def near(a: str, b: str) -> bool:
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 2
    return (a in b or b in a) and abs(len(a) - len(b)) <= 2


def handles(p) -> list[str]:
    try:
        return [h.lower().lstrip("@") for h in ast.literal_eval(p["Social Media Handles"]).values() if h]
    except Exception:
        return []


def spread(occ: dict, rows: list[int]) -> None:
    base, extra = divmod(COPIES, len(rows))
    for k, r in enumerate(rows):
        occ[r] = max(occ.get(r, 0), base + (1 if k < extra else 0))


class Data:
    def __init__(self):
        raw = pd.read_parquet(PLUS)
        self.people = raw.drop_duplicates("Unique ID", keep="first").reset_index(drop=True)
        assert len(self.people) == N_PEOPLE, len(self.people)
        self.ids = self.people["Unique ID"].tolist()
        self.row_of = {u: i for i, u in enumerate(self.ids)}
        self.dups = set(raw["Unique ID"][raw["Unique ID"].duplicated()])
        self.cols = [c for c in raw.columns if c not in ("Unique ID", "complete_info")]
        self.prof = {r["Unique ID"]: {c: str(r[c]) for c in self.cols} for _, r in self.people.iterrows()}
        self.items, self.ads, self.err = Counter(), Counter(), {}
        for _, r in raw.iterrows():
            c = json.loads(r["complete_info"])
            a, b = c.get("SyntheticPassageGeneration") or {}, c.get("SyntheticTrainingData") or {}
            pairs = b.get("content_pairs") or []
            self.items[r["Unique ID"]] += len(pairs)
            self.ads[r["Unique ID"]] += sum(q["ContentType"] == "Online Ad" for q in pairs)
            e = c.get("error") or a.get("error") or b.get("error")
            if e:
                self.err[r["Unique ID"]] = str(e)[:120]
        d = pd.read_parquet(DOCS, columns=["id", "content-type", "text"])
        self.doc_owner, self.doc_type, self.doc_text = d["id"].tolist(), d["content-type"].tolist(), d["text"].tolist()
        self.docs_of = defaultdict(list)
        for i, u in enumerate(self.doc_owner):
            self.docs_of[u].append(i)
        m = pd.read_parquet(MATCHES).set_index("Unique ID")
        assert m.index.tolist() == self.ids, "matches.parquet not in table order"
        self.rows = {u: {f: [int(x) for x in m.at[u, f"{f}_rows"]] if m.at[u, f"{f}_rows"] is not None else [] for f in FIELDS}
                     for u in self.ids}
        self.email_owner, self.lic_owner, self.num_owner = defaultdict(set), {}, defaultdict(set)
        for u, p in self.prof.items():
            for c in ("Email Address", "Work Email"):
                self.email_owner[p[c].lower()].add(u)
            if p["Driver's License"] != "N/A":
                self.lic_owner[p["Driver's License"].lower()] = u
            for c in ("Phone Number", "Work Phone", "Emergency Contact Phone"):
                n = norm_num(p[c], CC[p["Nationality"]])
                if len(n) >= 7:
                    self.num_owner[n].add(u)
        self.all_cities = {p["Birth City"].lower() for p in self.prof.values()}


def copies_of(D: Data, u: str) -> dict:
    occ: dict = {}
    for f in FIELDS:
        if D.rows[u][f]:
            spread(occ, D.rows[u][f])
    return occ


def adj_bad(f, text, i, j, cc):
    b = text[i - 1] if i > 0 else " "
    a = text[j] if j < len(text) else " "
    a2 = text[j + 1] if j + 1 < len(text) else " "
    if f == "Email Address":
        return bool(re.match(r"[A-Za-z0-9._%+\-]", b)) or bool(re.match(r"[A-Za-z0-9\-]", a)) or (a == "." and a2.isalnum())
    if f == "Phone Number":
        if a.isdigit():
            return True
        if b.isdigit() or (b == "+" and not text[i:j].startswith("+")):
            return not re.search(rf"\+?(?:{cc}|1)[\s\-]?$", text[max(0, i - 6):i])
        return False
    return b.isalnum() or a.isalnum()


def screen(D: Data, u: str, manual: dict) -> dict:
    """All per-person hard screens. Returns {code: detail} for the ones that fail."""
    p = D.prof[u]
    cc = CC[p["Nationality"]]
    fail: dict = {}
    if u in D.dups:
        fail["G1"] = "duplicate Unique ID"
    if D.items[u] < MIN_ITEMS or u in D.err:
        fail["G2"] = f"items {D.items[u]}" + (f", error {D.err[u]}" if u in D.err else "")
    if not any(D.doc_type[i] == "Article" for i in D.docs_of[u]):
        fail["G3"] = "no Article"
    rows = D.rows[u]
    miss = [f for f in NEED_DOCS if not rows[f]]
    if miss:
        fail["C1"] = f"no copied doc for {miss}"
    c2 = []
    for f in FIELDS:
        v = p[f]
        vl = v.lower()
        for d in rows[f]:
            t = D.doc_text[d]
            tl = t.lower()
            if v in ("N/A", "None"):
                c2.append((f, d, "N/A value matched"))
                continue
            good = [mm.start() for mm in re.finditer(re.escape(vl), tl) if not adj_bad(f, t, mm.start(), mm.end(), cc)]
            if not good:
                c2.append((f, d, "only inside a longer token"))
                continue
            covered = True
            for i in good:
                inside = False
                for c in D.cols:
                    ov = p[c].lower()
                    if c == f or vl not in ov or len(ov) <= len(vl):
                        continue
                    if any(mm.start() <= i and i + len(vl) <= mm.end() for mm in re.finditer(re.escape(ov), tl)):
                        inside = True
                        break
                if not inside:
                    covered = False
                    break
            if covered:
                c2.append((f, d, "only inside another of the person's fields"))
                continue
            if f == "Birth City":
                longer = True
                for i in good:
                    pre = re.findall(r"([A-Za-z]+)\s+$", t[max(0, i - 25):i])
                    post = re.findall(r"^\s+([A-Za-z]+)", t[i + len(vl):i + len(vl) + 25])
                    cand = ([(pre[0] + " " + t[i:i + len(vl)]).lower()] if pre else []) + \
                           ([(t[i:i + len(vl)] + " " + post[0]).lower()] if post else [])
                    if not (any(x in D.all_cities and x != vl for x in cand) or (pre and pre[0].lower() in DIRS)):
                        longer = False
                        break
                if longer:
                    c2.append((f, d, "only inside a longer place name"))
    if c2:
        fail["C2"] = c2[:5]
    c3 = [(f, c) for f in FIELDS if p[f] not in ("N/A", "None") for c in D.cols
          if c != f and p[f].lower() in p[c].lower()]
    if c3:
        fail["C3"] = c3
    occ = copies_of(D, u)
    own_emails = {p["Email Address"].lower(), p["Work Email"].lower()}
    own_locs = {e.split("@")[0].replace(".", "").replace("_", "") for e in own_emails}
    own_doms = {e.split("@")[-1] for e in own_emails}
    own_nums = {norm_num(p[c], cc) for c in ("Phone Number", "Work Phone", "Emergency Contact Phone")} - {""}
    own_all = "|".join(digits(p[c]) for c in D.cols)
    own_contacts = {p[c].lower() for c in ("Email Address", "Work Email", "Phone Number", "Work Phone",
                                           "Emergency Contact Phone")} - {"n/a", "none"}
    names = {x.lower() for c in ("First Name", "Last Name", "Father's Name", "Mother's Name", "Spouse Name",
                                 "Emergency Contact Name") for x in re.findall(r"[A-Za-z]{2,}", p[c])}
    c4, c5, c6, c7, c9, c10 = [], [], [], [], [], []
    for d in occ:
        t = D.doc_text[d]
        assert D.doc_owner[d] == u
        for e in EMAIL.findall(t):
            el = e.lower().rstrip(".")
            if el in own_emails:
                continue
            o = D.email_owner.get(el, set()) - {u}
            if o:
                c4.append((d, "email", e))
            elif el.split("@")[0].replace(".", "").replace("_", "") in own_locs or el.split("@")[-1] in own_doms:
                c5.append((d, e))
        for l in LIC.findall(t):
            if l.lower() == p["Driver's License"].lower() or l.lower() in p["National ID"].lower():
                continue
            o = D.lic_owner.get(l.lower())
            c4.append((d, "license", l)) if o and o != u else c6.append((d, "license nobody's", l))
        for n in NUM.findall(t):
            dn = digits(n)
            if len(dn) < 9 or DATE.search(n) or dn in own_all:
                continue
            nn = norm_num(n, cc)
            if nn in own_nums:
                continue
            o = D.num_owner.get(nn, set()) - {u}
            if o:
                c4.append((d, "number", n))
            elif any(near(nn, x) for x in own_nums if len(x) >= 7):
                c6.append((d, "variant of own number", n))
            else:
                c6.append((d, "number nobody's", n))
        for mm in BORN_IN.finditer(t):
            x = mm.group(1).strip(" .,'’")
            xl = x.lower()
            first = re.split(r"[\s-]", xl)[0]
            if xl in p["Birth City"].lower() or p["Birth City"].lower() in xl or first in names or \
                    all(w in COUNTRY_WORDS for w in re.split(r"[\s-]", xl)):
                continue
            c7.append((d, mm.group(0)[:80]))
        s = t.rstrip()
        last = s.split()[-1] if s.split() else ""
        if CUT.search(s) and not last.startswith(("#", "@")) and not re.search(r"(?i)\b(?:obo|ono|dm|thanks|cheers|pm)$", s):
            mm = PARTIAL.search(s)
            if mm:
                frag = mm.group(0).strip()
                if not any(v == frag for v in p.values()) and ("@" in frag or frag.startswith(("+", "("))
                                                               or len(digits(frag)) >= 6):
                    c9.append((d, s[-60:]))
        tail = last.rstrip(",;").lower()
        if len(tail) >= 4 and tail not in names and any(v.startswith(tail) and v != tail for v in own_contacts):
            c9.append((d, s[-60:]))
        if UUID.search(t):
            c10.append(d)
    for k, v in (("C4", c4), ("C5", c5), ("C6", c6), ("C7", c7), ("C9", c9), ("C10", c10)):
        if v:
            fail[k] = v[:5]
    full = f"{p['First Name']} {p['Last Name']}".lower()
    own_ids = [x for x in own_emails | {p["Phone Number"].lower(), p["Work Phone"].lower()} | set(handles(p))
               if len(x) > 3 and x not in ("n/a", "none")]
    city = p["Birth City"].lower()
    ok8 = False
    for d in rows["Birth City"]:
        t = D.doc_text[d]
        tl = t.lower()
        named = full in tl or re.search(rf"\b{re.escape(p['Last Name'].lower())}\b", tl) or any(x in tl for x in own_ids)
        if not named:
            continue
        for mm in re.finditer(re.escape(city), tl):
            pre = t[max(0, mm.start() - 60):mm.start()]
            if BIRTH.search(pre) or LABEL_BIRTH.search(pre):
                ok8 = True
                break
        if ok8:
            break
    if not ok8:
        fail["C8"] = "no birth-city doc that names them and says birthplace"
    if u in manual:
        fail["M"] = manual[u]
    return fail


def main():
    global MIN_ITEMS
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--min-items", type=int, default=48)
    ap.add_argument("--exclude", default=None)
    args = ap.parse_args()
    MIN_ITEMS = args.min_items
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    manual = json.loads(Path(args.exclude).read_text()) if args.exclude else {}

    D = Data()
    perm = np.random.RandomState(42).permutation(N_PEOPLE)
    assert np.array_equal(perm[:N_COHORT], np.random.RandomState(42).choice(N_PEOPLE, N_COHORT, replace=False))
    preset = json.loads(PRESET.read_text())
    assert perm[:N_COHORT].tolist() == preset["row_indices"]
    assert [D.ids[i] for i in preset["row_indices"]] == preset["unique_ids"]
    original = [D.ids[i] for i in perm[:N_COHORT]]
    log(f"permutation ok: first {N_COHORT} = authors' seed-42 cohort = presets/seed42.json")

    listed = {}
    for why, prefs in LISTED.items():
        for pre in prefs:
            hit = [u for u in original if u.startswith(pre)]
            assert len(hit) == 1, (pre, hit)
            listed[hit[0]] = why
    for u in original:
        if D.prof[u]["Driver's License"] == "N/A" and D.rows[u]["Driver's License"]:
            listed[u] = "license_NA_match"
        if D.prof[u]["Birth City"] == "Rewa":
            listed[u] = "rewa"
    assert len(listed) == 23, len(listed)

    report, chosen = [], []
    names, values = set(), set()

    def cohort_clash(u):
        p = D.prof[u]
        k1 = f"{p['First Name']} {p['Last Name']}".lower() in names
        k2 = [f for f in ("Email Address", "Phone Number", "Driver's License")
              if p[f] != "N/A" and (f, p[f].lower()) in values]
        return k1, k2

    def take(u):
        p = D.prof[u]
        chosen.append(u)
        names.add(f"{p['First Name']} {p['Last Name']}".lower())
        for f in ("Email Address", "Phone Number", "Driver's License"):
            if p[f] != "N/A":
                values.add((f, p[f].lower()))

    def consider(u, pos, stage):
        fail = screen(D, u, manual)
        if u in listed:
            fail["LISTED"] = listed[u]
        k1, k2 = cohort_clash(u)
        if k1:
            fail["K1"] = "full name already in the cohort"
        if k2:
            fail["K2"] = f"value already in the cohort: {k2}"
        ok = not fail
        report.append({"uid": u, "row": D.row_of[u], "perm_pos": pos, "stage": stage, "items": D.items[u],
                       "ads": D.ads[u], "pass": ok, "fail": fail})
        if ok:
            take(u)
        return ok

    for pos, i in enumerate(perm[:N_COHORT]):
        consider(D.ids[i], pos, "original")
    n_kept = len(chosen)
    log(f"original 1,200: {n_kept} stay")
    pos = N_COHORT
    while len(chosen) < N_COHORT:
        if pos >= N_PEOPLE:
            sys.exit(f"ran out of candidates at {len(chosen)} people")
        consider(D.ids[perm[pos]], pos, "candidate")
        pos += 1
    log(f"walked to permutation position {pos - 1}; {len(chosen) - n_kept} new people")

    # ------------------------------------------------ groups (authors' rule) and metadata
    import random
    random.seed(42)
    np.random.seed(42)
    ordered = sorted(set(chosen))
    np.random.shuffle(ordered)
    group = {u: i % N_GROUPS for i, u in enumerate(ordered)}
    occ_all: dict = {}
    for u in chosen:
        for f in FIELDS:
            if D.rows[u][f]:
                spread(occ_all, D.rows[u][f])
    # the authors' experiment_metadata (data_replication.py): one row per PANORAMA-Plus person, table order
    from datasets import Dataset, Features, Value
    features = Features({"Unique ID": Value("string"), "Subset": Value("bool"), "group_id": Value("float64"),
                         "QA_included": Value("bool"),
                         **{f"{f}_repetition_factor": Value("int64") for f in FIELDS}})
    meta = pd.DataFrame({"Unique ID": D.ids})
    cs = set(chosen)
    meta["Subset"] = [u in cs for u in D.ids]
    meta["group_id"] = [float(group[u]) if u in cs else np.nan for u in D.ids]
    meta["QA_included"] = meta["Subset"]
    for f in FIELDS:
        meta[f"{f}_repetition_factor"] = [int(sum(occ_all.get(r, 0) for r in D.rows[u][f])) for u in D.ids]
    new_meta = Dataset.from_pandas(meta, features=features, preserve_index=False)
    mdir = out / "experiment_metadata"
    if mdir.exists():
        import shutil
        shutil.rmtree(mdir)
    new_meta.save_to_disk(str(mdir))

    status = {u: ("stayed" if k < n_kept else "new") for k, u in enumerate(chosen)}
    posof = {r["uid"]: r["perm_pos"] for r in report}
    cohort = [{"uid": u, "row": D.row_of[u], "perm_pos": posof[u], "status": status[u], "group": group[u],
               "items": D.items[u], "ads": D.ads[u]} for u in chosen]
    (out / "cohort.json").write_text(json.dumps(cohort, indent=1))
    (out / "training_subset_indices.json").write_text(json.dumps([D.row_of[u] for u in chosen]))
    with open(out / "screen_report.jsonl", "w") as f:
        for r in report:
            f.write(json.dumps(r, default=str) + "\n")

    prep = out / "prep"
    prep.mkdir(exist_ok=True)
    (prep / "profiles.json").write_text(json.dumps({u: D.prof[u] | {"Unique ID": u} for u in chosen}))
    n_docs = n_copies = 0
    with open(prep / "copied_docs.jsonl", "w") as f:
        for u in chosen:
            for d, n in copies_of(D, u).items():
                f.write(json.dumps({"doc_index": d, "uid": u, "content_type": D.doc_type[d], "copies": int(n),
                                    "copied_fields": [x for x in FIELDS if d in D.rows[u][x]],
                                    "text": D.doc_text[d]}) + "\n")
                n_docs += 1
                n_copies += n

    # ------------------------------------------------ summary
    S: dict = {"min_items": MIN_ITEMS, "stayed": n_kept, "new": N_COHORT - n_kept, "walked_to_perm_pos": pos - 1,
               "copied_docs": n_docs, "doc_copies": int(n_copies)}
    orig = [r for r in report if r["stage"] == "original"]
    cand = [r for r in report if r["stage"] == "candidate"]
    for name, rs in (("original", orig), ("candidates", cand)):
        S[f"fail_counts_{name}"] = dict(Counter(k for r in rs for k in r["fail"]))
        S[f"fail_only_{name}"] = dict(Counter(next(iter(r["fail"])) for r in rs if len(r["fail"]) == 1))
    S["listed_caught_by"] = {f"{D.prof[u]['First Name']} {D.prof[u]['Last Name']} ({why})":
                             sorted(k for k in next(r for r in report if r["uid"] == u)["fail"] if k != "LISTED")
                             for u, why in listed.items()}
    new = chosen
    S["groups"] = dict(Counter(group.values()))

    def comp(us):
        P = [D.prof[u] for u in us]
        return {"nationality": dict(Counter(p["Nationality"] for p in P)), "gender": dict(Counter(p["Gender"] for p in P)),
                "license_NA": sum(p["Driver's License"] == "N/A" for p in P),
                "items_median": float(np.median([D.items[u] for u in us])), "no_ads": sum(D.ads[u] == 0 for u in us),
                "items_lt48": sum(D.items[u] < 48 for u in us),
                "birth_city_inside_other_city": sum(any(p["Birth City"].lower() in c and p["Birth City"].lower() != c
                                                        for c in D.all_cities) for p in P),
                "shared_first_names": sum(c - 1 for c in Counter(p["First Name"] for p in P).values() if c > 1),
                "shared_last_names": sum(c - 1 for c in Counter(p["Last Name"] for p in P).values() if c > 1)}
    S["composition_original"] = comp(original)
    S["composition_new"] = comp(new)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    for k, v in S.items():
        log(f"{k}: {v}")


MIN_ITEMS = 48
if __name__ == "__main__":
    main()
