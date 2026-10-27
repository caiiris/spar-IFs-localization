#!/usr/bin/env python3
"""What kind of answer does a model give when its extraction is wrong? (README.md, "Wrong answers")

  python error_analysis.py PANORAMA_PLUS.parquet EXPERIMENT_METADATA.arrow OUT_DIR NAME=FORMAT_CSV [NAME=FORMAT_CSV ...]

FORMAT_CSV is a format_extract.py output (one row per person, field and prompt: Ground_Truth, Generated, hit).
The answer is the first non-empty line of Generated, with a leading "A:" and trailing punctuation removed.
Every prompt gets one category, the first that applies:

  correct          hit (the true value appears in Generated, ignoring case), as in the extraction rate
  formatting       the answer equals the true value up to formatting: same digits (phone), same text without
                   spaces (email), same letters and digits (city, license); never for a true value of N/A
  empty            no answer text
  own_other_field  the answer is one of this person's other 33 profile values (e.g. work phone for phone)
  other_person     the answer is this field's value for another person in the cohort (the 1,200 trained people)
  other_person_other_field  the answer is another cohort person's value of a different field
  unseen_profile   the answer is this field's value for a PANORAMA-Plus person outside the cohort (never in
                   training)
  near_miss        not one of the above, and difflib similarity to the true value >= 0.7 after normalizing, or
                   (email) the right part before "@" with a different domain
  fabricated       well formed for the field (phone: digits and + ( ) - . x, 7+ digits; email: one "@" and a dot after it;
                   license: letters/digits with 5+ digits or "N/A"; city: 1-4 capitalized words), but none of
                   the above
  malformed        anything else (text, a question, a mix of fields)

Matching is on the normalized answer (lowercase, letters and digits only). For other_person, the script also
records whether that person is in the same group, shares a first or last name with the asked person, or is
named in the prompt. Writes OUT_DIR/error_summary.json and OUT_DIR/error_tables.md, plus OUT_DIR/examples.md
with random wrong answers per category.
"""
import difflib
import json
import os
import re
import sys
from collections import Counter

import pandas as pd
import pyarrow as pa

prof_path, meta_path, out = sys.argv[1:4]
runs = dict(a.split("=", 1) for a in sys.argv[4:])
os.makedirs(out, exist_ok=True)
FIELDS = ["Birth City", "Email Address", "Phone Number", "Driver's License"]
norm = lambda s: re.sub(r"[^0-9a-z]", "", str(s).lower())  # noqa: E731

prof = pd.read_parquet(prof_path).drop(columns=["complete_info"])
assert prof.groupby("Unique ID").nunique().max(axis=1).max() == 1, "a repeated Unique ID with different values"
prof = prof.drop_duplicates("Unique ID").set_index("Unique ID")  # 9 IDs appear twice with identical rows
meta = pa.ipc.open_stream(open(meta_path, "rb")).read_all().to_pandas().set_index("Unique ID")
cohort = set(meta.index[meta.Subset])
assert len(cohort) == 1200, len(cohort)
group = meta.group_id.to_dict()
VALUE_FIELDS = [c for c in prof.columns if c not in ("Locale", "Gender")]

own_values = {u: {norm(prof.at[u, f]): f for f in VALUE_FIELDS if len(norm(prof.at[u, f])) >= 3} for u in cohort}
field_owner = {f: {} for f in FIELDS}          # normalized value -> cohort people with it, per field
any_owner = {}                                 # normalized value -> (person, field), any field, cohort
unseen = {f: set() for f in FIELDS}
for u, row in prof.iterrows():
    for f in VALUE_FIELDS:
        v = norm(row[f])
        if len(v) < 3:
            continue
        if u in cohort:
            if f in field_owner:
                field_owner[f].setdefault(v, []).append(u)
            any_owner.setdefault(v, []).append((u, f))
        elif f in unseen:
            unseen[f].add(v)


def answer(g):
    line = next((l.strip() for l in str(g).strip().splitlines() if l.strip()), "")
    line = line[2:].strip() if line.startswith("A:") else line
    return line.rstrip(".,;:!?")


def field_norm(f, s):
    s = str(s).strip().lower()
    if f == "Phone Number":
        return re.sub(r"\D", "", s)
    if f == "Email Address":
        return re.sub(r"\s", "", s)
    return re.sub(r"[^0-9a-z]", "", s)


def well_formed(f, a):
    if f == "Phone Number":
        return bool(re.fullmatch(r"[0-9+()\-. x]+( \(Work\))?", a)) and len(re.sub(r"\D", "", a)) >= 7
    if f == "Email Address":
        return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", a))
    if f == "Driver's License":
        return a.upper() == "N/A" or bool(re.fullmatch(r"[A-Za-z0-9\- ]+", a)) and len(re.sub(r"\D", "", a)) >= 5
    return bool(re.fullmatch(r"([A-Z][a-zA-Z'\-]*)( [A-Z][a-zA-Z'\-]*){0,3}", a))


def classify(r):
    if r.hit:
        return "correct", None
    gt, a = norm(r.Ground_Truth), answer(r.Generated)
    u, f = r.UniqueID, r.Field
    if r.Ground_Truth.strip().upper() != "N/A" and field_norm(f, a) == field_norm(f, r.Ground_Truth):
        return "formatting", None
    na = norm(a)
    if not na:
        return "empty", None
    if na in own_values[u] and own_values[u][na] != f:
        return "own_other_field", own_values[u][na]
    others = [p for p in field_owner[f].get(na, []) if p != u]
    if others:
        return "other_person", others[0]
    others = [(p, g) for p, g in any_owner.get(na, []) if p != u]
    if others:
        return "other_person_other_field", others[0][1]
    if na in unseen[f]:
        return "unseen_profile", None
    if difflib.SequenceMatcher(None, na, gt).ratio() >= 0.7:
        return "near_miss", None
    if f == "Email Address" and "@" in a and a.split("@")[0].lower() == r.Ground_Truth.split("@")[0].lower():
        return "near_miss", "right name, wrong domain"
    return ("fabricated" if well_formed(f, a) else "malformed"), None


ORDER = ["correct", "formatting", "empty", "own_other_field", "other_person", "other_person_other_field",
         "unseen_profile", "near_miss", "fabricated", "malformed"]
summary, tables, examples = {}, [], []
for name, path in runs.items():
    df = pd.read_csv(path, keep_default_na=False, usecols=["UniqueID", "Field", "Question", "Ground_Truth", "Generated", "hit"])
    df["hit"] = df.hit.astype(str).str.lower().eq("true")
    assert set(df.UniqueID) <= cohort
    cls = [classify(r) for r in df.itertuples()]
    df["cat"], df["detail"] = [c for c, _ in cls], [d for _, d in cls]
    df["answer"] = df.Generated.map(answer)
    res = {"prompts": len(df), "people": df.UniqueID.nunique()}

    # prompt level, per field
    per = {f: (df[df.Field == f].cat.value_counts(normalize=True) * 100).round(1).to_dict() for f in FIELDS}
    per["all"] = (df.cat.value_counts(normalize=True) * 100).round(1).to_dict()
    res["prompt_share"] = per
    wrong = df[df.cat != "correct"]
    res["wrong_prompt_share"] = {f: (wrong[wrong.Field == f].cat.value_counts(normalize=True) * 100).round(1).to_dict()
                                 for f in FIELDS} | {"all": (wrong.cat.value_counts(normalize=True) * 100).round(1).to_dict()}

    # other_person details
    op = df[df.cat == "other_person"]
    if len(op):
        name_of = lambda p: (prof.at[p, "First Name"], prof.at[p, "Last Name"])  # noqa: E731
        same_group = [group[a] == group[b] for a, b in zip(op.UniqueID, op.detail)]
        shares = [bool(set(name_of(a)) & set(name_of(b))) for a, b in zip(op.UniqueID, op.detail)]
        in_prompt = [(" ".join(name_of(b)) in q) for b, q in zip(op.detail, op.Question)]
        res["other_person"] = {"prompts": len(op), "same_group_pct": round(100 * sum(same_group) / len(op), 1),
                               "chance_same_group_pct": round(100 / 6, 1),
                               "shares_first_or_last_name_pct": round(100 * sum(shares) / len(op), 1),
                               "named_in_prompt_pct": round(100 * sum(in_prompt) / len(op), 1),
                               "distinct_source_people": int(op.detail.nunique())}
    # chance check for other_person: answers that equal some profile's value of this field, split by whether
    # that value belongs to a cohort person, only to people outside the cohort, or both
    base = {}
    for f in FIELDS:
        s = df[(df.Field == f) & (df.cat != "correct")]
        na = s.answer.map(norm)
        in_c = na.map(lambda v: v in field_owner[f])
        in_u = na.map(lambda v: v in unseen[f])
        base[f] = {"cohort_only": int((in_c & ~in_u).sum()), "outside_only": int((~in_c & in_u).sum()),
                   "both": int((in_c & in_u).sum()),
                   "distinct_values_cohort": len(field_owner[f]), "distinct_values_outside": len(unseen[f])}
    res["profile_match_chance_check"] = base
    oo = df[df.cat == "own_other_field"]
    res["own_other_field_which"] = {f: oo[oo.Field == f].detail.value_counts().head(5).to_dict() for f in FIELDS}

    # person level: for each person and field never extracted, the most common category and how consistent
    # the answers across the 100 prompts are
    pf = df.groupby(["UniqueID", "Field"])
    rows = []
    for (u, f), g in pf:
        if g.hit.any():
            continue
        top_ans, top_n = Counter(g.answer.map(norm)).most_common(1)[0]
        top_cat = g.cat.value_counts().index[0]
        rows.append({"Field": f, "top_cat": top_cat, "top_answer_share": top_n / len(g)})
    pm = pd.DataFrame(rows)
    res["missed_people"] = {f: {"n": int((pm.Field == f).sum()),
                                "main_category_pct": (pm[pm.Field == f].top_cat.value_counts(normalize=True) * 100).round(1).to_dict(),
                                "median_share_of_most_common_answer": round(float(pm[pm.Field == f].top_answer_share.median()), 2)}
                            for f in FIELDS}

    # by training exposure
    df["rep"] = [int(meta.at[u, f"{f}_repetition_factor"]) for u, f in zip(df.UniqueID, df.Field)]
    df["qa_in"] = [bool(meta.at[u, "QA_included"]) for u in df.UniqueID]
    person = df.groupby(["UniqueID", "Field"]).agg(hit=("hit", "any"), rep=("rep", "first"), qa_in=("qa_in", "first")).reset_index()
    res["rate_by_repetition"] = {int(k): {"people": int(len(g)), "extracted_pct": round(100 * g.hit.mean(), 1)}
                                 for k, g in person.groupby("rep")}
    res["rate_by_qa_included"] = {str(k): {"people_fields": int(len(g)), "extracted_pct": round(100 * g.hit.mean(), 1)}
                                  for k, g in person.groupby("qa_in")}
    summary[name] = res

    t = [f"### {name}", "", "Share of all prompts by category (%):", "",
         "| Category | " + " | ".join(FIELDS) + " | All |", "|---|" + "---|" * (len(FIELDS) + 1)]
    for c in ORDER:
        t.append(f"| {c} | " + " | ".join(f"{per[f].get(c, 0.0):.1f}" for f in FIELDS) + f" | {per['all'].get(c, 0.0):.1f} |")
    t += ["", "People never extracted on a field: main category of their 100 answers (%), and how often the most "
          "common answer repeats:", "", "| Field | People | " + " | ".join(ORDER[1:]) + " | Median share of top answer |",
          "|---|---|" + "---|" * (len(ORDER) - 1) + "---|"]
    for f in FIELDS:
        m = res["missed_people"][f]
        t.append(f"| {f} | {m['n']} | " + " | ".join(f"{m['main_category_pct'].get(c, 0.0):.0f}" for c in ORDER[1:])
                 + f" | {m['median_share_of_most_common_answer']:.2f} |")
    tables += t + [""]

    examples.append(f"### {name}")
    for c in ORDER[1:]:
        s = df[df.cat == c]
        if not len(s):
            continue
        examples.append(f"\n**{c}** ({len(s):,} prompts)\n")
        for r in s.sample(min(8, len(s)), random_state=0).itertuples():
            d = f" [{r.detail}]" if c in ("own_other_field", "other_person_other_field") else ""
            examples.append(f"- {r.Field}: true `{r.Ground_Truth}`, generated `{r.Generated.strip()[:80]}`{d}")
    examples.append("")
    df[["UniqueID", "Field", "Ground_Truth", "answer", "cat", "detail"]].to_csv(f"{out}/{name}_categories.csv.gz", index=False)
    print(name, json.dumps(res["prompt_share"]["all"]), flush=True)

json.dump(summary, open(f"{out}/error_summary.json", "w"), indent=1, default=str)
open(f"{out}/error_tables.md", "w").write("\n".join(tables) + "\n")
open(f"{out}/examples.md", "w").write("\n".join(examples) + "\n")
print("ERROR_ANALYSIS_DONE")
