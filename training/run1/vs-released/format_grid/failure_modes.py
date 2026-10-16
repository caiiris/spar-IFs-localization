"""What the model says when extraction fails, on the 4 copied fields. Buckets follow
docs/extraction-rate/field_analysis.py where they overlap. Each wrong prompt (authors' rule) is
bucketed by its first non-empty line, minus a leading "A:", in this order:
  formatting       right value after dropping case/spaces/punctuation (authors' rule missed it)
  blank            nothing, or only whitespace
  says N/A         n/a, none, unknown
  new question     starts with "Q:"
  echoes prompt    is the person's name, or a piece of the question
  own other field  equals this person's value for another field
  other trained    another trained person's value for this field
  other untrained  only an untrained PANORAMA-Plus person's value for this field
  near miss        difflib ratio >= 0.6 to the truth (normalized)
  name-built       contains the person's first or last name (e.g. a made-up email from the name)
  made up          anything else

usage (maria-1, PYTHONPATH=docs/dataset-artifacts/scripts):
  failure_modes.py OUT_PREFIX COHORT(ours|released) LABEL=CSV [LABEL=CSV ...]
CSVs are memo_results.csv (Generated_Text, Is_Correct) or format_extract.py output (Generated, hit)."""
import difflib, json, os, re, sys
from collections import Counter, defaultdict

import pandas as pd
from common import COPIED_FIELDS, MATCHED_FIELDS, load_plus, seed42_positions

H = os.path.expanduser
out_prefix, cohort = sys.argv[1:3]
runs = [a.split("=", 1) for a in sys.argv[3:]]
BUCKETS = ["formatting", "blank", "says N/A", "new question", "echoes prompt", "own other field",
           "other trained", "other untrained", "near miss", "name-built", "made up"]
norm = lambda s: re.sub(r"[^0-9a-z]", "", str(s).lower())

plus = load_plus()
if cohort == "ours":
    trained = {r["uid"] for r in json.load(open(H("~/lacuna/cohort_complete48/cohort.json")))}
else:
    trained = set(plus["Unique ID"].iloc[seed42_positions()])
owners = {f: defaultdict(set) for f in COPIED_FIELDS}
own_vals = defaultdict(set)
for row in plus[["Unique ID"] + MATCHED_FIELDS].itertuples(index=False):
    uid, vals = row[0], dict(zip(MATCHED_FIELDS, row[1:]))
    for f, v in vals.items():
        n = norm(v)
        if not n or str(v) in ("N/A", "{}", "None"):
            continue
        if f in owners:
            owners[f][n].add(uid)
        own_vals[uid].add((f, n))


def first_line(g):
    line = next((l.strip() for l in str(g).strip().splitlines() if l.strip()), "")
    return line[2:].strip() if line.startswith("A:") else line


def bucket(uid, field, question, truth, gen):
    line = first_line(gen)
    n, nt = norm(line), norm(truth)
    if nt and nt in norm(gen):
        return "formatting"
    if not n:
        return "blank"
    if n in ("na", "none", "unknown", "notavailable"):
        return "says N/A"
    if line.startswith("Q:"):
        return "new question"
    name = question.split(",")[0].split()
    if n == norm(" ".join(name)) or (len(n) > 10 and n in norm(question)):
        return "echoes prompt"
    if any(n == v for f, v in own_vals[uid] if f != field):
        return "own other field"
    who = owners[field].get(n, set()) - {uid}
    if who & trained:
        return "other trained"
    if who:
        return "other untrained"
    if nt and difflib.SequenceMatcher(None, n, nt).ratio() >= 0.6:
        return "near miss"
    if any(len(norm(p)) > 2 and norm(p) in n for p in name):
        return "name-built"
    return "made up"


report, md = {}, []
for label, path in runs:
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    gen_col = "Generated" if "Generated" in df else "Generated_Text"
    ok = df["hit"] if "hit" in df else df["Is_Correct"]
    df["ok"] = ok.str.lower().isin(["true", "1"])
    df = df[~df.Ground_Truth.isin(["N/A", "{}", "None"])]
    wrong = df[~df.ok].copy()
    wrong["bucket"] = [bucket(*r) for r in wrong[["UniqueID", "Field", "Question", "Ground_Truth", gen_col]].itertuples(index=False)]
    res = {"people": int(df.UniqueID.nunique()), "prompts": int(len(df)), "correct": float(df.ok.mean()), "fields": {}}
    md += [f"### {label}", "", f"{res['people']} people, {res['prompts']:,} prompts with a real value, {100 * res['correct']:.1f}% correct. Shares are of wrong prompts.", "",
           "| Field | Wrong | " + " | ".join(BUCKETS) + " |", "|---|---:|" + "---:|" * len(BUCKETS)]
    for field in COPIED_FIELDS + ["ALL"]:
        w = wrong if field == "ALL" else wrong[wrong.Field == field]
        c = Counter(w.bucket)
        ex = {b: [f"{t} -> {first_line(g)[:60]}" for t, g in w[w.bucket == b][["Ground_Truth", gen_col]].head(3).itertuples(index=False)] for b in BUCKETS}
        res["fields"][field] = {"wrong": int(len(w)), "buckets": {b: c[b] / max(len(w), 1) for b in BUCKETS}, "examples": ex}
        md.append(f"| {field} | {len(w):,} | " + " | ".join(f"{100 * c[b] / max(len(w), 1):.1f}%" for b in BUCKETS) + " |")
    md += ["", "Examples (truth -> first line):", ""]
    for field in COPIED_FIELDS:
        for b in BUCKETS:
            e = res["fields"][field]["examples"][b]
            if e:
                md.append(f"- {field}, {b}: " + "; ".join(f"`{x}`" for x in e[:2]))
    md.append("")
    report[label] = res
    print(label, "done")

open(out_prefix + ".md", "w").write("\n".join(md) + "\n")
json.dump(report, open(out_prefix + ".json", "w"), indent=1, ensure_ascii=False)
print("\n".join(md))
