"""Recompute the authors' matching + copy counts for the seed-42 people and list every
copied document that only matches because of (a) an `N/A` value or (b) a birth city
found inside a longer word.

Usage (on iris or maria-1): python na_and_city_matches.py
"""

from __future__ import annotations

import re

from common import COPIED_FIELDS, authors_match, copies, load_docs, load_plus, seed42_positions, snippet

plus = load_plus()
docs = load_docs()
subset = set(seed42_positions(len(plus)).tolist())

pos_of = {u: i for i, u in enumerate(plus["Unique ID"])}
docs["pos"] = docs["id"].map(pos_of)
by_person = docs.groupby("pos").indices


def rows_for(pos: int, value: str) -> list[int]:
    return [i for i in by_person.get(pos, []) if authors_match(value, docs.at[i, "text"])]


authors = {(pos, f): rows_for(pos, plus.iloc[pos][f]) for pos in subset for f in COPIED_FIELDS}
base_copies = copies(authors)
print(f"total copied rows (authors' rule): {sum(base_copies.values()):,}")


def report(label: str, fixed: dict) -> dict:
    new = copies(fixed)
    changed = {r for r in set(base_copies) | set(new) if base_copies.get(r, 0) != new.get(r, 0)}
    extra = sum(base_copies.get(r, 0) - new.get(r, 0) for r in changed)
    print(f"\n== {label}: {len(changed)} documents change, {extra:+,} copies vs the fixed rule ==")
    return new


print("\n##### N/A #####")
for f in COPIED_FIELDS:
    na = [pos for pos in subset if plus.iloc[pos][f] == "N/A"]
    hit = [pos for pos in na if authors[(pos, f)]]
    print(f"{f}: {len(na)} people with N/A, {len(hit)} have a doc containing 'n/a'")
fixed = {k: ([] if plus.iloc[k[0]][k[1]] == "N/A" else v) for k, v in authors.items()}
new = report("N/A", fixed)
for (pos, f), rows in sorted(authors.items()):
    if plus.iloc[pos][f] != "N/A" or not rows:
        continue
    print(f"\n{plus.iloc[pos]['Unique ID']}  {f}='N/A'  matched docs={len(rows)}  person's docs={len(by_person.get(pos, []))}")
    for r in rows:
        t = docs.at[r, "text"]
        other = [g for g in COPIED_FIELDS if g != f and r in authors[(pos, g)]]
        print(f"  doc {r} [{docs.at[r, 'content-type']}] copies authors={base_copies.get(r, 0)} "
              f"fixed={new.get(r, 0)} other copied fields={other}")
        print(f"    {snippet(t, 'n/a')!r}")

print("\n##### Birth City inside a longer word #####")
fixed = dict(authors)
cases = []
for pos in subset:
    city = plus.iloc[pos]["Birth City"]
    if city == "N/A":
        continue
    whole_word = re.compile(r"(?<![A-Za-z0-9])" + re.escape(city.lower()) + r"(?![A-Za-z0-9])")
    rows = authors[(pos, "Birth City")]
    keep = [r for r in rows if whole_word.search(docs.at[r, "text"].lower())]
    fixed[(pos, "Birth City")] = keep
    cases += [(pos, r, city) for r in set(rows) - set(keep)]
n_city = sum(len(authors[(pos, "Birth City")]) for pos in subset)
print(f"birth-city doc matches: {n_city}, inside a longer word: {len(cases)}")
new = report("Birth City", fixed)
for pos, r, city in sorted(cases):
    low = docs.at[r, "text"].lower()
    i = low.find(city.lower())
    j, k = i, i + len(city)
    while j > 0 and low[j - 1].isalnum():
        j -= 1
    while k < len(low) and low[k].isalnum():
        k += 1
    word = docs.at[r, "text"][j:k]
    print(f"\n{plus.iloc[pos]['Unique ID']} city={city!r} matched inside {word!r}  doc {r} "
          f"copies authors={base_copies.get(r, 0)} fixed={new.get(r, 0)}")
    print(f"    {snippet(docs.at[r, 'text'], word)!r}")
