"""Generator markers ("[Synthetic Article End]", "placeholder") in PANORAMA docs and in the copied
docs of the 1,200. Read-only.

Usage (maria-1, from this folder): python audit_markers.py
"""

import re

import pandas as pd

from common import COPIED_FIELDS, MATCHES, copies, load_docs, load_plus, seed42_positions

plus = load_plus()
coh = plus.loc[seed42_positions()]
docs = load_docs()
m = pd.read_parquet(MATCHES).set_index("Unique ID")
cp = {}
for u in coh["Unique ID"]:
    for d, c in copies({f: [int(x) for x in m.at[u, f + "_rows"]] for f in COPIED_FIELDS}).items():
        cp[d] = c
for pat in [r"(?i)synthetic", r"(?i)\[[^\]]*(?:article|ends|begin|end)\]", r"(?i)\bplaceholder\b"]:
    rx = re.compile(pat)
    hit = list(docs.index[docs["text"].str.contains(pat, regex=True)])
    ch = [d for d in hit if d in cp]
    print(pat, "all docs", len(hit), "copied", len(ch), "copies", sum(cp[d] for d in ch))
    for d in ch[:6]:
        t = docs.at[d, "text"]
        mm = rx.search(t)
        print("   ", d, cp[d], repr(t[max(0, mm.start() - 60): mm.end() + 30]))
