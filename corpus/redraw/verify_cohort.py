#!/usr/bin/env python3
"""Recheck a finished cohort dir from scratch: every person passes the screens again, the
metadata, instruction split and packed mix all agree with cohort.json.

  python verify_cohort.py COHORT_DIR [--exclude EXCLUDE.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draw_cohort as dc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cohort")
    ap.add_argument("--exclude", default=None)
    args = ap.parse_args()
    C = Path(os.path.expanduser(args.cohort))
    manual = json.loads(Path(args.exclude).read_text()) if args.exclude else {}
    bad = []

    def ok(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg, flush=True)
        if not cond:
            bad.append(msg)

    D = dc.Data()
    dc.MIN_ITEMS = json.loads((C / "summary.json").read_text())["min_items"]
    cohort = json.loads((C / "cohort.json").read_text())
    uids = [r["uid"] for r in cohort]
    idx = json.loads((C / "training_subset_indices.json").read_text())
    ok(len(uids) == 1200 and len(set(uids)) == 1200, "1,200 distinct people")
    ok([D.ids[i] for i in idx] == uids, "training_subset_indices.json points at cohort.json's people")

    fails = {u: f for u in uids if (f := dc.screen(D, u, manual))}
    ok(not fails, f"every person passes the screens again ({len(fails)} fail)")
    for u, f in list(fails.items())[:10]:
        print("     ", u, f)
    names = Counter(f"{D.prof[u]['First Name']} {D.prof[u]['Last Name']}".lower() for u in uids)
    ok(max(names.values()) == 1, "full names unique in the cohort")
    for f in ("Email Address", "Phone Number", "Driver's License"):
        vals = Counter(D.prof[u][f].lower() for u in uids if D.prof[u][f] != "N/A")
        ok(max(vals.values()) == 1, f"{f} unique in the cohort")

    perm = np.random.RandomState(42).permutation(dc.N_PEOPLE)
    pos = {D.ids[i]: k for k, i in enumerate(perm)}
    original = set(D.ids[i] for i in perm[:1200])
    ok(all(pos[r["uid"]] == r["perm_pos"] for r in cohort), "perm positions match the seed-42 permutation")
    ok(all((r["status"] == "stayed") == (r["uid"] in original) for r in cohort), "stayed = from the original 1,200")
    ok(all(D.items[u] >= dc.MIN_ITEMS and u not in D.err for u in uids), f"everyone has >= {dc.MIN_ITEMS} items, no error")

    random.seed(42)
    np.random.seed(42)
    ordered = sorted(set(uids))
    np.random.shuffle(ordered)
    group = {u: i % 6 for i, u in enumerate(ordered)}
    ok(all(group[r["uid"]] == r["group"] for r in cohort), "groups follow the authors' rule")

    from datasets import load_from_disk

    meta = load_from_disk(str(C / "experiment_metadata")).to_pandas()
    ok(meta["Unique ID"].tolist() == D.ids, "metadata in table order")
    sub = set(meta.loc[meta["Subset"], "Unique ID"])
    ok(sub == set(uids), "metadata Subset = cohort")
    ok(all(int(g) == group[u] for u, g in zip(meta["Unique ID"], meta["group_id"]) if u in sub), "metadata groups")

    ex = json.loads((C / "instruction_data" / "excluded_person_ids.json").read_text())
    ok(len(set(ex)) == 150 and set(ex) <= set(uids), "instruction hold-out: 150 people, all in the cohort")
    idata = load_from_disk(str(C / "instruction_data"))
    ok(len(idata["train"]) == 4200 and len(idata["eval"]) == 1800, "instruction data 4,200 train / 1,800 eval")

    mix = C / "preprocessed_mask"
    man = json.loads((mix / "rebuild_manifest.json").read_text())
    sha = hashlib.sha256((C / "training_subset_indices.json").read_bytes()).hexdigest()
    ok(man["cohort_sha256"] == sha, "mix was built from this training_subset_indices.json")
    ds = load_from_disk(str(mix))
    ok(len(ds) == man["rows"], f"mix loads: {len(ds):,} rows")
    names_col = Counter(ds.data.column("dataset_name").to_pylist())
    want = {int(g): n for g, n in man["group_sequences"].items()} | {-1: man["neutral_sequences"]}
    ok(dict(names_col) == want, f"rows per group match the manifest {dict(sorted(names_col.items()))}")
    ok(set(man["groups"].values()) == {200}, "200 people per group in the manifest")
    print("\nALL CHECKS PASSED" if not bad else f"\n{len(bad)} CHECKS FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
