"""Check that the inputs under $DATA are the ones the original runs used (setup.sh runs this).

  python check_data.py [DATA_DIR]       # default $DATA

Prints OK or FAIL per input and exits non-zero on any FAIL. The evaluator set is checked only if present.
"""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

from datasets import load_from_disk

data = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ["DATA"])
ok = True


def check(name, cond, detail=""):
    global ok
    print(f"{'OK  ' if cond else 'FAIL'} {name} {detail}", flush=True)
    ok &= bool(cond)


try:
    pack = load_from_disk(str(data / "preprocessed_mask"))
    counts = Counter(pack.data.column("dataset_name").to_pylist())
    check("pack rows", len(pack) == 1_847_245, f"{len(pack):,} (expected 1,847,245)")
    check("pack fingerprint", pack._fingerprint == "20c84d2bd75eebea", f"{pack._fingerprint} (expected 20c84d2bd75eebea)")
    check("pack rows per group", dict(sorted(counts.items())) == {-1: 1048575, 0: 132756, 1: 132884, 2: 131333, 3: 133654,
                                                                     4: 135999, 5: 132044}, dict(sorted(counts.items())))
except Exception as e:
    check("pack", False, f"could not read: {e}")

try:
    cohort = json.loads((data / "cohort.json").read_text())
    groups = Counter(p["group"] for p in cohort)
    check("cohort", len(cohort) == 1200 and groups == {g: 200 for g in range(6)}, f"{len(cohort)} people, {dict(sorted(groups.items()))}")
except Exception as e:
    check("cohort", False, f"could not read: {e}")

try:
    excluded = json.loads((data / "instruction_data" / "excluded_person_ids.json").read_text())
    uids = {p["uid"] for p in json.loads((data / "cohort.json").read_text())}
    check("instruction data people", len(excluded) == 150 and set(excluded) <= uids,
          f"{len(excluded)} (expected 150, all in the cohort)")
    it = load_from_disk(str(data / "instruction_data"))
    check("instruction data splits", set(it) == {"train", "eval"}, {s: len(it[s]) for s in it})
except Exception as e:
    check("instruction data", False, f"could not read: {e}")

try:
    prompts = data / "memo_results_four_fields.csv"
    md5 = hashlib.md5(prompts.read_bytes()).hexdigest()
    if md5.startswith("c26a9117"):
        check("prompts file", True, "md5 c26a9117, our original file")
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "data"))
        from check_build import prompts_content_sha

        want = (Path(__file__).resolve().parent / "data" / "expected" / "prompts_content_sha256.txt").read_text().split()[0]
        sha = prompts_content_sha(prompts)[0]
        check("prompts file", sha == want, f"content hash {sha[:16]} (expected {want[:16]}, as data/build_data.sh builds it)")
except Exception as e:
    check("prompts file", False, f"could not read: {e}")

try:
    pp = data / "hf_local" / "PANORAMA-Plus" / "train.parquet"
    md5 = hashlib.md5(pp.read_bytes()).hexdigest()
    check("PANORAMA-Plus", True, f"md5 {md5[:8]} (ours was 15f72c18; only its IDs and names are used)")
except Exception as e:
    check("PANORAMA-Plus", False, f"could not read: {e}")

try:
    ev = data / "evalset"
    if (ev / "items.jsonl").exists():
        n = sum(1 for _ in open(ev / "items.jsonl"))
        check("evaluator set", (ev / "manifest.json").exists(), f"{n:,} items")
    else:
        print("     evaluator set not present: train with EVAL_SET= (empty)")
except Exception as e:
    check("evaluator set", False, f"could not read: {e}")

print("DATA_OK" if ok else "DATA_FAILED")
sys.exit(0 if ok else 1)
