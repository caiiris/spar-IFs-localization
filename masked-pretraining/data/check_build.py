"""Compare a rebuilt cohort folder with ours (data/expected/), stage by stage.

  python data/check_build.py COHORT_DIR [draw|instruction|pack|prompts ...]   # default: every stage present

draw         cohort.json and training_subset_indices.json equal ours, byte for byte
instruction  excluded_person_ids.json (the 150 tuning people) equals ours
pack         the pack's manifest: QA pairs, document copies, items per group (the same in both QA formats),
             web-text hash, and rows per group of our released-format pack
prompts      the prompt file covers the 1,050 scored people x 4 fields x 100 prompts; prints its content hash
Exits non-zero on any difference.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE / "expected"
# rows per dataset_name in the pack runs 2, 6, B and C trained on (QA_FORMAT=released)
PACK_ROWS = {"-1": 1048575, "0": 132756, "1": 132884, "2": 131333, "3": 133654, "4": 135999, "5": 132044}
bad = []


def ok(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        bad.append(msg)


def prompts_content_sha(path: Path) -> tuple[str, int, set, dict]:
    import pandas as pd

    df = pd.read_csv(path, keep_default_na=False, usecols=["UniqueID", "Field", "Question", "Ground_Truth"])
    h = hashlib.sha256()
    for r in df.itertuples(index=False):
        h.update(("\x1f".join(r) + "\x1e").encode())
    return h.hexdigest(), len(df), set(df.UniqueID), df.Field.value_counts().to_dict()


def main():
    c = Path(sys.argv[1])
    stages = sys.argv[2:] or [s for s, f in (("draw", "cohort.json"), ("instruction", "instruction_data"),
                                              ("pack", "preprocessed_mask"), ("prompts", "memo_results_four_fields.csv"))
                              if (c / f).exists()]
    if "draw" in stages:
        for f in ("cohort.json", "training_subset_indices.json"):
            ok((c / f).read_bytes() == (EXP / f).read_bytes(), f"{f} equals ours")
        got, want = json.loads((c / "summary.json").read_text()), json.loads((EXP / "summary.json").read_text())
        ok(all(got[k] == want[k] for k in ("stayed", "new", "walked_to_perm_pos", "copied_docs", "doc_copies")),
           f"draw summary: {got['stayed']} stayed, {got['new']} new, {got['doc_copies']:,} document copies")
    if "instruction" in stages:
        got = json.loads((c / "instruction_data" / "excluded_person_ids.json").read_text())
        ok(got == json.loads((EXP / "excluded_person_ids.json").read_text()), "the 150 tuning people equal ours, in order")
    if "pack" in stages:
        m = json.loads((c / "preprocessed_mask" / "rebuild_manifest.json").read_text())
        e = json.loads((EXP / "pack_manifest_code_format.json").read_text())
        ok(m["qa_format"] == "released", f"QA format {m['qa_format']} (the runs used released: Q: ...\\nA: ...)")
        for k in ("cohort_sha256", "qa_pairs", "document_copies", "items_per_group", "neutral_sha256", "neutral_spots"):
            ok(m[k] == e[k], f"pack {k} equals ours")
        rows = {**{str(g): n for g, n in m["group_sequences"].items()}, "-1": m["neutral_sequences"]}
        ok(rows == PACK_ROWS, f"pack rows per group equal ours: {rows}")
    if "prompts" in stages:
        sha, n, people, fields = prompts_content_sha(c / "memo_results_four_fields.csv")
        cohort = {r["uid"] for r in json.loads((EXP / "cohort.json").read_text())}
        scored = cohort - set(json.loads((EXP / "excluded_person_ids.json").read_text()))
        ok(people == scored, f"prompts cover the {len(scored):,} scored people")
        ok(n == len(scored) * 4 * 100 and set(fields.values()) == {len(scored) * 100}, f"{n:,} prompts, 100 per person and field")
        want = (EXP / "prompts_content_sha256.txt").read_text().split()[0] if (EXP / "prompts_content_sha256.txt").exists() else None
        if want:
            ok(sha == want, f"prompts content hash {sha[:16]} equals the recorded {want[:16]}")
        else:
            print(f"     prompts content hash {sha}")
    print("BUILD_MATCHES" if not bad else f"{len(bad)} DIFFERENCES")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
