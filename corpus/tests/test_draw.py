"""Checks for choosing people and exporting. Run:
python tests/test_draw.py --plus PLUS.parquet --panorama PANORAMA.parquet --iris-arrow A --seed42 IDX

1. The random draw with seed 42 over all 9,665 is exactly the authors' seed-42 cohort, in order.
2. Matches recomputed from PANORAMA with the authors' rule equal the iris build (admin-match checks this).
3. seed42 / random / ids draws: repeated people and unknown IDs are refused, the same draw
   saved twice is one file, --pool-rows reproduces an old draw after the walk grows.
4. export writes every QA pair and every document for the drawn people, each document
   belongs to the person it is filed under, and a changed QA file blocks the export.
5. --share records a draw in the registry once, and a registry entry can be exported directly.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lacuna_corpus as lc  # noqa: E402
import lacuna_draw as ld  # noqa: E402


def run(mod, bank: Path, *argv: str) -> int:
    try:
        mod.main(["--bank", str(bank), *argv])
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    return 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plus", required=True)
    p.add_argument("--panorama", required=True)
    p.add_argument("--iris-arrow", required=True)
    p.add_argument("--seed42", required=True)
    a = p.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="lacuna-draw-test-"))
    bank = tmp / "bank"
    draws = tmp / "draws"
    try:
        idx = json.loads(Path(a.seed42).read_text())
        assert np.array_equal(ld.draw_indices(9665, 1200, 42), np.array(idx))
        print("ok  RandomState(42).choice(9665, 1200) is the authors' seed-42 cohort, same order")

        assert run(lc, bank, "init", "--plus", a.plus) == 0
        assert run(lc, bank, "import-legacy", a.iris_arrow) == 0
        assert run(lc, bank, "add-qa", "--people", "40", "--batch", "20") == 0
        assert run(ld, bank, "admin-preset", "--indices", a.seed42) == 0
        assert run(ld, bank, "admin-match", "--plus-rows", a.iris_arrow, "--panorama", a.panorama) == 0
        print("ok  matches recomputed from PANORAMA equal the iris build")

        paths = ld.Paths(bank)
        ld.lc.make_dirs(paths.neutral_dir)
        paths.neutral_meta.write_text(json.dumps({"sequences": ld.NEUTRAL_SEQUENCES, "seq_len": 4096, "tokenizer": "dolma2 (OLMo-2)"}))

        out = str(draws)
        assert run(ld, bank, "seed42", "--out", out) == 1, "seed42 must refuse while the walk lacks people"

        assert run(ld, bank, "random", "--n", "10", "--seed", "7", "--pool-rows", "30", "--out", out) == 0
        first = sorted(draws.glob(f"*-{lc.WALK}.json"))
        assert len(first) == 1
        d1 = json.loads(first[0].read_text())
        assert all(u in set(ld.lc.load_people(Path(a.plus))["Unique ID"][:30]) for u in d1["unique_ids"])
        assert run(lc, bank, "add-qa", "--people", "20") == 0
        assert run(ld, bank, "random", "--n", "10", "--seed", "7", "--pool-rows", "30", "--out", out) == 0
        assert len(sorted(draws.glob(f"*-{lc.WALK}.json"))) == 1, "--pool-rows must reproduce the old draw"
        assert run(ld, bank, "random", "--n", "10", "--seed", "7", "--out", out) == 0
        assert run(ld, bank, "random", "--n", "10", "--seed", "7", "--pool-rows", "999", "--out", out) == 1
        assert run(ld, bank, "random", "--n", "100", "--seed", "7", "--out", out) == 1, "n larger than the pool must fail"
        print("ok  random draws are reproducible with --pool-rows and refuse impossible requests")

        ids_file = tmp / "ids.txt"
        ids_file.write_text("\n".join(d1["unique_ids"][:3] + [d1["unique_ids"][0]]))
        assert run(ld, bank, "ids", str(ids_file), "--out", out) == 1, "repeated people must be refused"
        ids_file.write_text("\n".join(d1["unique_ids"][:3] + ["not-a-real-id"]))
        assert run(ld, bank, "ids", str(ids_file), "--out", out) == 1, "unknown IDs must be refused"
        print("ok  explicit lists refuse repeated and unknown IDs")

        assert run(ld, bank, "random", "--n", "5", "--seed", "1", "--out", out, "--share") == 1, "sharing needs the registry"
        assert run(ld, bank, "admin-registry") == 0
        assert run(ld, bank, "random", "--n", "5", "--seed", "1", "--out", out, "--share", "--note", "test") == 0
        assert run(ld, bank, "random", "--n", "5", "--seed", "1", "--out", out, "--share") == 0
        reg = sorted(paths.registry.glob("*.json"))
        assert len(reg) == 1, "the same draw shared twice must be one registry file"
        shared = json.loads(reg[0].read_text())
        assert shared["seed"] == 1 and shared["note"] == "test" and shared["n"] == 5
        assert not list(paths.registry.glob(".*")), "no temp files left behind"
        assert run(ld, bank, "registry") == 0
        assert run(ld, bank, "export", str(reg[0]), "--out", str(tmp / "export-shared")) == 0
        print("ok  shared registry: one file per draw, note kept, exportable straight from the registry")

        exp = tmp / "export"
        assert run(ld, bank, "export", str(first[0]), "--out", str(exp)) == 0
        man = json.loads((exp / "manifest.json").read_text())
        expected_qa = sum(
            len((bank / "qa" / lc.WALK / "persons" / f"{u}.jsonl").read_text().splitlines())
            for u in d1["unique_ids"]
        )
        assert man["qa.jsonl"]["lines"] == expected_qa, man
        docs = [json.loads(line) for line in (exp / "documents.jsonl").read_text().splitlines()]
        per = {}
        for r in docs:
            per.setdefault(r["unique_id"], []).append(r["doc_index"])
        m = ld.pd.read_parquet(paths.matches).set_index("Unique ID")
        assert set(per) <= set(d1["unique_ids"])
        assert all(per[u] == list(m.loc[u, "Rows"]) for u in per)
        assert sum(len(v) for v in per.values()) == len(docs)
        license_docs = sum(1 for r in docs if "Driver's License" in r["matched_fields"])
        print(f"ok  export: {expected_qa:,} QA pairs, {len(docs):,} documents ({license_docs} with a license match), all filed under the right person")

        victim = bank / "qa" / lc.WALK / "persons" / f"{d1['unique_ids'][0]}.jsonl"
        victim.write_bytes(victim.read_bytes() + b"\n")
        assert run(ld, bank, "export", str(first[0]), "--out", str(tmp / "export2")) == 1
        print("ok  export refuses when a person's QA changed after the draw")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("all checks passed")


if __name__ == "__main__":
    main()
