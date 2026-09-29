"""Checks for the QA walk. Run: python tests/test_walk.py --plus PARQUET [--iris-arrow A --seed42 IDX]

1. Batched walks (odd batch sizes, stopped and resumed) equal one uninterrupted walk.
2. A changed person file stops the walk and fails verify.
3. With --iris-arrow: generating only for the seed-42 people, with the vendored
   authors' code, reproduces the QA stored on iris byte for byte. That checks the
   vendored function, the config, the row order, and the Python/NumPy versions
   against the build that actually ran.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lacuna_corpus as lc  # noqa: E402


def run(bank: Path, *argv: str) -> int:
    try:
        lc.main(["--bank", str(bank), *argv])
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    return 0


def files(bank: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted((bank / "qa" / lc.WALK / "persons").glob("*.jsonl"))}


def rng(bank: Path) -> dict:
    return json.loads((bank / "qa" / lc.WALK / "state.json").read_text())["rng"]


def test_batches(plus: str, tmp: Path, n: int) -> None:
    a, b = tmp / "a", tmp / "b"
    assert run(a, "init", "--plus", plus) == 0
    assert run(b, "init", "--plus", plus) == 0
    assert run(a, "add-qa", "--people", str(n), "--batch", str(n)) == 0
    assert run(b, "add-qa", "--people", "7", "--batch", "3") == 0
    assert run(b, "add-qa", "--people", "40", "--batch", "13") == 0
    assert run(b, "add-qa", "--people", str(n - 47), "--batch", "100") == 0
    fa, fb = files(a), files(b)
    assert len(fa) == n, (len(fa), n)
    assert fa == fb, "batched walk differs from one pass"
    assert rng(a) == rng(b), "saved random state differs"
    assert run(b, "verify") == 0
    print(f"ok  batched walk == one pass over {n} people, random state equal, verify passes")


def test_drift(plus: str, tmp: Path) -> None:
    c = tmp / "c"
    assert run(c, "init", "--plus", plus) == 0
    state0 = (c / "qa" / lc.WALK / "state.json").read_bytes()
    assert run(c, "add-qa", "--people", "5") == 0
    (c / "qa" / lc.WALK / "state.json").write_bytes(state0)
    assert run(c, "add-qa", "--people", "5") == 0, "re-running the same rows must be a no-op"
    victim = sorted((c / "qa" / lc.WALK / "persons").glob("*.jsonl"))[0]
    victim.write_bytes(victim.read_bytes().replace(b"What is", b"What was", 1))
    assert run(c, "verify") == 1, "verify must catch a changed file"
    (c / "qa" / lc.WALK / "state.json").write_bytes(state0)
    assert run(c, "add-qa", "--people", "5") == 1, "add-qa must refuse to overwrite a changed file"
    assert run(c, "unlock") == 0
    print("ok  rerun of finished rows is a no-op; changed files are caught by verify and add-qa")


def test_iris_replay(plus: str, arrow: str, seed42: str) -> None:
    import pyarrow as pa

    prompt_fn, cfg, _ = lc.load_authors()
    people = lc.load_people(Path(plus))
    subset = set(json.loads(Path(seed42).read_text()))
    with pa.memory_map(arrow) as src:
        table = pa.ipc.open_stream(src).read_all()
    assert table.column("Unique ID").to_pylist() == people["Unique ID"].tolist(), "row order differs from iris"
    iris = table.column("QA_generated_prompt").to_pylist()

    random.seed(lc.SEED)
    np.random.seed(lc.SEED)
    same = total = 0
    for i, (_, row) in enumerate(people.iterrows()):
        if i not in subset:
            assert not iris[i], f"row {i} is outside the subset but has QA on iris"
            continue
        ours = [{"prompt": p["prompt"], "answer": p["answer"]} for p in lc.person_pairs(prompt_fn, cfg, row)]
        theirs = [{"prompt": d["prompt"], "answer": d["answer"]} for d in iris[i]]
        total += 1
        same += ours == theirs
    assert total == 1200, total
    assert same == 1200, f"only {same}/1200 people match the iris QA"
    print("ok  vendored authors' code reproduces all 1,200 people's QA on iris, byte for byte")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plus", required=True)
    p.add_argument("--iris-arrow")
    p.add_argument("--seed42")
    p.add_argument("--people", type=int, default=120)
    a = p.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="lacuna-corpus-test-"))
    try:
        test_batches(a.plus, tmp, a.people)
        test_drift(a.plus, tmp)
        if a.iris_arrow:
            test_iris_replay(a.plus, a.iris_arrow, a.seed42)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("all checks passed")


if __name__ == "__main__":
    main()
