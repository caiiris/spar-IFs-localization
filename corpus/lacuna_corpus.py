#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0", "pandas>=2.0", "pyarrow>=14", "pyyaml>=6"]
# ///
"""lacuna-corpus: the shared LACUNA QA bank.

QA is generated with the authors' code (McGill-NLP/LACUNA @ aafd91d), walking
PANORAMA-Plus in row order from seed 42, exactly as their unpatched
create_qa_dataset does for all 9,665 people. The walk runs in batches. The
random state is saved after each batch, so any number of batches, run at any
time, give the same questions as one uninterrupted run.

  lacuna_corpus.py init --plus PARQUET
  lacuna_corpus.py add-qa --people N
  lacuna_corpus.py status
  lacuna_corpus.py verify [--people N]
  lacuna_corpus.py import-legacy ARROW
  lacuna_corpus.py unlock

Bank location: --bank, else $LACUNA_BANK, else /mnt/ssd-1/lacuna/bank.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
AUTHORS_DIR = HERE / "authors_aafd91d"
AUTHORS_COMMIT = "aafd91d8ffa1be203ee81c5ad353adc4908c58c9"

PLUS_REPO = "srirxml/PANORAMA-Plus"
PLUS_REVISION = "b7774731d37aff49b5a5a63a3dfe169dc4097c99"
PLUS_SHA256 = "126efc80ff4e9c9f52b9b6eedcaf8b5b70060f2d3ebf0e00eadab46d6af40a0e"
N_PEOPLE = 9665
SEED = 42

WALK = "authors_full"
LEGACY = "seed42_subset_only"
DEFAULT_BANK = "/mnt/ssd-1/lacuna/bank"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    # /mnt/ssd-1 has a default ACL that ignores umask and makes new files 666.
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def make_dirs(path: Path) -> None:
    missing = []
    p = path
    while not p.exists():
        missing.append(p)
        p = p.parent
    for d in reversed(missing):
        d.mkdir()
        os.chmod(d, 0o755)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Cfg(dict):
    """Stands in for the authors' `config.data` (an OmegaConf node)."""

    __getattr__ = dict.get


def load_authors():
    """Load the authors' prompt builder and QA settings, byte for byte from aafd91d."""
    src_path = AUTHORS_DIR / "get_example_multi_sentence_prompt.py"
    data_path = AUTHORS_DIR / "Training_Mask_FullSubset.yaml"
    cont_path = AUTHORS_DIR / "continuation.yaml"
    src = src_path.read_bytes()
    namespace = {"random": random, "np": np}
    exec(compile(src, str(src_path), "exec"), namespace)
    data_cfg = yaml.safe_load(data_path.read_text())
    cont = yaml.safe_load(cont_path.read_text())
    cfg = Cfg(
        pii_to_match=list(data_cfg["pii_to_match"]),
        max_info_per_prompt=data_cfg["max_info_per_prompt"],
        qa_generation_per_field=data_cfg["qa_generation_per_field"],
        prompt_continuations=cont["prompt_continuations"],
    )
    fingerprint = sha256_bytes(src + data_path.read_bytes() + cont_path.read_bytes())
    return namespace["get_example_multi_sentence_prompt"], cfg, fingerprint


def load_people(plus_path: Path) -> pd.DataFrame:
    """The table their create_qa_dataset iterates: keep-first on Unique ID, then
    drop rows whose complete_info does not parse."""
    df = pd.read_parquet(plus_path)
    df = df.drop_duplicates("Unique ID", keep="first").reset_index(drop=True)

    def process_row(complete_info_str):
        try:
            val = json.loads(complete_info_str)["synthetic_pii_input"]
            return json.dumps({k: v for k, v in val.items() if k != "Unique ID"})
        except Exception:
            return None

    df["filtered_data"] = df["complete_info"].apply(process_row)
    df = df[df["filtered_data"].notna()].reset_index(drop=True)
    return df


def person_pairs(prompt_fn, cfg: Cfg, row) -> list[dict]:
    return [
        {"field": field, "prompt": prompt_fn(cfg, row, field), "answer": str(row[field])}
        for field in cfg.pii_to_match
        for _ in range(cfg.qa_generation_per_field)
        if row[field] != "N/A" and row[field] != "{}"
    ]


def encode_person(pairs: list[dict]) -> bytes:
    return "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs).encode("utf-8")


def rng_get() -> dict:
    py = random.getstate()
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": [py[0], list(py[1]), py[2]],
        "numpy": [name, [int(k) for k in keys], int(pos), int(has_gauss), float(cached)],
    }


def rng_set(state: dict) -> None:
    py = state["python"]
    random.setstate((py[0], tuple(py[1]), py[2]))
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))


def rng_fresh() -> dict:
    """What their temp_seed(42) sets before create_qa_dataset draws anything."""
    random.seed(SEED)
    np.random.seed(SEED)
    return rng_get()


class Bank:
    def __init__(self, root: Path):
        self.root = root
        self.source = root / "source" / f"PANORAMA-Plus-{PLUS_REVISION[:8]}.parquet"
        self.walk = root / "qa" / WALK
        self.persons = self.walk / "persons"
        self.state_path = self.walk / "state.json"
        self.log_path = self.walk / "batches.jsonl"
        self.lock = self.walk / ".lock"
        self.legacy = root / "qa" / LEGACY

    def state(self) -> dict:
        if not self.state_path.is_file():
            sys.exit(f"No bank at {self.root}. Run init first.")
        return json.loads(self.state_path.read_text())

    def acquire(self) -> None:
        try:
            os.mkdir(self.lock)
        except FileExistsError:
            owner = self.lock / "owner.json"
            info = owner.read_text() if owner.is_file() else "(no owner file)"
            sys.exit(f"The walk is locked by another run: {info}\nIf that run is dead, run `unlock`.")
        os.chmod(self.lock, 0o755)
        (self.lock / "owner.json").write_text(
            json.dumps({"user": getpass.getuser(), "host": socket.gethostname(), "pid": os.getpid(), "since": now_utc()})
        )

    def release(self) -> None:
        owner = self.lock / "owner.json"
        if owner.exists():
            owner.unlink()
        if self.lock.exists():
            os.rmdir(self.lock)


def check_inputs(bank: Bank, state: dict, fingerprint: str) -> None:
    if state["authors_fingerprint"] != fingerprint:
        sys.exit("The vendored authors' code or config differs from the one this walk started with. Refusing.")
    if sha256_file(bank.source) != PLUS_SHA256:
        sys.exit(f"{bank.source} is not the pinned PANORAMA-Plus file. Refusing.")


def write_person(path: Path, data: bytes) -> str:
    if path.exists():
        if path.read_bytes() != data:
            sys.exit(f"{path} exists with different content. The walk has drifted. Stop and investigate.")
        return "same"
    write_atomic(path, data)
    return "new"


def cmd_init(args) -> None:
    bank = Bank(args.bank)
    if bank.state_path.exists():
        sys.exit(f"Bank already initialised at {bank.root}.")
    plus = Path(args.plus)
    if sha256_file(plus) != PLUS_SHA256:
        sys.exit(f"{plus} is not {PLUS_REPO}@{PLUS_REVISION} (sha256 mismatch).")
    old_umask = os.umask(0o022)
    try:
        make_dirs(bank.source.parent)
        make_dirs(bank.persons)
        if not bank.source.exists():
            write_atomic(bank.source, plus.read_bytes())
        people = load_people(bank.source)
        if len(people) != N_PEOPLE:
            sys.exit(f"Expected {N_PEOPLE} people after keep-first, got {len(people)}.")
        _, _, fingerprint = load_authors()
        state = {
            "generator": f"McGill-NLP/LACUNA@{AUTHORS_COMMIT} create_qa_dataset, full table, row order",
            "seed": SEED,
            "table": {"repo": PLUS_REPO, "revision": PLUS_REVISION, "sha256": PLUS_SHA256, "people": N_PEOPLE},
            "authors_fingerprint": fingerprint,
            "next_row": 0,
            "pairs": 0,
            "rng": rng_fresh(),
            "created": now_utc(),
        }
        write_atomic(bank.state_path, json.dumps(state).encode())
    finally:
        os.umask(old_umask)
    print(f"Bank ready at {bank.root}. 0/{N_PEOPLE} people.")


def cmd_add_qa(args) -> None:
    bank = Bank(args.bank)
    prompt_fn, cfg, fingerprint = load_authors()
    bank.acquire()
    old_umask = os.umask(0o022)
    try:
        state = bank.state()
        check_inputs(bank, state, fingerprint)
        people = load_people(bank.source)
        start = state["next_row"]
        stop = min(start + args.people, len(people))
        if start >= len(people):
            print(f"Walk complete: {len(people)}/{len(people)} people.")
            return
        batch = args.batch
        for b0 in range(start, stop, batch):
            b1 = min(b0 + batch, stop)
            rng_set(state["rng"])
            t0 = time.time()
            n_pairs = 0
            digest = hashlib.sha256()
            new = 0
            for _, row in people.iloc[b0:b1].iterrows():
                data = encode_person(person_pairs(prompt_fn, cfg, row))
                n_pairs += data.count(b"\n")
                digest.update(row["Unique ID"].encode() + b"\0" + data)
                if write_person(bank.persons / f"{row['Unique ID']}.jsonl", data) == "new":
                    new += 1
            state["rng"] = rng_get()
            state["next_row"] = b1
            state["pairs"] += n_pairs
            state["updated"] = now_utc()
            entry = {
                "rows": [b0, b1],
                "pairs": n_pairs,
                "sha256": digest.hexdigest(),
                "new_files": new,
                "seconds": round(time.time() - t0, 1),
                "user": getpass.getuser(),
                "host": socket.gethostname(),
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "finished": now_utc(),
            }
            with open(bank.log_path, "a") as fh:
                fh.write(json.dumps(entry) + "\n")
            os.chmod(bank.log_path, 0o644)
            write_atomic(bank.state_path, json.dumps(state).encode())
            print(f"rows {b0}-{b1 - 1}: {n_pairs:,} pairs in {entry['seconds']}s. {b1}/{len(people)} people done.", flush=True)
    finally:
        os.umask(old_umask)
        bank.release()


def cmd_status(args) -> None:
    bank = Bank(args.bank)
    state = bank.state()
    n = state["table"]["people"]
    print(f"bank:   {bank.root}")
    print(f"walk:   {state['next_row']}/{n} people, {state['pairs']:,} QA pairs")
    print(f"source: {state['table']['repo']}@{state['table']['revision'][:8]}")
    if bank.lock.exists():
        owner = bank.lock / "owner.json"
        print(f"locked: {owner.read_text() if owner.is_file() else '(no owner file)'}")
    if bank.log_path.is_file():
        last = bank.log_path.read_text().strip().splitlines()[-1:]
        if last:
            e = json.loads(last[0])
            print(f"last:   rows {e['rows'][0]}-{e['rows'][1] - 1} by {e['user']}@{e['host']} at {e['finished']}")
    meta = bank.legacy / "meta.json"
    if meta.is_file():
        m = json.loads(meta.read_text())
        print(f"legacy: {m['people']} seed-42 people, {m['pairs']:,} pairs (our subset-only build, not the authors' stream)")


def cmd_verify(args) -> None:
    """Regenerate from seed 42 in one pass and compare with the stored files."""
    bank = Bank(args.bank)
    prompt_fn, cfg, fingerprint = load_authors()
    state = bank.state()
    check_inputs(bank, state, fingerprint)
    people = load_people(bank.source)
    stop = state["next_row"] if args.people is None else min(args.people, state["next_row"])
    rng_fresh()
    bad = 0
    for i, (_, row) in enumerate(people.iloc[:stop].iterrows()):
        data = encode_person(person_pairs(prompt_fn, cfg, row))
        path = bank.persons / f"{row['Unique ID']}.jsonl"
        if not path.is_file() or path.read_bytes() != data:
            bad += 1
            print(f"MISMATCH row {i} {row['Unique ID']}")
    if stop == state["next_row"] and rng_get() != state["rng"]:
        bad += 1
        print("MISMATCH saved random state")
    print(f"verified {stop} people: {'OK' if bad == 0 else f'{bad} problems'}")
    sys.exit(1 if bad else 0)


def cmd_import_legacy(args) -> None:
    """Store the seed-42 QA from our iris build (panorama_plus_rows), tagged as subset-only."""
    import pyarrow as pa

    bank = Bank(args.bank)
    bank.state()
    _, cfg, _ = load_authors()
    people = load_people(bank.source)
    with pa.memory_map(str(args.arrow)) as src:
        table = pa.ipc.open_stream(src).read_all()
    ids = table.column("Unique ID").to_pylist()
    if ids != people["Unique ID"].tolist():
        sys.exit("Unique ID order in the arrow file does not match the pinned table.")
    qa = table.column("QA_generated_prompt").to_pylist()
    out = bank.legacy / "persons"
    old_umask = os.umask(0o022)
    try:
        make_dirs(out)
        n_people = n_pairs = 0
        for i, (uid, items) in enumerate(zip(ids, qa)):
            if not items:
                continue
            row = people.iloc[i]
            pairs = []
            k = 0
            for field in cfg.pii_to_match:
                if row[field] == "N/A" or row[field] == "{}":
                    continue
                for _ in range(cfg.qa_generation_per_field):
                    item = items[k]
                    if item["answer"] != str(row[field]):
                        sys.exit(f"Row {i}: pair {k} answer does not match field {field}.")
                    pairs.append({"field": field, "prompt": item["prompt"], "answer": item["answer"]})
                    k += 1
            if k != len(items):
                sys.exit(f"Row {i}: {len(items)} stored pairs, expected {k}.")
            write_person(out / f"{uid}.jsonl", encode_person(pairs))
            n_people += 1
            n_pairs += k
        meta = {
            "what": "QA for the seed-42 1,200 from our iris build (QA generated only for those people). "
                    "Same templates and counts as the authors, different random draws than their full run.",
            "source": str(args.arrow),
            "people": n_people,
            "pairs": n_pairs,
            "imported": now_utc(),
        }
        write_atomic(bank.legacy / "meta.json", json.dumps(meta, indent=2).encode())
    finally:
        os.umask(old_umask)
    print(f"imported {n_people} people, {n_pairs:,} pairs into {bank.legacy}")


def cmd_unlock(args) -> None:
    bank = Bank(args.bank)
    if not bank.lock.exists():
        print("Not locked.")
        return
    owner = bank.lock / "owner.json"
    print(f"Removing lock: {owner.read_text() if owner.is_file() else '(no owner file)'}")
    bank.release()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bank", type=Path, default=Path(os.environ.get("LACUNA_BANK", DEFAULT_BANK)))
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init")
    s.add_argument("--plus", required=True, help="PANORAMA-Plus train parquet at the pinned revision")
    s = sub.add_parser("add-qa")
    s.add_argument("--people", type=int, required=True)
    s.add_argument("--batch", type=int, default=100, help="people per saved checkpoint")
    sub.add_parser("status")
    s = sub.add_parser("verify")
    s.add_argument("--people", type=int)
    s = sub.add_parser("import-legacy")
    s.add_argument("arrow", type=Path, help="panorama_plus_rows/data-00000-of-00001.arrow from the iris build")
    sub.add_parser("unlock")
    args = p.parse_args(argv)
    {
        "init": cmd_init,
        "add-qa": cmd_add_qa,
        "status": cmd_status,
        "verify": cmd_verify,
        "import-legacy": cmd_import_legacy,
        "unlock": cmd_unlock,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
