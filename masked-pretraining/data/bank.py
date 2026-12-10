"""Build the bank every later data step reads, from the public downloads only.

  python data/bank.py BANK --panorama PANORAMA.parquet --plus PANORAMA-Plus.parquet --npy part-000-00000.npy

Steps, each skipped when its output exists (rerun to resume):
  1. qa       the authors' QA pairs for all 9,665 PANORAMA-Plus people, walking the table in row order from
              seed 42 as their create_qa_dataset does (lacuna_corpus.py; qa/authors_full/persons/UID.jsonl)
  2. preset   the authors' seed-42 cohort, RandomState(42).choice(9665, 1200), the draw's starting point
  3. matches  per person and field, the PANORAMA documents that contain the value: the authors' info_match
              rule, value.lower() in text.lower() (match/matches.parquet). Also writes panorama_plus_rows/,
              the table the authors' instruction-data and memorization code read (their info_match output,
              without the co-occurrence and QA columns, which those steps don't use)
  4. neutral  the web text: the dolma2 .npy (raw uint32 tokens, no header) cut into 1,048,575 blocks of
              4,096 tokens, the short tail dropped (neutral/olmo_data/data_NNN.jsonl, 50,000 blocks per file)
PANORAMA and PANORAMA-Plus must be the pinned revisions (sha256 checked). The web text is checked against the
hash of the blocks in our pack.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lacuna_corpus as lc  # noqa: E402

PAN_REVISION = "f0037fdba4d2f2be771079c3388d48a1242af3e0"
PAN_SHA256 = "96d38b581e60876cf3a1ca6d155a519d6afc124c231fdf1856998f3aa7c2695b"
PAN_DOCS = 384794
SEQ_LEN, NEUTRAL_N, PER_FILE = 4096, 1_048_575, 50_000
EXPECTED = json.loads((HERE / "expected" / "pack_manifest_code_format.json").read_text())


def log(s):
    print(s, flush=True)


def step_qa(bank: Path, plus: Path):
    b = lc.Bank(bank)
    if not b.state_path.exists():
        lc.main(["--bank", str(bank), "init", "--plus", str(plus)])
    if b.state()["next_row"] < lc.N_PEOPLE:
        lc.main(["--bank", str(bank), "add-qa", "--people", str(lc.N_PEOPLE), "--batch", "500"])
    log(f"qa: {b.state()['pairs']:,} pairs for {b.state()['next_row']:,} people")


def step_preset(bank: Path):
    path = bank / "presets" / "seed42.json"
    if path.exists():
        return
    people = lc.load_people(lc.Bank(bank).source)
    idx = np.random.RandomState(42).choice(len(people), 1200, replace=False).tolist()
    ids = [people.at[i, "Unique ID"] for i in idx]
    lc.make_dirs(path.parent)
    lc.write_atomic(path, json.dumps({"name": "seed42", "unique_ids": ids, "row_indices": idx,
                                      "rng": "numpy.random.RandomState(42).choice(9665, 1200, replace=False)"},
                                     indent=1).encode())
    log(f"preset: the authors' seed-42 1,200 -> {path}")


def step_matches(bank: Path, panorama: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    out, rows_dir = bank / "match" / "matches.parquet", bank / "panorama_plus_rows"
    src = bank / "source" / f"PANORAMA-{PAN_REVISION[:8]}.parquet"
    if out.exists() and rows_dir.exists():
        return
    if lc.sha256_file(panorama) != PAN_SHA256:
        sys.exit(f"{panorama} is not srirxml/PANORAMA@{PAN_REVISION} (sha256 mismatch).")
    if not src.exists():
        shutil.copyfile(panorama, src)
    people = lc.load_people(lc.Bank(bank).source)
    _, cfg, _ = lc.load_authors()
    flds = list(cfg.pii_to_match)
    pan = pd.read_parquet(src, columns=["id", "text"])
    if len(pan) != PAN_DOCS:
        sys.exit(f"expected {PAN_DOCS} PANORAMA documents, got {len(pan)}")
    log("matches: scanning PANORAMA with the authors' rule (about 10 minutes)")
    pos = {u: i for i, u in enumerate(people["Unique ID"])}
    vals = [[str(people.at[i, f]).lower() for f in flds] for i in range(len(people))]
    rows = [[] for _ in range(len(people))]
    frows = [[[] for _ in range(len(people))] for _ in flds]
    for i, (uid, text) in enumerate(zip(pan["id"], pan["text"])):
        t, p = text.lower(), pos[uid]
        rows[p].append(i)
        for j, v in enumerate(vals[p]):
            if v in t:
                frows[j][p].append(i)
    cols = {"Unique ID": people["Unique ID"].tolist(), "Rows": rows}
    for j, f in enumerate(flds):
        cols[f"{f}_rows"] = frows[j]
    lc.make_dirs(out.parent)
    tmp = out.with_name(f".{out.name}.tmp")
    pq.write_table(pa.table(cols), tmp)
    os.replace(tmp, out)

    from datasets import Dataset

    df = people[flds + ["Unique ID"]].copy()
    df["Rows"] = rows
    for j, f in enumerate(flds):
        df[f"{f}_rows"] = frows[j]
    tmp_dir = rows_dir.with_name(rows_dir.name + "._building")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    Dataset.from_pandas(df, preserve_index=False).save_to_disk(str(tmp_dir))
    os.rename(tmp_dir, rows_dir)
    log(f"matches: {len(people):,} people x {len(flds)} fields -> {out}, {rows_dir}")


def step_neutral(bank: Path, npy: Path):
    d = bank / "neutral" / "olmo_data"
    done = bank / "neutral" / "meta.json"
    if done.exists():
        return
    size = npy.stat().st_size
    tokens = np.memmap(npy, dtype=np.uint32, mode="r", shape=(size // 4,))
    n = len(tokens) // SEQ_LEN
    if n != NEUTRAL_N:
        sys.exit(f"{npy}: {n:,} blocks of {SEQ_LEN}, expected {NEUTRAL_N:,}. Incomplete download?")
    shutil.rmtree(d, ignore_errors=True)
    lc.make_dirs(d)
    h = hashlib.sha256()
    spots = {}
    fh = None
    for i in range(n):
        if i % PER_FILE == 0:
            if fh:
                fh.close()
            fh = open(d / f"data_{i // PER_FILE:03d}.jsonl", "w")
        seq = np.asarray(tokens[i * SEQ_LEN:(i + 1) * SEQ_LEN], dtype=np.int64)
        h.update(np.int64(SEQ_LEN).tobytes())
        h.update(seq.tobytes())
        if str(i) in EXPECTED["neutral_spots"]:
            spots[str(i)] = hashlib.sha256(seq.tobytes()).hexdigest()
        fh.write(json.dumps({"input_ids": seq.tolist()}) + "\n")
        if (i + 1) % 100_000 == 0:
            log(f"neutral: {i + 1:,}/{n:,} blocks")
    fh.close()
    if h.hexdigest() != EXPECTED["neutral_sha256"] or spots != EXPECTED["neutral_spots"]:
        sys.exit(f"neutral: blocks hash {h.hexdigest()}, our pack's is {EXPECTED['neutral_sha256']}")
    lc.write_atomic(done, json.dumps({"sequences": n, "seq_len": SEQ_LEN, "sha256": h.hexdigest(),
                                      "source": str(npy)}, indent=1).encode())
    log(f"neutral: {n:,} blocks, hash matches our pack -> {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank", type=Path)
    ap.add_argument("--panorama", type=Path, required=True)
    ap.add_argument("--plus", type=Path, required=True)
    ap.add_argument("--npy", type=Path, help="needed for the neutral step only")
    ap.add_argument("--skip-neutral", action="store_true")
    a = ap.parse_args()
    a.bank.mkdir(parents=True, exist_ok=True)
    step_qa(a.bank, a.plus)
    step_preset(a.bank)
    step_matches(a.bank, a.panorama)
    if not a.skip_neutral:
        if a.npy is None:
            sys.exit("--npy is required for the neutral step")
        step_neutral(a.bank, a.npy)
    log("BANK_OK")


if __name__ == "__main__":
    main()
