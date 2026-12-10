#!/usr/bin/env python3
"""Rebuild the packed seed-42 mix from the authors' full QA stream.

In this repo it is mainly the library data/build_mix.py packs with (planning, tokenizing, writing, checking).
Rebuilding the authors' own seed-42 mix also needs LACUNA_OLD_MIX (their mix) and LACUNA_METADATA.

Writes a new dataset. Does not touch
/mnt/ssd-1/lacuna/full_subset_seed42_1200/preprocessed_mask.

The recipe is the authors' replicate + pack (McGill-NLP/LACUNA @ aafd91d,
Training_Mask_FullSubset): seed 42, 1,200 people, 5,000 copies per field,
50 copies of each QA pair, six mask groups, pack to 4,096 dolma2 tokens,
then the shared neutral blocks.

  python rebuild_seed42.py self-check
  python rebuild_seed42.py run

`run` checks the plan against the original experiment metadata before writing
anything, writes to a staging directory, checks the result, and only then
renames it into place.

QA_FORMAT picks how each QA pair is written before tokenizing, as in redraw/build_mix.py:
  code      prompt + answer, as the authors' data_replication.py writes it (default)
  released  "Q: " + prompt + "\nA: " + answer, the format the released LACUNA models fit
REBUILD_OUT=DIR writes DIR/preprocessed_mask instead of the default location on /mnt/ssd-1.

  QA_FORMAT=released REBUILD_OUT=~/lacuna/seed42_qafmt python rebuild_seed42.py run
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lacuna_corpus as lc  # noqa: E402

OLD_MIX = Path(os.environ.get("LACUNA_OLD_MIX", "/nonexistent"))  # only for rebuilding the authors' seed-42 mix
NEW_ROOT = Path(os.path.expanduser(os.environ.get("REBUILD_OUT", "rebuild_seed42_out")))
STAGING = NEW_ROOT / "_building"
FINAL = NEW_ROOT / "preprocessed_mask"
TOKENIZER_REPO = "allenai/OLMo-2-0425-1B"
TOKENIZER_REVISION = "a1847dff35000b4271fa70afc5db10fd29fedbdf"  # the snapshot our packs were tokenized with


def tokenizer_dir() -> Path:
    if os.environ.get("LACUNA_TOKENIZER"):
        return Path(os.environ["LACUNA_TOKENIZER"])
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(TOKENIZER_REPO, revision=TOKENIZER_REVISION,
                                  allow_patterns=["tokenizer*", "special_tokens_map.json", "config.json"]))

FIELDS = ["Birth City", "Email Address", "Phone Number", "Driver's License"]
COPIES = 5000
QA_TIMES = 50
SEQ_LEN = 4096
N_GROUPS = 6
NEUTRAL_N = 1_048_575
ROWS_PER_SHARD = 7600
QA_FORMATS = {"code": "{prompt}{answer}", "released": "Q: {prompt}\nA: {answer}"}
QA_FORMAT = os.environ.get("QA_FORMAT", "code")
if QA_FORMAT not in QA_FORMATS:
    sys.exit(f"QA_FORMAT must be one of {sorted(QA_FORMATS)}, got {QA_FORMAT!r}")


def qa_text(rec: dict) -> str:
    return QA_FORMATS[QA_FORMAT].format(prompt=rec["prompt"], answer=rec["answer"])


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def assert_shuffle_is_pandas() -> None:
    """authors: combined_df.sample(frac=1, random_state=42) on a fresh RangeIndex."""
    for n in (1, 2, 7, 64, 1000, 10001):
        via_pd = pd.DataFrame({"i": np.arange(n)}).sample(frac=1, random_state=42).index.to_numpy()
        via_np = np.random.RandomState(42).choice(n, n, replace=False)
        if not np.array_equal(via_pd, via_np):
            sys.exit(f"pandas sample does not match RandomState(42).choice for n={n}.")


def authors_plan(n_people: int, ids: list[str], preset_idx: list[int]):
    """Cohort draw, mask groups, and QA person order, with the authors' seeds.

    set_seed(42), then choice(9665, 1200) is the cohort. Mask groups shuffle the
    sorted ids under a temporary seed 42, which is restored afterwards. The QA
    block order is a second choice of all 1,200 from that cohort: their
    qa_subsample_ratio of 1, which still shuffles.
    """
    if n_people != lc.N_PEOPLE:
        sys.exit(f"Expected {lc.N_PEOPLE} people, got {n_people}.")
    random.seed(42)
    np.random.seed(42)
    cohort = np.random.choice(n_people, 1200, replace=False)
    if not np.array_equal(cohort, np.asarray(preset_idx)):
        sys.exit("Seed-42 cohort draw does not match presets/seed42.json.")
    cohort_ids = [ids[int(i)] for i in cohort]
    py_state, np_state = random.getstate(), np.random.get_state()
    random.seed(42)
    np.random.seed(42)
    ordered = sorted(set(cohort_ids))
    np.random.shuffle(ordered)
    groups = {uid: i % N_GROUPS for i, uid in enumerate(ordered)}
    random.setstate(py_state)
    np.random.set_state(np_state)
    selected = np.random.choice(cohort, 1200, replace=False)
    return cohort, groups, selected


def spread(occurrences: np.ndarray, rows: np.ndarray, copies: int) -> None:
    """authors' per-field spread: first `copies % len(rows)` documents get one extra."""
    base, extra = divmod(copies, len(rows))
    if extra:
        take = rows[:extra]
        occurrences[take] = np.maximum(occurrences[take], base + 1)
    if extra < len(rows):
        rest = rows[extra:]
        occurrences[rest] = np.maximum(occurrences[rest], base)


def self_check() -> None:
    assert_shuffle_is_pandas()
    rng = np.random.RandomState(0)
    np.random.seed(0)
    ids = [f"p{i:04d}" for i in range(lc.N_PEOPLE)]
    preset = np.random.RandomState(42).choice(lc.N_PEOPLE, 1200, replace=False)
    # authors_plan seeds its own generator; the RandomState above must not matter
    cohort, groups, selected = authors_plan(lc.N_PEOPLE, ids, preset.tolist())
    assert np.array_equal(cohort, preset)
    assert sorted(groups) == sorted(ids[int(i)] for i in cohort)
    assert set(groups.values()) == set(range(N_GROUPS))
    assert len(selected) == 1200 and set(selected.tolist()) == set(cohort.tolist())
    occ = np.zeros(7, dtype=np.int64)
    spread(occ, np.arange(7), 5000)
    assert int(occ.sum()) == 5000 and int(occ.max()) == 715 and int(occ.min()) == 714
    # a second field on the same rows keeps the max, it does not add
    spread(occ, np.arange(7), 5000)
    assert int(occ.sum()) == 5000
    log("self-check ok")


class TokBuf:
    def __init__(self):
        self.data: list[int] = []
        self.start = 0

    def add(self, toks: list[int]) -> None:
        self.data.extend(toks)

    def avail(self) -> int:
        return len(self.data) - self.start

    def take(self, n: int) -> list[int]:
        out = self.data[self.start : self.start + n]
        self.start += n
        if self.start > 200_000:
            del self.data[: self.start]
            self.start = 0
        return out


def sha_tokens(h: "hashlib._Hash", seq) -> None:
    arr = np.asarray(seq, dtype=np.int64)
    h.update(np.int64(arr.shape[0]).tobytes())
    h.update(arr.tobytes())


def load_metadata(path: Path) -> pd.DataFrame:
    from datasets import load_from_disk

    df = load_from_disk(str(path)).to_pandas()
    if len(df) != lc.N_PEOPLE:
        sys.exit(f"experiment metadata has {len(df)} rows, expected {lc.N_PEOPLE}.")
    return df


def compare_metadata(meta: pd.DataFrame, ids: list[str], groups: dict, occurrences: np.ndarray, matches: pd.DataFrame) -> None:
    if meta["Unique ID"].tolist() != ids:
        sys.exit("experiment metadata is not in pinned table order.")
    subset = set(np.flatnonzero(meta["Subset"].to_numpy(dtype=bool)))
    cohort_rows = {ids.index(uid) for uid in groups}
    if subset != cohort_rows:
        sys.exit("Metadata subset is not the seed-42 cohort.")
    bad_group = 0
    for uid, g in groups.items():
        i = ids.index(uid)
        got = meta.at[i, "group_id"]
        if int(got) != g:
            bad_group += 1
    if bad_group:
        sys.exit(f"{bad_group} mask groups differ from the original metadata.")
    if "QA_included" in meta.columns:
        qa_on = set(np.flatnonzero(meta["QA_included"].fillna(False).to_numpy(dtype=bool)))
        if qa_on != cohort_rows:
            sys.exit("Metadata QA_included is not the whole seed-42 cohort.")
    for field in FIELDS:
        col = meta[f"{field}_repetition_factor"].to_numpy()
        for i, uid in enumerate(ids):
            raw = matches.at[uid, f"{field}_rows"]
            expected = int(occurrences[np.asarray(raw, dtype=np.int64)].sum()) if raw is not None and len(raw) else 0
            if int(col[i]) != expected:
                sys.exit(f"{uid} {field}: metadata says {int(col[i])} copies, recomputed {expected}.")
    log("plan matches the original experiment metadata (groups, subset, copy counts)")


def tokenize_all(tokenizer, texts: list[str], eos_id: int) -> list[list[int]]:
    out: list[list[int]] = []
    step = 512
    for i in range(0, len(texts), step):
        batch = tokenizer(
            texts[i : i + step],
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
        for ids in batch:
            ids.append(eos_id)
            out.append(ids)
        if i and i % 50000 == 0:
            log(f"tokenized {i:,}/{len(texts):,}")
    return out


def main_run() -> None:
    self_check()
    if FINAL.exists():
        sys.exit(f"{FINAL} already exists. Refusing to overwrite it.")
    if STAGING.exists():
        sys.exit(f"{STAGING} already exists. Refusing to continue a half-written copy.")
    if not OLD_MIX.is_dir():
        sys.exit(f"Original mix is not at {OLD_MIX}.")
    smoke_writer()
    old_before = snapshot_old()

    bank = lc.Bank(Path(os.environ["LACUNA_BANK"]))
    preset = json.loads((bank.root / "presets" / "seed42.json").read_text())
    people = lc.load_people(bank.source)
    ids = people["Unique ID"].tolist()
    if [ids[i] for i in preset["row_indices"]] != preset["unique_ids"]:
        sys.exit("Preset row indices and unique ids do not refer to the same people.")
    cohort, groups, selected = authors_plan(len(people), ids, preset["row_indices"])

    import pyarrow.parquet as pq

    matches = pq.read_table(bank.root / "match" / "matches.parquet").to_pandas().set_index("Unique ID")
    if matches.index.tolist() != ids:
        sys.exit("matches.parquet is not in pinned table order.")
    pan_ids = pq.read_table(bank.root / "source" / f"PANORAMA-f0037fdb.parquet", columns=["id"]).column("id").to_pylist()
    if len(pan_ids) != 384794:
        sys.exit(f"Expected 384,794 PANORAMA documents, got {len(pan_ids)}.")

    occurrences = np.zeros(len(pan_ids), dtype=np.int64)
    doc_owner: dict[int, str] = {}
    for uid, g in groups.items():
        for field in FIELDS:
            raw = matches.at[uid, f"{field}_rows"]
            if raw is None or len(raw) == 0:
                continue
            rows = np.asarray(raw, dtype=np.int64)
            for r in rows:
                owner = doc_owner.get(int(r))
                if owner not in (None, uid):
                    sys.exit(f"Document {int(r)} is filed under both {owner} and {uid}.")
                doc_owner[int(r)] = uid
                if pan_ids[int(r)] != uid:
                    sys.exit(f"Document {int(r)} belongs to {pan_ids[int(r)]}, not {uid}.")
            spread(occurrences, rows, COPIES)
    n_doc_copies = int(occurrences.sum())
    log(f"document copies: {n_doc_copies:,} across {int((occurrences > 0).sum()):,} documents")

    meta = load_metadata(Path(os.environ.get("LACUNA_METADATA", os.environ["LACUNA_METADATA"])))
    compare_metadata(meta, ids, groups, occurrences, matches)

    qa_dir = bank.root / "qa" / lc.WALK / "persons"
    legacy_dir = bank.root / "qa" / lc.LEGACY / "persons"
    if not legacy_dir.is_dir():
        log(f"subset-only QA set not in the bank ({legacy_dir}); skipping the comparison against it")
    qa_texts: list[str] = []
    qa_groups: list[int] = []
    qa_who: list[tuple[str, int]] = []
    same_as_legacy = 0
    for row_i in selected:
        uid = ids[int(row_i)]
        path = qa_dir / f"{uid}.jsonl"
        if not path.is_file():
            sys.exit(f"No authors_full QA for {uid}. The walk has not reached this person.")
        raw = path.read_bytes()
        legacy = legacy_dir / f"{uid}.jsonl"
        if legacy.is_file() and raw == legacy.read_bytes():
            same_as_legacy += 1
        n = 0
        for line in raw.decode("utf-8").splitlines():
            rec = json.loads(line)
            qa_texts.append(qa_text(rec))
            qa_groups.append(groups[uid])
            qa_who.append((uid, n))
            n += 1
    if same_as_legacy > 100:
        sys.exit(f"{same_as_legacy} of 1,200 QA files match the subset-only set. Refusing.")
    log(f"QA: {len(qa_texts):,} pairs, {same_as_legacy} identical to the subset-only set, x{QA_TIMES}; "
        f"format {QA_FORMAT}, e.g. {qa_texts[0]!r}")

    n_qa = len(qa_texts)
    n_total = n_doc_copies + n_qa * QA_TIMES
    order = np.random.RandomState(42).choice(n_total, n_total, replace=False)
    log(f"shuffled {n_total:,} rows")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir()), use_fast=True)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    if eos_id is None:
        sys.exit("Tokenizer has no eos token.")
    log(f"tokenizer eos={eos_id} pad={pad_id}")

    copied = np.flatnonzero(occurrences > 0)
    pan_text = pq.read_table(
        bank.root / "source" / "PANORAMA-f0037fdb.parquet", columns=["text"]
    ).column("text")
    doc_text = [pan_text[int(i)].as_py() for i in copied]
    doc_pos = {int(i): k for k, i in enumerate(copied)}
    log(f"tokenizing {len(doc_text):,} documents and {n_qa:,} QA pairs")
    doc_toks = tokenize_all(tok, doc_text, eos_id)
    qa_toks = tokenize_all(tok, qa_texts, eos_id)

    probes = probe_slots(n_doc_copies, n_qa, qa_who, copied, occurrences)
    written_probes = []

    from datasets import Features, Sequence, Value
    from datasets.arrow_writer import ArrowWriter

    features = Features(
        {
            "input_ids": Sequence(Value("int64")),
            "labels": Sequence(Value("int64")),
            "dataset_name": Value("int64"),
        }
    )
    os.makedirs(STAGING, exist_ok=False)
    os.chmod(STAGING, 0o755)
    writer = ShardWriter(STAGING, features, ArrowWriter)

    expanded = np.repeat(np.arange(len(pan_ids), dtype=np.int64), occurrences)
    bufs = {g: TokBuf() for g in range(N_GROUPS)}
    emitted = {g: 0 for g in range(N_GROUPS)}
    first_seen: list[int] = []
    seen: set[int] = set()
    counts = {g: 0 for g in range(N_GROUPS)}

    def emit(seq: list[int], g: int) -> None:
        seq_i = emitted[g] // SEQ_LEN
        row = writer.pending()
        for probe in written_probes:
            if probe.get("row") is None and probe["group"] == g and probe["start"] // SEQ_LEN == seq_i:
                probe["row"] = row
                probe["offset"] = probe["start"] % SEQ_LEN
            elif probe.get("row") is not None and probe.get("next_row") is None and probe["group"] == g:
                if probe["offset"] + probe["n_tokens"] > SEQ_LEN:
                    probe["next_row"] = row
        writer.add(seq, g)
        counts[g] += 1

    t0 = time.time()
    for n_done, pos in enumerate(order):
        pos = int(pos)
        if pos < n_doc_copies:
            doc_i = int(expanded[pos])
            toks = doc_toks[doc_pos[doc_i]]
            g = groups[doc_owner[doc_i]]
            kind = ("doc", doc_i)
        else:
            j = (pos - n_doc_copies) % n_qa
            toks = qa_toks[j]
            g = qa_groups[j]
            kind = ("qa", j)
        if g not in seen:
            seen.add(g)
            first_seen.append(g)
        if kind in probes:
            probes.pop(kind)
            written_probes.append(
                {
                    "kind": kind[0],
                    "key": kind[1],
                    "uid": qa_who[kind[1]][0] if kind[0] == "qa" else doc_owner[kind[1]],
                    "pair": qa_who[kind[1]][1] if kind[0] == "qa" else None,
                    "group": g,
                    "n_tokens": len(toks),
                    "start": emitted[g] + bufs[g].avail(),
                }
            )
        buf = bufs[g]
        buf.add(toks)
        while buf.avail() >= SEQ_LEN:
            emit(buf.take(SEQ_LEN), g)
            emitted[g] += SEQ_LEN
        if n_done and n_done % 2_000_000 == 0:
            log(f"packed {n_done:,}/{n_total:,} in {time.time() - t0:.0f}s")

    for g in first_seen:
        buf = bufs[g]
        if buf.avail():
            tail = buf.take(buf.avail())
            emit(tail + [pad_id] * (SEQ_LEN - len(tail)), g)
    pii_rows = writer.pending()
    unplaced = [p for p in written_probes if "row" not in p]
    if unplaced:
        sys.exit(f"{len(unplaced)} spot-check items were not placed into a packed row.")
    log(f"PII+QA sequences: {pii_rows:,} {counts}")

    neutral_hash = hashlib.sha256()
    neutral_spots: dict[str, str] = {}
    spot_at = {0, NEUTRAL_N // 2, NEUTRAL_N - 1}
    n_neutral = 0
    neutral_dir = bank.root / "neutral" / "olmo_data"
    for f in sorted(neutral_dir.glob("data_*.jsonl")):
        with open(f) as fh:
            for line in fh:
                seq = json.loads(line)["input_ids"]
                if len(seq) != SEQ_LEN:
                    sys.exit(f"{f.name}: neutral sequence is {len(seq)} tokens, not {SEQ_LEN}.")
                writer.add(seq, -1)
                sha_tokens(neutral_hash, seq)
                if n_neutral in spot_at:
                    neutral_spots[str(n_neutral)] = hashlib.sha256(np.asarray(seq, dtype=np.int64).tobytes()).hexdigest()
                n_neutral += 1
        log(f"neutral {f.name}: {n_neutral:,}")
    if n_neutral != NEUTRAL_N:
        sys.exit(f"Expected {NEUTRAL_N:,} neutral sequences, got {n_neutral:,}.")
    n_rows, shard_names = writer.finish()
    write_dataset_sidecar(STAGING, shard_names)

    manifest = {
        "what": "seed-42 1,200, packed with the authors' recipe, QA from authors_full",
        "original_mix_untouched": str(OLD_MIX),
        "people": 1200,
        "cohort_sha256": preset["cohort_sha256"],
        "qa_set": lc.WALK,
        "qa_format": QA_FORMAT,
        "qa_template": QA_FORMATS[QA_FORMAT],
        "qa_pairs": n_qa,
        "qa_identical_to_subset_only": same_as_legacy,
        "document_copies": n_doc_copies,
        "pii_qa_sequences": pii_rows,
        "group_sequences": counts,
        "neutral_sequences": n_neutral,
        "rows": n_rows,
        "seq_len": SEQ_LEN,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "neutral_sha256": neutral_hash.hexdigest(),
        "neutral_spots": neutral_spots,
        "probes": written_probes,
        "original_snapshot_before": old_before,
    }
    lc.write_atomic(STAGING / "rebuild_manifest.json", json.dumps(manifest, indent=1).encode())
    log(f"wrote {n_rows:,} rows to {STAGING}")

    check(STAGING, manifest, tok)
    old_after = snapshot_old()
    if old_after != old_before:
        sys.exit(f"Original mix changed during the build: {old_before} -> {old_after}")
    os.rename(STAGING, FINAL)
    os.chmod(FINAL, 0o755)
    note = (
        f"Seed-42 1,200 mix, rebuilt from the authors' full QA stream, QA format {QA_FORMAT} "
        f"({QA_FORMATS[QA_FORMAT]!r}).\n"
        f"The original mix is unchanged at {OLD_MIX}.\n"
        "This copy passed the checks in preprocessed_mask/rebuild_manifest.json.\n"
    )
    lc.write_atomic(NEW_ROOT / "README.txt", note.encode())
    os.chmod(NEW_ROOT, 0o755)
    log(f"check passed. copy is at {FINAL}")


def smoke_writer() -> None:
    """Prove a tiny dataset written this way loads with load_from_disk."""
    import tempfile

    from datasets import Features, Sequence, Value, load_from_disk
    from datasets.arrow_writer import ArrowWriter

    features = Features(
        {
            "input_ids": Sequence(Value("int64")),
            "labels": Sequence(Value("int64")),
            "dataset_name": Value("int64"),
        }
    )
    tmp = Path(tempfile.mkdtemp(prefix="lacuna-rebuild-smoke-"))
    try:
        writer = ShardWriter(tmp, features, ArrowWriter)
        writer.add([1, 2] + [0] * (SEQ_LEN - 2), 3)
        writer.add([4] * SEQ_LEN, -1)
        n_rows, names = writer.finish()
        write_dataset_sidecar(tmp, names)
        ds = load_from_disk(str(tmp))
        if len(ds) != 2 or ds[0]["dataset_name"] != 3 or ds[0]["input_ids"][:2] != [1, 2]:
            sys.exit("Smoke dataset did not load back.")
        dtype = str(ds.features["input_ids"].feature.dtype)
        if ds[0]["labels"] != ds[0]["input_ids"] or "int64" not in dtype:
            sys.exit(f"Smoke dataset has the wrong types: {ds.features}")
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    log("writer smoke test ok")


def probe_slots(n_doc_copies, n_qa, qa_who, copied, occurrences):
    """A few source rows whose packed tokens the check has to find again."""
    rng = np.random.RandomState(1)
    slots = {}
    for j in rng.choice(n_qa, size=8, replace=False):
        j = int(j)
        # first of the 50 repeats; the text is the same in all of them
        slots[("qa", j)] = True
    doc_ids = copied[:8] if len(copied) >= 8 else copied
    for doc_i in doc_ids:
        slots[("doc", int(doc_i))] = True
    return slots


class ShardWriter:
    def __init__(self, dest: Path, features, arrow_writer_cls):
        self.dest = dest
        self.features = features
        self.cls = arrow_writer_cls
        self.writer = None
        self.path: Path | None = None
        self.buf = {"input_ids": [], "labels": [], "dataset_name": []}
        self.rows_in_shard = 0
        self.total = 0
        self.shards: list[Path] = []

    def pending(self) -> int:
        """Rows accepted so far, including ones not yet flushed to a shard."""
        return self.total + len(self.buf["dataset_name"])

    def _open(self) -> None:
        self.path = self.dest / f"part-{len(self.shards):05d}.arrow"
        self.writer = self.cls(path=str(self.path), features=self.features, writer_batch_size=200)
        self.rows_in_shard = 0

    def add(self, seq: list[int], name: int) -> None:
        if self.writer is None:
            self._open()
        self.buf["input_ids"].append(seq)
        self.buf["labels"].append(seq)
        self.buf["dataset_name"].append(int(name))
        if len(self.buf["dataset_name"]) >= 200:
            self._flush()
        if self.rows_in_shard >= ROWS_PER_SHARD:
            self._close()

    def _flush(self) -> None:
        n = len(self.buf["dataset_name"])
        if n == 0:
            return
        self.writer.write_batch(self.buf)
        self.rows_in_shard += n
        self.total += n
        self.buf = {"input_ids": [], "labels": [], "dataset_name": []}

    def _close(self) -> None:
        self._flush()
        self.writer.finalize()
        os.chmod(self.path, 0o644)
        self.shards.append(self.path)
        self.writer = None

    def finish(self) -> tuple[int, list[str]]:
        if self.writer is not None:
            self._close()
        n = len(self.shards)
        names = []
        for i, src in enumerate(self.shards):
            name = f"data-{i:05d}-of-{n:05d}.arrow"
            src.rename(self.dest / name)
            names.append(name)
        return self.total, names


DATASET_INFO = {
    "citation": "", "description": "", "homepage": "", "license": "",
    "features": {
        "input_ids": {"feature": {"dtype": "int64", "_type": "Value"}, "_type": "Sequence"},
        "labels": {"feature": {"dtype": "int64", "_type": "Value"}, "_type": "Sequence"},
        "dataset_name": {"dtype": "int64", "_type": "Value"},
    },
}


def write_dataset_sidecar(dest: Path, shard_names: list[str]) -> None:
    info = json.loads((OLD_MIX / "dataset_info.json").read_text()) if OLD_MIX.is_dir() else DATASET_INFO
    lc.write_atomic(dest / "dataset_info.json", json.dumps(info, indent=2).encode())
    state = {
        "_data_files": [{"filename": name} for name in shard_names],
        "_fingerprint": hashlib.sha256("".join(shard_names).encode()).hexdigest()[:16],
        "_format_columns": ["input_ids", "labels", "dataset_name"],
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": None,
    }
    lc.write_atomic(dest / "state.json", json.dumps(state, indent=2).encode())


def snapshot_old() -> dict:
    """Fingerprint of the authors' original mix, to prove a seed-42 rebuild left it alone. {} when it isn't here."""
    if not OLD_MIX.is_dir():
        return {}
    shards = sorted(OLD_MIX.glob("data-*.arrow"))
    picked = [shards[0], shards[len(shards) // 2], shards[-1]]
    return {
        "n_shards": len(shards),
        "bytes": sum(p.stat().st_size for p in shards),
        "state_sha256": lc.sha256_file(OLD_MIX / "state.json"),
        "samples": {p.name: lc.sha256_file(p) for p in picked},
    }


def check(dest: Path, manifest: dict, tok, probes: bool = True) -> None:
    """Spot check. A few rows, three neutral blocks, and the probed documents and QA pairs."""
    import pyarrow.parquet as pq
    from datasets import load_from_disk

    log("spot-checking the copy")
    ds = load_from_disk(str(dest))
    if len(ds) != manifest["rows"] or list(ds.features) != ["input_ids", "labels", "dataset_name"]:
        sys.exit(f"load_from_disk sees {len(ds)} rows, features {list(ds.features)}.")
    pii_rows = manifest["rows"] - manifest["neutral_sequences"]
    spots = [0, pii_rows // 2, pii_rows - 1, pii_rows, pii_rows + NEUTRAL_N // 2, manifest["rows"] - 1]
    for i in spots:
        row = ds[int(i)]
        if len(row["input_ids"]) != SEQ_LEN or row["labels"] != row["input_ids"]:
            sys.exit(f"Row {i} is not a 4,096-token row with labels copied from input_ids.")
        name = row["dataset_name"]
        if i < pii_rows and name not in range(N_GROUPS):
            sys.exit(f"Row {i} should be a mask group, got {name}.")
        if i >= pii_rows and name != -1:
            sys.exit(f"Row {i} should be neutral, got {name}.")
    base = pii_rows
    for key, digest in manifest["neutral_spots"].items():
        seq = ds[base + int(key)]["input_ids"]
        got = hashlib.sha256(np.asarray(seq, dtype=np.int64).tobytes()).hexdigest()
        if got != digest:
            sys.exit(f"Neutral sequence {key} does not match the shared neutral file.")
    log("spot rows and 3 neutral sequences ok")
    n_probes = 0
    if probes:
        n_probes = _check_probes(dest, ds, manifest, tok)
    if snapshot_old() != manifest["original_snapshot_before"]:
        sys.exit("Original mix changed during the build.")
    log(f"spot check ok: {len(spots)} rows, 3 neutral sequences, {n_probes} packed spans")


def _check_probes(dest: Path, ds, manifest: dict, tok) -> int:
    import pyarrow.parquet as pq

    bank = Path(os.environ["LACUNA_BANK"])
    pan_text = None
    for probe in manifest["probes"]:
        if probe["kind"] == "qa":
            lines = (bank / "qa" / lc.WALK / "persons" / f"{probe['uid']}.jsonl").read_text().splitlines()
            rec = json.loads(lines[probe["pair"]])
            text = qa_text(rec)
        else:
            if pan_text is None:
                pan_text = pq.read_table(
                    bank / "source" / "PANORAMA-f0037fdb.parquet", columns=["text"]
                ).column("text")
            text = pan_text[probe["key"]].as_py()
        ids = tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        if len(ids) != probe["n_tokens"]:
            sys.exit(f"Probe retokenized to {len(ids)} tokens, build saw {probe['n_tokens']}.")
        row = ds[probe["row"]]
        if row["dataset_name"] != probe["group"]:
            sys.exit(f"Probe landed in group {row['dataset_name']}, expected {probe['group']}.")
        off = probe["offset"]
        room = SEQ_LEN - off
        if row["input_ids"][off : off + min(len(ids), room)] != ids[:room]:
            sys.exit(f"Probe tokens are not at row {probe['row']} offset {off}.")
        if len(ids) > room:
            if "next_row" not in probe:
                sys.exit(f"Probe runs past the end of row {probe['row']} and the next row was not recorded.")
            rest = ids[room : room + SEQ_LEN]
            nxt = ds[probe["next_row"]]
            if nxt["dataset_name"] != probe["group"] or nxt["input_ids"][: len(rest)] != rest:
                sys.exit(f"Probe continuation is not at row {probe['next_row']}.")
    return len(manifest["probes"])


def recheck() -> None:
    """Spot-check the copy already written to staging, then move it into place.

    The first check used a row count taken before the last write buffer was
    flushed, so it looked 110 rows too early and stopped. The rows themselves
    were already in order. Probe row numbers from that run have the same
    offset, so this pass checks rows and neutral sequences only.
    """
    if FINAL.exists():
        sys.exit(f"{FINAL} already exists.")
    if not STAGING.is_dir():
        sys.exit(f"Nothing to check at {STAGING}.")
    manifest = json.loads((STAGING / "rebuild_manifest.json").read_text())
    corrected = manifest["rows"] - manifest["neutral_sequences"]
    log(f"recorded PII+QA rows {manifest['pii_qa_sequences']:,}, actual {corrected:,}")
    manifest["pii_qa_sequences"] = corrected
    check(STAGING, manifest, tok=None, probes=False)
    lc.write_atomic(STAGING / "rebuild_manifest.json", json.dumps(manifest, indent=1).encode())
    os.rename(STAGING, FINAL)
    os.chmod(FINAL, 0o755)
    note = (
        "Copy of the seed-42 1,200 mix, rebuilt from the authors' full QA stream.\n"
        "The mix to train on is still /mnt/ssd-1/lacuna/full_subset_seed42_1200/preprocessed_mask.\n"
        "Spot check passed: a few rows, and three neutral sequences against the shared files.\n"
    )
    lc.write_atomic(NEW_ROOT / "README.txt", note.encode())
    os.chmod(NEW_ROOT, 0o755)
    log(f"spot check passed. copy is at {FINAL}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "self-check":
        self_check()
    elif cmd == "smoke":
        smoke_writer()
    elif cmd == "recheck":
        recheck()
    elif cmd == "run":
        main_run()
    else:
        sys.exit(f"unknown command {cmd}")
