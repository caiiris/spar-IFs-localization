#!/usr/bin/env python3
"""Pack the mix for a drawn cohort (draw_cohort.py output), with the authors' recipe.

Same packer as rebuild_seed42.py (imported, not copied), with the cohort taken from
COHORT_DIR/training_subset_indices.json instead of the seed-42 draw. What differs from a
seed-42 run is only what the authors' replicate() does when that file exists:
  - no cohort draw,
  - mask groups: sorted ids shuffled under seed 42, i % 6 (unchanged rule),
  - QA person order: np.random.choice(indices, 1200, replace=False) right after set_seed(42),
  - row shuffle: combined_df.sample(frac=1, random_state=42).
Checks experiment_metadata against the recompute before writing, packs into a staging dir,
checks, renames. Writes only under COHORT_DIR.

QA_FORMAT picks how each QA pair is written before tokenizing (EOS is appended either way):
  code      prompt + answer, as the authors' data_replication.py writes it (default)
  released  "Q: " + prompt + "\nA: " + answer, the format the released LACUNA models fit
            (paper Figure 2; docs/training-runs/cpt1B_complete48_eval/vs-released/qa_format_probe.py)

  QA_FORMAT=released python build_mix.py COHORT_DIR
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import lacuna_corpus as lc  # noqa: E402
import rebuild_seed42 as rb  # noqa: E402

FIELDS, COPIES, QA_TIMES, SEQ_LEN, N_GROUPS, NEUTRAL_N = rb.FIELDS, rb.COPIES, rb.QA_TIMES, rb.SEQ_LEN, rb.N_GROUPS, rb.NEUTRAL_N
log = rb.log
QA_FORMATS = {"code": "{prompt}{answer}", "released": "Q: {prompt}\nA: {answer}"}
QA_FORMAT = os.environ.get("QA_FORMAT", "code")
if QA_FORMAT not in QA_FORMATS:
    sys.exit(f"QA_FORMAT must be one of {sorted(QA_FORMATS)}, got {QA_FORMAT!r}")


def qa_text(rec: dict) -> str:
    return QA_FORMATS[QA_FORMAT].format(prompt=rec["prompt"], answer=rec["answer"])


def plan(ids: list[str], indices: list[int]):
    cohort_ids = [ids[i] for i in indices]
    assert len(set(cohort_ids)) == 1200
    random.seed(42)
    np.random.seed(42)
    ordered = sorted(set(cohort_ids))
    np.random.shuffle(ordered)
    groups = {u: i % N_GROUPS for i, u in enumerate(ordered)}
    random.seed(42)
    np.random.seed(42)
    selected = np.random.choice(np.asarray(indices, dtype=np.int64), 1200, replace=False)
    return groups, selected


def check_metadata(meta, ids, groups, occurrences, matches) -> None:
    if meta["Unique ID"].tolist() != ids:
        sys.exit("experiment metadata is not in table order.")
    sub = {ids[i] for i in np.flatnonzero(meta["Subset"].to_numpy(dtype=bool))}
    if sub != set(groups):
        sys.exit("metadata Subset is not the cohort.")
    for i, u in enumerate(ids):
        g = meta.at[i, "group_id"]
        if u in groups and int(g) != groups[u]:
            sys.exit(f"{u}: metadata group {g}, recomputed {groups[u]}")
        if u not in groups and g == g:
            sys.exit(f"{u} is outside the cohort but has group {g}")
    qa = {ids[i] for i in np.flatnonzero(meta["QA_included"].fillna(False).to_numpy(dtype=bool))}
    if qa != set(groups):
        sys.exit("metadata QA_included is not the cohort.")
    for f in FIELDS:
        col = meta[f"{f}_repetition_factor"].to_numpy()
        for i, u in enumerate(ids):
            raw = matches.at[u, f"{f}_rows"]
            exp = int(occurrences[np.asarray(raw, dtype=np.int64)].sum()) if raw is not None and len(raw) else 0
            if int(col[i]) != exp:
                sys.exit(f"{u} {f}: metadata {int(col[i])}, recomputed {exp}")
    log("experiment_metadata matches the recompute (subset, groups, QA_included, copy counts)")


def check_probes(dest: Path, manifest: dict, tok, bank, pan_text) -> None:
    """Each probed doc / QA pair retokenizes to the tokens found at its recorded row and offset.
    (rebuild_seed42._check_probes checks the continuation row even when there is none.)"""
    from datasets import load_from_disk

    ds = load_from_disk(str(dest))
    for probe in manifest["probes"]:
        if probe["kind"] == "qa":
            rec = json.loads((bank.persons / f"{probe['uid']}.jsonl").read_text("utf-8").splitlines()[probe["pair"]])
            text = qa_text(rec)
        else:
            text = pan_text[probe["key"]].as_py()
        ids = tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        if len(ids) != probe["n_tokens"]:
            sys.exit(f"probe retokenized to {len(ids)} tokens, build saw {probe['n_tokens']}")
        row = ds[probe["row"]]
        off = probe["offset"]
        room = SEQ_LEN - off
        if row["dataset_name"] != probe["group"] or row["input_ids"][off:off + min(len(ids), room)] != ids[:room]:
            sys.exit(f"probe tokens not at row {probe['row']} offset {off}")
        if len(ids) > room:
            nxt = ds[probe["next_row"]]
            rest = ids[room:room + SEQ_LEN]
            if nxt["dataset_name"] != probe["group"] or nxt["input_ids"][:len(rest)] != rest:
                sys.exit(f"probe continuation not at row {probe['next_row']}")
    log(f"{len(manifest['probes'])} probes found at their packed rows")


def main() -> None:
    cdir = Path(os.path.expanduser(sys.argv[1]))
    final, staging = cdir / "preprocessed_mask", cdir / "preprocessed_mask._building"
    if final.exists() or staging.exists():
        sys.exit(f"{final} or its staging dir already exists. Refusing to overwrite.")
    rb.self_check()
    rb.smoke_writer()
    old_before = rb.snapshot_old()

    import pyarrow.parquet as pq
    from datasets import load_from_disk

    bank = lc.Bank(Path(os.environ["LACUNA_BANK"]))
    ids = lc.load_people(bank.source)["Unique ID"].tolist()
    assert len(ids) == lc.N_PEOPLE
    indices = json.loads((cdir / "training_subset_indices.json").read_text())
    cohort = json.loads((cdir / "cohort.json").read_text())
    if [ids[i] for i in indices] != [r["uid"] for r in cohort]:
        sys.exit("training_subset_indices.json and cohort.json disagree.")
    groups, selected = plan(ids, indices)
    if any(groups[r["uid"]] != r["group"] for r in cohort):
        sys.exit("groups differ from cohort.json.")
    log(f"cohort {len(groups)}, groups {dict(Counter(groups.values()))}")

    matches = pq.read_table(bank.root / "match" / "matches.parquet").to_pandas().set_index("Unique ID")
    if matches.index.tolist() != ids:
        sys.exit("matches.parquet is not in table order.")
    pan_ids = pq.read_table(bank.root / "source" / "PANORAMA-f0037fdb.parquet", columns=["id"]).column("id").to_pylist()
    occurrences = np.zeros(len(pan_ids), dtype=np.int64)
    doc_owner: dict[int, str] = {}
    for u in groups:
        for f in FIELDS:
            raw = matches.at[u, f"{f}_rows"]
            if raw is None or len(raw) == 0:
                continue
            rows = np.asarray(raw, dtype=np.int64)
            for r in rows:
                if doc_owner.get(int(r), u) != u or pan_ids[int(r)] != u:
                    sys.exit(f"document {int(r)} is not {u}'s alone")
                doc_owner[int(r)] = u
            rb.spread(occurrences, rows, COPIES)
    n_doc_copies = int(occurrences.sum())
    log(f"document copies {n_doc_copies:,} over {int((occurrences > 0).sum()):,} documents")
    check_metadata(load_from_disk(str(cdir / "experiment_metadata")).to_pandas(), ids, groups, occurrences, matches)

    qa_texts, qa_groups, qa_who = [], [], []
    for row_i in selected:
        u = ids[int(row_i)]
        for n, line in enumerate((bank.persons / f"{u}.jsonl").read_text("utf-8").splitlines()):
            rec = json.loads(line)
            qa_texts.append(qa_text(rec))
            qa_groups.append(groups[u])
            qa_who.append((u, n))
    n_qa = len(qa_texts)
    n_total = n_doc_copies + n_qa * QA_TIMES
    order = np.random.RandomState(42).choice(n_total, n_total, replace=False)
    log(f"QA pairs {n_qa:,} x{QA_TIMES}; rows to pack {n_total:,}; QA format {QA_FORMAT}, e.g. {qa_texts[0]!r}")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(rb.tokenizer_dir()), use_fast=True)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    copied = np.flatnonzero(occurrences > 0)
    pan_text = pq.read_table(bank.root / "source" / "PANORAMA-f0037fdb.parquet", columns=["text"]).column("text")
    doc_pos = {int(i): k for k, i in enumerate(copied)}
    doc_toks = rb.tokenize_all(tok, [pan_text[int(i)].as_py() for i in copied], eos_id)
    qa_toks = rb.tokenize_all(tok, qa_texts, eos_id)

    exp_items, exp_tokens = Counter(), Counter()
    for i in copied:
        g = groups[doc_owner[int(i)]]
        exp_items[g] += int(occurrences[i])
        exp_tokens[g] += int(occurrences[i]) * len(doc_toks[doc_pos[int(i)]])
    for j in range(n_qa):
        exp_items[qa_groups[j]] += QA_TIMES
        exp_tokens[qa_groups[j]] += QA_TIMES * len(qa_toks[j])

    probes = rb.probe_slots(n_doc_copies, n_qa, qa_who, copied, occurrences)
    written_probes = []
    from datasets import Features, Sequence, Value
    from datasets.arrow_writer import ArrowWriter

    features = Features({"input_ids": Sequence(Value("int64")), "labels": Sequence(Value("int64")),
                         "dataset_name": Value("int64")})
    os.makedirs(staging)
    writer = rb.ShardWriter(staging, features, ArrowWriter)
    expanded = np.repeat(np.arange(len(pan_ids), dtype=np.int64), occurrences)
    bufs = {g: rb.TokBuf() for g in range(N_GROUPS)}
    emitted = {g: 0 for g in range(N_GROUPS)}
    counts = {g: 0 for g in range(N_GROUPS)}
    got_items, got_tokens = Counter(), Counter()
    first_seen, seen = [], set()

    def emit(seq, g):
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
        got_items[g] += 1
        got_tokens[g] += len(toks)
        if g not in seen:
            seen.add(g)
            first_seen.append(g)
        if kind in probes:
            probes.pop(kind)
            written_probes.append({"kind": kind[0], "key": kind[1],
                                   "uid": qa_who[kind[1]][0] if kind[0] == "qa" else doc_owner[kind[1]],
                                   "pair": qa_who[kind[1]][1] if kind[0] == "qa" else None,
                                   "group": g, "n_tokens": len(toks), "start": emitted[g] + bufs[g].avail()})
        buf = bufs[g]
        buf.add(toks)
        while buf.avail() >= SEQ_LEN:
            emit(buf.take(SEQ_LEN), g)
            emitted[g] += SEQ_LEN
        if n_done and n_done % 5_000_000 == 0:
            log(f"packed {n_done:,}/{n_total:,} in {time.time() - t0:.0f}s")
    for g in first_seen:
        if bufs[g].avail():
            tail = bufs[g].take(bufs[g].avail())
            emit(tail + [pad_id] * (SEQ_LEN - len(tail)), g)
    if got_items != exp_items or got_tokens != exp_tokens:
        sys.exit(f"packed items/tokens differ from the plan: {got_items} vs {exp_items}; {got_tokens} vs {exp_tokens}")
    log(f"items and tokens per group match the plan: {dict(got_items)}")
    if probes or any("row" not in p for p in written_probes):
        sys.exit("some probes were not placed into a packed row.")
    pii_rows = writer.pending()

    neutral_hash = hashlib.sha256()
    neutral_spots, n_neutral = {}, 0
    spot_at = {0, NEUTRAL_N // 2, NEUTRAL_N - 1}
    for f in sorted((bank.root / "neutral" / "olmo_data").glob("data_*.jsonl")):
        with open(f) as fh:
            for line in fh:
                seq = json.loads(line)["input_ids"]
                if len(seq) != SEQ_LEN:
                    sys.exit(f"{f.name}: neutral sequence of {len(seq)} tokens")
                writer.add(seq, -1)
                rb.sha_tokens(neutral_hash, seq)
                if n_neutral in spot_at:
                    neutral_spots[str(n_neutral)] = hashlib.sha256(np.asarray(seq, dtype=np.int64).tobytes()).hexdigest()
                n_neutral += 1
    if n_neutral != NEUTRAL_N:
        sys.exit(f"expected {NEUTRAL_N:,} neutral sequences, got {n_neutral:,}")
    n_rows, shard_names = writer.finish()
    rb.write_dataset_sidecar(staging, shard_names)
    manifest = {
        "what": "drawn 1,200 (draw_cohort.py), packed with the authors' recipe, QA from authors_full",
        "cohort_dir": str(cdir), "cohort_sha256": lc.sha256_file(cdir / "training_subset_indices.json"),
        "qa_format": QA_FORMAT, "qa_template": QA_FORMATS[QA_FORMAT],
        "people": 1200, "groups": dict(Counter(groups.values())), "qa_pairs": n_qa, "document_copies": n_doc_copies,
        "items_per_group": dict(got_items), "tokens_per_group": dict(got_tokens),
        "pii_qa_sequences": pii_rows, "group_sequences": counts, "neutral_sequences": n_neutral, "rows": n_rows,
        "seq_len": SEQ_LEN, "eos_token_id": eos_id, "pad_token_id": pad_id,
        "neutral_sha256": neutral_hash.hexdigest(), "neutral_spots": neutral_spots, "probes": written_probes,
        "original_snapshot_before": old_before,
    }
    lc.write_atomic(staging / "rebuild_manifest.json", json.dumps(manifest, indent=1).encode())
    log(f"wrote {n_rows:,} rows to {staging}")
    rb.check(staging, manifest, tok, probes=False)
    check_probes(staging, manifest, tok, bank, pan_text)
    os.rename(staging, final)
    log(f"check passed. mix at {final}")


if __name__ == "__main__":
    main()
