#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0", "pandas>=2.0", "pyarrow>=14", "pyyaml>=6"]
# ///
"""lacuna-draw: choose people from the bank and export their data.

Use a packed mix as is (the authors' seed-42 1,200, or the cleaned complete48 1,200):
  lacuna_draw.py prebuilt
  lacuna_draw.py link seed42        # or: link complete48

Choose people (writes a small draw file, default ./lacuna-draws/):
  lacuna_draw.py seed42
  lacuna_draw.py random --n 1200 --seed S [--pool-rows K]
  lacuna_draw.py ids FILE
Add --share (and --note "...") to record the draw in the shared registry.

seed42 loads the authors' saved list of 1,200 people (numpy seed 42).
--seed on random only chooses who is in the draw. QA is always the authors' set.

See everyone's shared draws:
  lacuna_draw.py registry

Write a draw's data out, unpacked:
  lacuna_draw.py export DRAW.json --out DIR

  lacuna_draw.py status

Admin, once, on iris: admin-preset, admin-match, admin-neutral.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import shutil
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lacuna_corpus as lc  # noqa: E402

PAN_REPO = "srirxml/PANORAMA"
PAN_REVISION = "f0037fdba4d2f2be771079c3388d48a1242af3e0"
PAN_SHA256 = "96d38b581e60876cf3a1ca6d155a519d6afc124c231fdf1856998f3aa7c2695b"
PAN_DOCS = 384794
NEUTRAL_SEQUENCES = 1048575
NEUTRAL_URL = (
    "https://olmo-data.org/preprocessed/dclm/text_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/"
    "allenai/dolma2-tokenizer/part-000-00000.npy"
)
PACKED_SEED42 = "/mnt/ssd-1/lacuna/full_subset_seed42_1200/preprocessed_mask"
COMPLETE48 = "/mnt/ssd-1/lacuna/cohort_complete48"
LINKABLE = {
    "seed42": {"preprocessed_mask": PACKED_SEED42},
    "complete48": {x: f"{COMPLETE48}/{x}" for x in ("preprocessed_mask", "experiment_metadata", "instruction_data")},
}


class Paths:
    def __init__(self, bank: Path):
        self.bank = bank
        self.preset = bank / "presets" / "seed42.json"
        self.panorama = bank / "source" / f"PANORAMA-{PAN_REVISION[:8]}.parquet"
        self.match_dir = bank / "match"
        self.matches = self.match_dir / "matches.parquet"
        self.match_meta = self.match_dir / "meta.json"
        self.neutral_dir = bank / "neutral" / "olmo_data"
        self.neutral_meta = bank / "neutral" / "meta.json"
        self.registry = bank / "registry"

    def persons(self, qa_set: str) -> Path:
        return self.bank / "qa" / qa_set / "persons"


def fields() -> list[str]:
    _, cfg, _ = lc.load_authors()
    return list(cfg.pii_to_match)


def draw_indices(pool_size: int, n: int, seed: int) -> np.ndarray:
    """Same call and generator as the authors' cohort draw: with pool_size 9,665,
    n 1,200 and seed 42 this returns their seed-42 rows, in their order."""
    return np.random.RandomState(seed).choice(pool_size, n, replace=False)


def cohort_sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def pool(paths: Paths, people: pd.DataFrame, pool_rows: int | None) -> tuple[list[str], int | None]:
    """People who have authors' QA, in table order. The pool is the first K rows,
    so a draw can be reproduced after the walk has grown."""
    ids = people["Unique ID"].tolist()
    done = lc.Bank(paths.bank).state()["next_row"]
    k = done if pool_rows is None else pool_rows
    if k > done:
        sys.exit(f"--pool-rows {k} is past the walk ({done} people so far).")
    return ids[:k], k


def qa_hashes(paths: Paths, qa_set: str, ids: list[str]) -> dict[str, str]:
    d = paths.persons(qa_set)
    missing = [u for u in ids if not (d / f"{u}.jsonl").is_file()]
    if missing:
        msg = f"{len(missing)} of {len(ids)} people have no QA in {qa_set}."
        if qa_set == lc.WALK:
            state = lc.Bank(paths.bank).state()
            msg += f" The walk is at row {state['next_row']} of {state['table']['people']}."
        sys.exit(msg)
    return {u: lc.sha256_file(d / f"{u}.jsonl") for u in ids}


def write_draw(args, method: str, ids: list[str], qa_set: str, extra: dict) -> None:
    paths = Paths(args.bank)
    if len(set(ids)) != len(ids):
        sys.exit("The draw has repeated people.")
    full = cohort_sha(ids)
    draw = {
        "name": full[:12],
        "cohort_sha256": full,
        "method": method,
        **extra,
        "qa_set": qa_set,
        "n": len(ids),
        "unique_ids": ids,
        "qa_sha256": qa_hashes(paths, qa_set, ids),
        "table": {"repo": lc.PLUS_REPO, "revision": lc.PLUS_REVISION, "sha256": lc.PLUS_SHA256},
        "created": lc.now_utc(),
        "user": getpass.getuser(),
        "host": socket.gethostname(),
    }
    if args.note:
        draw["note"] = args.note
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{draw['name']}-{qa_set}.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old["cohort_sha256"] != full or old["qa_sha256"] != draw["qa_sha256"]:
            sys.exit(f"{path} exists with different people or QA. Refusing to overwrite.")
        print(f"Same draw already saved: {path}")
    else:
        lc.write_atomic(path, json.dumps(draw, indent=1).encode())
        print(f"{method} draw of {len(ids)} people, QA set {qa_set}")
        print(f"saved {path}")
    if args.share:
        share(paths, draw)


def share(paths: Paths, draw: dict) -> None:
    """Add the draw to the shared registry. One file per draw; the registry folder is
    sticky, so anyone can add a file but only its owner can remove or replace it."""
    if not paths.registry.is_dir():
        sys.exit(f"No shared registry at {paths.registry}. Ask iris to run admin-registry.")
    dst = paths.registry / f"{draw['name']}-{draw['qa_set']}.json"
    if dst.exists():
        old = json.loads(dst.read_text())
        if old["cohort_sha256"] != draw["cohort_sha256"] or old["qa_sha256"] != draw["qa_sha256"]:
            sys.exit(f"{dst} exists with different people or QA. Something is wrong; tell iris.")
        print(f"Already in the registry (shared by {old['user']} on {old['created'][:10]}): {dst}")
        return
    tmp = paths.registry / f".{dst.name}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(json.dumps(draw, indent=1).encode())
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(tmp, 0o644)
    try:
        os.link(tmp, dst)
        print(f"shared {dst}")
    except FileExistsError:
        print(f"Someone shared this draw at the same moment: {dst}")
    finally:
        tmp.unlink()


def cmd_registry(args) -> None:
    paths = Paths(args.bank)
    if not paths.registry.is_dir():
        sys.exit(f"No shared registry at {paths.registry}.")
    entries = []
    for f in paths.registry.glob("*.json"):
        try:
            entries.append((f, json.loads(f.read_text())))
        except (OSError, json.JSONDecodeError):
            print(f"skipping unreadable {f.name}", file=sys.stderr)
    entries.sort(key=lambda e: e[1].get("created", ""))
    if not entries:
        print("No shared draws yet.")
        return
    print(f"{'created':<11} {'user':<14} {'draw':<12} {'qa set':<19} {'method':<7} {'n':>5}  {'seed':>6}  {'pool':>5}  note")
    for f, d in entries:
        pool_rows = (d.get("pool") or {}).get("pool_rows")
        print(
            f"{d.get('created', '')[:10]:<11} {d.get('user', ''):<14} {d.get('name', ''):<12} "
            f"{d.get('qa_set', ''):<19} {d.get('method', ''):<7} {d.get('n', 0):>5}  "
            f"{str(d.get('seed', '-')):>6}  {str(pool_rows or '-'):>5}  {d.get('note', '')}"
        )
    print(f"\nTo export one: lacuna_draw.py export {paths.registry}/NAME-QASET.json --out DIR")


def cmd_admin_registry(args) -> None:
    paths = Paths(args.bank)
    paths.registry.mkdir(exist_ok=True)
    os.chmod(paths.registry, 0o1777)
    print(f"registry ready: {paths.registry} (mode 1777)")


def load_ids_file(path: Path) -> list[str]:
    text = path.read_text().strip()
    if text.startswith("["):
        return [str(x) for x in json.loads(text)]
    return [line.strip() for line in text.splitlines() if line.strip()]


def cmd_seed42(args) -> None:
    paths = Paths(args.bank)
    if not paths.preset.is_file():
        sys.exit("No seed-42 preset in the bank yet.")
    preset = json.loads(paths.preset.read_text())
    write_draw(args, "seed42", preset["unique_ids"], lc.WALK, {"preset": str(paths.preset)})


def cmd_random(args) -> None:
    paths = Paths(args.bank)
    people = lc.load_people(lc.Bank(args.bank).source)
    ids, k = pool(paths, people, args.pool_rows)
    if args.n > len(ids):
        sys.exit(f"Asked for {args.n} people, only {len(ids)} have QA ({len(ids)} so far).")
    idx = draw_indices(len(ids), args.n, args.seed)
    chosen = [ids[i] for i in idx]
    extra = {
        "seed": args.seed,
        "rng": "numpy.random.RandomState(seed).choice(pool_size, n, replace=False) over the pool in table order",
        "pool": {"qa_set": lc.WALK, "pool_rows": k, "pool_size": len(ids)},
    }
    write_draw(args, "random", chosen, lc.WALK, extra)


def cmd_ids(args) -> None:
    people = lc.load_people(lc.Bank(args.bank).source)
    known = set(people["Unique ID"])
    ids = load_ids_file(Path(args.file))
    unknown = [u for u in ids if u not in known]
    if unknown:
        sys.exit(f"{len(unknown)} IDs are not in PANORAMA-Plus, e.g. {unknown[0]}.")
    write_draw(args, "ids", ids, lc.WALK, {"ids_file": str(Path(args.file).resolve())})


def write_stream(path: Path, lines) -> tuple[int, str]:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    h = hashlib.sha256()
    n = 0
    with open(tmp, "wb") as fh:
        for line in lines:
            b = (json.dumps(line, ensure_ascii=False) + "\n").encode("utf-8")
            fh.write(b)
            h.update(b)
            n += 1
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)
    return n, h.hexdigest()


def cmd_export(args) -> None:
    import pyarrow.parquet as pq

    paths = Paths(args.bank)
    draw = json.loads(Path(args.draw).read_text())
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty. Pick a new directory.")
    if not paths.matches.is_file():
        sys.exit("The bank has no document matches yet.")
    if not paths.neutral_meta.is_file():
        sys.exit("The bank has no neutral text yet.")
    ids = draw["unique_ids"]
    qa_dir = paths.persons(draw["qa_set"])
    now = {u: lc.sha256_file(qa_dir / f"{u}.jsonl") for u in ids}
    changed = [u for u in ids if now[u] != draw["qa_sha256"][u]]
    if changed:
        sys.exit(f"{len(changed)} people's QA files changed since this draw was made. Refusing.")
    if lc.sha256_file(paths.panorama) != PAN_SHA256:
        sys.exit(f"{paths.panorama} is not the pinned PANORAMA file.")
    out.mkdir(parents=True, exist_ok=True)

    def qa_lines():
        for u in ids:
            for line in (qa_dir / f"{u}.jsonl").read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                yield {"unique_id": u, **rec}

    n_qa, qa_sha = write_stream(out / "qa.jsonl", qa_lines())

    flds = fields()
    m = pq.read_table(paths.matches).to_pandas().set_index("Unique ID")
    pan = pq.read_table(paths.panorama, columns=["id", "content-type", "text"]).to_pandas()

    def doc_lines():
        for u in ids:
            row = m.loc[u]
            matched: dict[int, list[str]] = {}
            for f in flds:
                for i in row[f"{f}_rows"]:
                    matched.setdefault(int(i), []).append(f)
            for i in row["Rows"]:
                i = int(i)
                if pan.at[i, "id"] != u:
                    sys.exit(f"Document {i} belongs to {pan.at[i, 'id']}, not {u}. Index drift.")
                yield {
                    "unique_id": u,
                    "doc_index": i,
                    "content_type": pan.at[i, "content-type"],
                    "matched_fields": matched.get(i, []),
                    "text": pan.at[i, "text"],
                }

    n_docs, docs_sha = write_stream(out / "documents.jsonl", doc_lines())
    neutral = json.loads(paths.neutral_meta.read_text())
    manifest = {
        "draw": draw["name"],
        "cohort_sha256": draw["cohort_sha256"],
        "qa_set": draw["qa_set"],
        "people": len(ids),
        "qa.jsonl": {"lines": n_qa, "sha256": qa_sha},
        "documents.jsonl": {"lines": n_docs, "sha256": docs_sha},
        "neutral": {
            "path": str(paths.neutral_dir),
            "sequences": neutral["sequences"],
            "seq_len": neutral["seq_len"],
            "tokenizer": neutral["tokenizer"],
            "note": "Not copied. Every draw uses the same neutral blocks.",
        },
        "exported": lc.now_utc(),
    }
    lc.write_atomic(out / "draw.json", json.dumps(draw, indent=1).encode())
    lc.write_atomic(out / "manifest.json", json.dumps(manifest, indent=1).encode())
    print(f"exported {len(ids)} people: {n_qa:,} QA pairs, {n_docs:,} documents -> {out}")
    print(f"neutral text: {paths.neutral_dir} ({neutral['sequences']:,} x {neutral['seq_len']} tokens)")


def cmd_prebuilt(args) -> None:
    paths = Paths(args.bank)
    note = ""
    if paths.preset.is_file():
        note = json.loads(paths.preset.read_text()).get("packed_mix_qa", "")
    print(f"Packed seed-42 mix: {PACKED_SEED42}")
    if note:
        print(f"Built from QA set: {note}")
    print("To point the authors' trainer at it: uv run --script lacuna_draw.py link seed42")
    print(f"\nCleaned 1,200 (broken people swapped out): {COMPLETE48}")
    print("  mix, experiment_metadata and instruction_data; see its README.md")
    print("To point the authors' trainer at it: uv run --script lacuna_draw.py link complete48")


def cmd_link(args) -> None:
    """Symlink a shared dataset into the authors' default layout (~/data/full_subset)."""
    dest = Path(os.path.expanduser(args.dest))
    want = LINKABLE[args.dataset]
    for target in want.values():
        if not Path(target).exists():
            sys.exit(f"{target} is not there. Is /mnt/ssd-1 mounted?")
    names = ("preprocessed_mask", "experiment_metadata", "instruction_data")
    for name in names:
        p = dest / name
        if p.exists() and not p.is_symlink():
            sys.exit(f"{p} is a real folder, not a link. Move it away first; nothing was changed.")
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        p = dest / name
        if name in want:
            if p.is_symlink():
                p.unlink()
            p.symlink_to(want[name])
            print(f"{p} -> {want[name]}")
        elif p.is_symlink() and str(os.readlink(p)).startswith(COMPLETE48):
            p.unlink()
            print(f"{p}: removed (it pointed at the cleaned 1,200, which doesn't match {args.dataset})")
    if args.dataset == "seed42":
        print("experiment_metadata and instruction_data for seed 42 come from your own run of the authors' pipeline.")


def cmd_status(args) -> None:
    paths = Paths(args.bank)
    state = lc.Bank(args.bank).state()
    print(f"QA walk:  {state['next_row']}/{state['table']['people']} people ({lc.WALK})")
    print(f"preset:   {'seed42' if paths.preset.is_file() else 'none'}")
    print(f"matches:  {'yes' if paths.matches.is_file() else 'not yet'}")
    print(f"neutral:  {'yes' if paths.neutral_meta.is_file() else 'not yet'}")
    print(f"packed:   {PACKED_SEED42}")


def cmd_admin_preset(args) -> None:
    paths = Paths(args.bank)
    people = lc.load_people(lc.Bank(args.bank).source)
    idx = [int(i) for i in json.loads(Path(args.indices).read_text())]
    if len(idx) != 1200 or len(set(idx)) != 1200:
        sys.exit("Expected 1,200 distinct row indices.")
    if not np.array_equal(np.array(idx), draw_indices(len(people), 1200, 42)):
        sys.exit("These indices are not the seed-42 draw of 1,200 from 9,665.")
    ids = [people.at[i, "Unique ID"] for i in idx]
    preset = {
        "name": "seed42",
        "unique_ids": ids,
        "row_indices": idx,
        "rng": "numpy.random.RandomState(42).choice(9665, 1200, replace=False), same as the authors' replicate()",
        "cohort_sha256": cohort_sha(ids),
        "packed_mix": PACKED_SEED42,
        "packed_mix_qa": lc.WALK,
        "created": lc.now_utc(),
    }
    lc.make_dirs(paths.preset.parent)
    lc.write_atomic(paths.preset, json.dumps(preset, indent=1).encode())
    print(f"seed-42 preset: {len(ids)} people -> {paths.preset}")


def recompute_matches(people: pd.DataFrame, pan: pd.DataFrame, flds: list[str]):
    """The authors' info_match rule: a document matches a field if the person's value,
    lowercased, is a substring of the lowercased text. Documents in PANORAMA order."""
    pos = {u: i for i, u in enumerate(people["Unique ID"])}
    vals = [[str(people.at[i, f]).lower() for f in flds] for i in range(len(people))]
    rows = [[] for _ in range(len(people))]
    frows = [[[] for _ in range(len(people))] for _ in flds]
    for i, (uid, text) in enumerate(zip(pan["id"], pan["text"])):
        t = text.lower()
        p = pos[uid]
        rows[p].append(i)
        v = vals[p]
        for j in range(len(flds)):
            if v[j] in t:
                frows[j][p].append(i)
    return rows, frows


def cmd_admin_match(args) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    paths = Paths(args.bank)
    src = Path(args.panorama)
    if lc.sha256_file(src) != PAN_SHA256:
        sys.exit(f"{src} is not {PAN_REPO}@{PAN_REVISION}.")
    people = lc.load_people(lc.Bank(args.bank).source)
    flds = fields()
    pan = pd.read_parquet(src, columns=["id", "text"])
    if len(pan) != PAN_DOCS:
        sys.exit(f"Expected {PAN_DOCS} PANORAMA documents, got {len(pan)}.")
    print("recomputing matches with the authors' rule...", flush=True)
    rows, frows = recompute_matches(people, pan, flds)

    with pa.memory_map(str(args.plus_rows)) as fh:
        built = pa.ipc.open_stream(fh).read_all()
    if built.column("Unique ID").to_pylist() != people["Unique ID"].tolist():
        sys.exit("Unique ID order in the built table does not match the pinned table.")
    if built.column("Rows").to_pylist() != rows:
        sys.exit("Rows differ from the iris build.")
    for j, f in enumerate(flds):
        if built.column(f"{f}_rows").to_pylist() != frows[j]:
            sys.exit(f"{f}_rows differ from the iris build.")
    print("recomputed matches equal the iris build for all 26 fields", flush=True)

    lc.make_dirs(paths.match_dir)
    lc.make_dirs(paths.panorama.parent)
    if not paths.panorama.exists():
        tmp = paths.panorama.with_name(f".{paths.panorama.name}.tmp")
        shutil.copyfile(src, tmp)
        os.chmod(tmp, 0o644)
        os.replace(tmp, paths.panorama)
    cols = {"Unique ID": people["Unique ID"].tolist(), "Rows": rows}
    for j, f in enumerate(flds):
        cols[f"{f}_rows"] = frows[j]
    tmp = paths.matches.with_name(f".{paths.matches.name}.tmp")
    pq.write_table(pa.table(cols), tmp)
    os.chmod(tmp, 0o644)
    os.replace(tmp, paths.matches)
    meta = {
        "rule": f"McGill-NLP/LACUNA@{lc.AUTHORS_COMMIT} info_match: value.lower() in text.lower()",
        "panorama": {"repo": PAN_REPO, "revision": PAN_REVISION, "sha256": PAN_SHA256, "documents": PAN_DOCS},
        "plus": {"repo": lc.PLUS_REPO, "revision": lc.PLUS_REVISION, "sha256": lc.PLUS_SHA256},
        "fields": flds,
        "checked_against": str(args.plus_rows),
        "known_issues": "ISSUES.md #2 (N/A matches), #3 (city inside longer words). Kept to match the authors.",
        "created": lc.now_utc(),
    }
    lc.write_atomic(paths.match_meta, json.dumps(meta, indent=1).encode())
    print(f"matches for {len(people)} people -> {paths.matches}")


def cmd_admin_neutral(args) -> None:
    paths = Paths(args.bank)
    src = Path(args.src)
    files = sorted(src.glob("*.jsonl"))
    if not files:
        sys.exit(f"No .jsonl files in {src}.")
    lc.make_dirs(paths.neutral_dir)
    listing = []
    total = 0
    for f in files:
        dst = paths.neutral_dir / f.name
        tmp = dst.with_name(f".{dst.name}.tmp")
        h = hashlib.sha256()
        lines = 0
        with open(f, "rb") as fin, open(tmp, "wb") as fout:
            for chunk in iter(lambda: fin.read(1 << 24), b""):
                h.update(chunk)
                lines += chunk.count(b"\n")
                fout.write(chunk)
        with open(f, "rb") as fin:
            first = json.loads(fin.readline())
        if len(first["input_ids"]) != 4096:
            sys.exit(f"{f.name}: first sequence is {len(first['input_ids'])} tokens, not 4,096.")
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
        listing.append({"file": f.name, "sequences": lines, "bytes": f.stat().st_size, "sha256": h.hexdigest()})
        total += lines
        print(f"{f.name}: {lines:,} sequences", flush=True)
    if total != NEUTRAL_SEQUENCES:
        sys.exit(f"Expected {NEUTRAL_SEQUENCES:,} neutral sequences, got {total:,}.")
    meta = {
        "sequences": total,
        "seq_len": 4096,
        "tokenizer": "dolma2 (OLMo-2)",
        "source": NEUTRAL_URL,
        "note": "The NPY cut into 4,096-token blocks; the short tail was dropped. Same blocks as the packed seed-42 mix.",
        "files": listing,
        "created": lc.now_utc(),
    }
    lc.write_atomic(paths.neutral_meta, json.dumps(meta, indent=1).encode())
    print(f"neutral: {total:,} sequences -> {paths.neutral_dir}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bank", type=Path, default=Path(os.environ.get("LACUNA_BANK", lc.DEFAULT_BANK)))
    sub = p.add_subparsers(dest="cmd", required=True)

    def with_draw_opts(s):
        s.add_argument("--out", default="lacuna-draws", help="where to save the draw file")
        s.add_argument("--share", action="store_true", help="also record the draw in the shared registry")
        s.add_argument("--note", help="a line saved with the draw, e.g. what it is for")
        return s

    with_draw_opts(sub.add_parser("seed42"))
    s = with_draw_opts(sub.add_parser("random"))
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--pool-rows", type=int, help="reproduce a draw made when the walk had K people")
    s = with_draw_opts(sub.add_parser("ids"))
    s.add_argument("file", help="JSON list or one Unique ID per line")
    s = sub.add_parser("export")
    s.add_argument("draw")
    s.add_argument("--out", required=True)
    sub.add_parser("prebuilt")
    s = sub.add_parser("link", help="symlink a shared dataset into ~/data/full_subset")
    s.add_argument("dataset", choices=sorted(LINKABLE))
    s.add_argument("--dest", default="~/data/full_subset")
    sub.add_parser("status")
    sub.add_parser("registry")
    sub.add_parser("admin-registry")
    s = sub.add_parser("admin-preset")
    s.add_argument("--indices", required=True)
    s = sub.add_parser("admin-match")
    s.add_argument("--plus-rows", required=True)
    s.add_argument("--panorama", required=True)
    s = sub.add_parser("admin-neutral")
    s.add_argument("--src", required=True)
    args = p.parse_args(argv)
    {
        "seed42": cmd_seed42,
        "random": cmd_random,
        "ids": cmd_ids,
        "export": cmd_export,
        "prebuilt": cmd_prebuilt,
        "link": cmd_link,
        "status": cmd_status,
        "registry": cmd_registry,
        "admin-registry": cmd_admin_registry,
        "admin-preset": cmd_admin_preset,
        "admin-match": cmd_admin_match,
        "admin-neutral": cmd_admin_neutral,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
