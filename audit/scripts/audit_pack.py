"""Independent check of the packed seed-42 training mix, token by token. Read-only.

1. The training copy (~/data/full_subset/preprocessed_mask) and the shared copy on /mnt/ssd-1 are
   byte-identical (sha256 of every file).
2. Recompute from scratch what the mix should hold: cohort, mask groups, per-document copy counts
   (authors' data_replication rules), and every QA pair x50. Tokenize each item (+ EOS).
3. Read every PII row, rebuild each group's token stream, split it at EOS, and count every item.
   Compare against the expected counts per group: nothing missing, nothing extra, nothing in the
   wrong group. Also checks padding, labels == input_ids, and that the neutral rows equal the bank.

Written without reusing rebuild_seed42.py, so it can catch that script's mistakes.

Usage (maria-1): python audit_pack.py OUT.json
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

from common import BANK, COPIED_FIELDS, DOCS, MATCHES, load_plus, seed42_positions

OUT = sys.argv[1] if len(sys.argv) > 1 else "audit_pack.json"
TRAIN_COPY = Path(os.path.expanduser("~/data/full_subset/preprocessed_mask"))
SHARED_COPY = Path("/mnt/ssd-1/lacuna/full_subset_seed42_1200/preprocessed_mask")
NEUTRAL = Path(BANK) / "neutral" / "olmo_data"
QA = Path(BANK) / "qa" / "authors_full" / "persons"
TOK = glob.glob("/home/iris/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/*")[0]
SEQ = 4096
R: dict = {}
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def h(arr: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(arr, dtype=np.int32).tobytes(), digest_size=16).digest()


def sha_file(p: str) -> tuple[str, str, int]:
    s = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            s.update(b)
    return os.path.basename(p), s.hexdigest(), os.path.getsize(p)


# ---------------------------------------------------------------- 1. copies identical
names_a = sorted(os.listdir(TRAIN_COPY))
names_b = sorted(os.listdir(SHARED_COPY))
say(f"files: training copy {len(names_a)}, shared copy {len(names_b)}; only in training {sorted(set(names_a) - set(names_b))}, only in shared {sorted(set(names_b) - set(names_a))}")
common_names = sorted(set(names_a) & set(names_b))
with Pool(48) as pool:
    ha = dict((n, (d, s)) for n, d, s in pool.map(sha_file, [str(TRAIN_COPY / n) for n in common_names]))
    hb = dict((n, (d, s)) for n, d, s in pool.map(sha_file, [str(SHARED_COPY / n) for n in common_names]))
diff = [n for n in common_names if ha[n] != hb[n]]
say(f"files that differ between the two copies: {len(diff)} {diff[:5]}")
R["copies_identical"] = {"only_training": sorted(set(names_a) - set(names_b)), "only_shared": sorted(set(names_b) - set(names_a)), "differ": diff}

# ---------------------------------------------------------------- 2. expected content
plus = load_plus()
ids = plus["Unique ID"].tolist()
pos = seed42_positions()
cohort = [ids[i] for i in pos]
order = sorted(set(cohort))
np.random.RandomState(42).shuffle(order)
group = {u: i % 6 for i, u in enumerate(order)}
m = pd.read_parquet(MATCHES).set_index("Unique ID")
pan = pd.read_parquet(DOCS, columns=["id", "text"])
occ = np.zeros(len(pan), dtype=np.int64)
doc_group = {}
for u in cohort:
    for f in COPIED_FIELDS:
        rows = [int(x) for x in m.at[u, f + "_rows"]]
        if not rows:
            continue
        base, extra = divmod(5000, len(rows))
        for k, r in enumerate(rows):
            occ[r] = max(occ[r], base + (1 if k < extra else 0))
            assert pan.at[r, "id"] == u
            doc_group[r] = group[u]
copied = np.flatnonzero(occ)
say(f"expected: {len(copied):,} documents, {int(occ.sum()):,} document copies")

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(TOK, use_fast=True)
EOS = tok.eos_token_id
PAD = tok.pad_token_id
exp = [Counter() for _ in range(6)]
what = {}
doc_texts = [pan.at[int(r), "text"] for r in copied]
doc_tok = tok(doc_texts, add_special_tokens=False)["input_ids"]
eos_inside = 0
for r, t in zip(copied, doc_tok):
    eos_inside += t.count(EOS)
    k = h(np.array(t))
    exp[doc_group[int(r)]][k] += int(occ[r])
    what[k] = ("doc", int(r))
qa_texts, qa_who = [], []
for u in cohort:
    for i, line in enumerate((QA / f"{u}.jsonl").read_text().splitlines()):
        rec = json.loads(line)
        qa_texts.append(rec["prompt"] + rec["answer"])
        qa_who.append((u, i))
qa_tok = tok(qa_texts, add_special_tokens=False)["input_ids"]
for (u, i), t in zip(qa_who, qa_tok):
    eos_inside += t.count(EOS)
    k = h(np.array(t))
    exp[group[u]][k] += 50
    what.setdefault(k, ("qa", u, i))
n_items = sum(sum(c.values()) for c in exp)
exp_tokens = sum((len(t) + 1) * int(occ[r]) for r, t in zip(copied, doc_tok)) + sum((len(t) + 1) * 50 for t in qa_tok)
say(f"expected: {len(qa_texts):,} QA pairs; {n_items:,} items; {exp_tokens:,} tokens incl. EOS; EOS tokens inside texts: {eos_inside}")
R["expected"] = {"documents": int(len(copied)), "doc_copies": int(occ.sum()), "qa_pairs": len(qa_texts), "items": n_items,
                 "tokens": exp_tokens, "eos_inside_texts": eos_inside}
long_docs = sum(len(t) + 1 > SEQ for t in doc_tok)
say(f"documents longer than one 4,096-token row: {long_docs}")

# ---------------------------------------------------------------- 3. actual content
state = json.loads((TRAIN_COPY / "state.json").read_text())
streams = [[] for _ in range(6)]
neutral_hashes = []
bad_len = bad_lab = 0
names_seq = []
for n, entry in enumerate(state["_data_files"]):
    with pa.memory_map(str(TRAIN_COPY / entry["filename"]), "r") as src:
        tbl = ipc.open_stream(src).read_all()
    g = tbl.column("dataset_name").to_numpy()
    ids_c = tbl.column("input_ids").combine_chunks()
    lab_c = tbl.column("labels").combine_chunks()
    if not ids_c.equals(lab_c):
        bad_lab += 1
    lens = np.diff(ids_c.offsets.to_numpy())
    bad_len += int((lens != SEQ).sum())
    flat = ids_c.values.to_numpy().reshape(tbl.num_rows, SEQ).astype(np.int32)
    names_seq.append(g)
    for gi in range(6):
        sel = flat[g == gi]
        if len(sel):
            streams[gi].append(sel.reshape(-1))
    for row in flat[g == -1]:
        neutral_hashes.append(h(row))
    if n % 20 == 0:
        say(f"read shard {n + 1}/{len(state['_data_files'])}")
names_all = np.concatenate(names_seq)
say(f"rows {len(names_all):,}: {dict(Counter(names_all.tolist()))}; bad length rows {bad_len}; shards with labels != input_ids {bad_lab}")
first_neutral = int(np.argmax(names_all == -1))
R["rows"] = {"total": int(len(names_all)), "by_name": {str(k): int(v) for k, v in Counter(names_all.tolist()).items()},
             "bad_length": bad_len, "labels_differ_shards": bad_lab,
             "pii_rows_after_first_neutral": int((names_all[first_neutral:] != -1).sum())}

act_tokens = 0
res = {}
for gi in range(6):
    s = np.concatenate(streams[gi])
    streams[gi] = None
    tail = 0
    while tail < len(s) and s[len(s) - 1 - tail] == PAD:
        tail += 1
    body = s[: len(s) - tail]
    pad_inside = int((body == PAD).sum())
    eos_pos = np.flatnonzero(body == EOS)
    ends_clean = len(body) > 0 and body[-1] == EOS
    starts = np.concatenate([[0], eos_pos[:-1] + 1])
    got = Counter()
    for a, b in zip(starts.tolist(), eos_pos.tolist()):
        got[h(body[a:b])] += 1
    act_tokens += len(body)
    missing = {k: v - got.get(k, 0) for k, v in exp[gi].items() if got.get(k, 0) < v}
    extra = {k: got[k] - exp[gi].get(k, 0) for k in got if got[k] > exp[gi].get(k, 0)}
    wrong_group = sum(1 for k in extra if any(k in exp[o] for o in range(6) if o != gi))
    res[gi] = {"rows": int(len(s) // SEQ), "items": int(sum(got.values())), "expected_items": int(sum(exp[gi].values())),
               "missing_kinds": len(missing), "missing_copies": int(sum(missing.values())),
               "extra_kinds": len(extra), "extra_copies": int(sum(extra.values())), "extra_in_other_group": wrong_group,
               "trailing_pad": tail, "pad_inside": pad_inside, "stream_ends_with_eos": bool(ends_clean),
               "examples_missing": [str(what.get(k)) for k in list(missing)[:5]],
               "examples_extra": [str(what.get(k, "unknown")) for k in list(extra)[:5]]}
    say(f"group {gi}: {res[gi]}")
R["groups"] = res
say(f"tokens in PII streams (without trailing pad): {act_tokens:,} vs expected {exp_tokens:,}")
R["pii_tokens_actual"] = act_tokens

# neutral rows vs bank
def neutral_file(p):
    out = []
    with open(p) as fh:
        for line in fh:
            out.append(h(np.array(json.loads(line)["input_ids"], dtype=np.int32)))
    return out


files = sorted(glob.glob(str(NEUTRAL / "data_*.jsonl")))
with Pool(len(files)) as pool:
    bank_h = [x for part in pool.map(neutral_file, files) for x in part]
same_order = bank_h == neutral_hashes
same_set = Counter(bank_h) == Counter(neutral_hashes)
say(f"neutral rows: mix {len(neutral_hashes):,}, bank {len(bank_h):,}; identical in order {same_order}; same multiset {same_set}; distinct rows in mix {len(set(neutral_hashes)):,}")
R["neutral"] = {"mix": len(neutral_hashes), "bank": len(bank_h), "same_order": same_order, "same_multiset": same_set,
                "distinct": len(set(neutral_hashes))}
json.dump(R, open(OUT, "w"), indent=1, default=str)
say("wrote", OUT)
