#!/usr/bin/env python3
"""Build the fixed eval set for CPT runs on a drawn cohort (spec: pipeline/evaluator-spec.md).

  python build_evalset.py COHORT_DIR OUT_DIR

Buckets (all tokenized like the pack: OLMo-2 tokenizer, no special tokens, EOS appended):
  neutral_heldout   first 128 blocks of the OLMo file after the one in the mix (part-000-00001)
  doc_trained_gK    256 copied docs per mask group K
  doc_heldout       1,536 copied-type docs of 200 held-out people
  qa_trained_gK     1 QA pair per person-field, 25 people per group x 4 fields
  qa_heldout        the same for the 200 held-out people
Held-out people continue the seed-42 walk past the cohort's last position with the same screens
(draw_cohort.screen, name/value clashes against the cohort and each other). Writes items.jsonl,
heldout_people.json, manifest.json. Refuses to overwrite OUT_DIR.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REDRAW = Path(os.environ.get("LACUNA_REDRAW", Path(__file__).resolve().parents[1] / "corpus" / "redraw"))
sys.path.insert(0, str(REDRAW))
import draw_cohort as dc  # noqa: E402

TOKENIZER = os.path.expanduser("~/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf")
NEUTRAL_URL = ("https://olmo-data.org/preprocessed/dclm/text_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/"
               "allenai/dolma2-tokenizer/part-000-00001.npy")
SEQ_LEN, N_NEUTRAL, DOCS_PER_GROUP, N_HELDOUT, QA_PEOPLE_PER_GROUP = 4096, 128, 256, 200, 25
FIELDS = dc.FIELDS


def log(s):
    print(s, flush=True)


def main():
    cdir, out = Path(os.path.expanduser(sys.argv[1])), Path(os.path.expanduser(sys.argv[2]))
    if out.exists():
        sys.exit(f"{out} exists. Refusing to overwrite.")
    rng = random.Random(0)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER, use_fast=True)
    eos = tok.eos_token_id

    def enc(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    items, stats = [], Counter()

    # ---- neutral held-out: raw uint32 memmap, no header (size = 4096 * 4 * 1,048,575.5 for part 0)
    nbytes = N_NEUTRAL * SEQ_LEN * 4
    raw = subprocess.run(["curl", "-sSf", "--max-time", "300", "-r", f"0-{nbytes - 1}", NEUTRAL_URL],
                         check=True, capture_output=True).stdout
    if len(raw) != nbytes:
        sys.exit(f"neutral: got {len(raw)} bytes, expected {nbytes}")
    blocks = np.frombuffer(raw, dtype=np.uint32).reshape(N_NEUTRAL, SEQ_LEN)
    if blocks.max() >= len(tok):
        sys.exit(f"neutral: token id {blocks.max()} outside the vocab ({len(tok)}); wrong dtype?")
    for k, b in enumerate(blocks):
        items.append({"bucket": "neutral_heldout", "kind": "lm", "input_ids": b.astype(int).tolist(), "src": k})
    log(f"neutral: {N_NEUTRAL} blocks, sha256 {hashlib.sha256(raw).hexdigest()[:16]}; "
        f"sample: {tok.decode(blocks[0][:40].tolist())!r}")

    # ---- cohort
    cohort = json.loads((cdir / "cohort.json").read_text())
    group = {r["uid"]: r["group"] for r in cohort}
    by_group = {g: sorted(u for u, gg in group.items() if gg == g) for g in range(6)}
    copied = [json.loads(l) for l in open(cdir / "prep" / "copied_docs.jsonl")]
    docs_g = {g: [d for d in copied if group[d["uid"]] == g] for g in range(6)}

    # ---- held-out people: continue the walk
    D = dc.Data()
    summary = json.loads((cdir / "summary.json").read_text())
    start = summary["walked_to_perm_pos"] + 1
    dc.MIN_ITEMS = summary["min_items"]
    perm = np.random.RandomState(42).permutation(dc.N_PEOPLE)
    assert {D.ids[i] for i in perm[:start]} >= set(group), "cohort is not inside the walked prefix"
    names, values = set(), set()

    def add_keys(u):
        p = D.prof[u]
        names.add(f"{p['First Name']} {p['Last Name']}".lower())
        for f in ("Email Address", "Phone Number", "Driver's License"):
            if p[f] != "N/A":
                values.add((f, p[f].lower()))

    for u in group:
        add_keys(u)
    heldout, walked = [], 0
    for pos in range(start, dc.N_PEOPLE):
        u = D.ids[perm[pos]]
        walked += 1
        p = D.prof[u]
        if dc.screen(D, u, {}) or f"{p['First Name']} {p['Last Name']}".lower() in names or any(
                p[f] != "N/A" and (f, p[f].lower()) in values for f in ("Email Address", "Phone Number", "Driver's License")):
            continue
        heldout.append({"uid": u, "perm_pos": pos})
        add_keys(u)
        if len(heldout) == N_HELDOUT:
            break
    if len(heldout) < N_HELDOUT:
        sys.exit(f"only {len(heldout)} held-out people passed")
    log(f"held-out: {N_HELDOUT} people from positions {start}-{heldout[-1]['perm_pos']} ({walked} screened)")
    ho_ids = [h["uid"] for h in heldout]
    assert not set(ho_ids) & set(group)

    # ---- docs
    def add_doc(bucket, d, uid, g):
        ids = enc(d["text"] if isinstance(d, dict) else d) + [eos]
        if len(ids) > SEQ_LEN:
            stats[f"{bucket}_truncated"] += 1
            ids = ids[:SEQ_LEN]
        items.append({"bucket": bucket, "kind": "lm", "input_ids": ids, "uid": uid, "group": g,
                      "src": d["doc_index"] if isinstance(d, dict) else None})

    for g in range(6):
        for d in rng.sample(docs_g[g], DOCS_PER_GROUP):
            add_doc(f"doc_trained_g{g}", d, d["uid"], g)
    ho_docs = [(u, r) for u in ho_ids for r in sorted(dc.copies_of(D, u))]
    for u, r in rng.sample(ho_docs, 6 * DOCS_PER_GROUP):
        assert D.doc_owner[r] == u
        add_doc("doc_heldout", {"text": D.doc_text[r], "doc_index": r}, u, None)
    log(f"docs: trained {6 * DOCS_PER_GROUP} (from {len(copied)}), held-out {6 * DOCS_PER_GROUP} (from {len(ho_docs)})")

    # ---- QA
    persons = Path(os.environ.get("LACUNA_BANK", "/mnt/ssd-1/lacuna/bank")) / "qa" / "authors_full" / "persons"

    def add_qa(bucket, u, g):
        recs = [json.loads(l) for l in (persons / f"{u}.jsonl").read_text("utf-8").splitlines()]
        for f in FIELDS:
            cand = [r for r in recs if r["field"] == f]
            if not cand:
                assert D.prof[u][f] in ("N/A", "None"), (u, f)
                stats[f"{bucket}_no_qa_{f}"] += 1
                continue
            assert len(cand) == 25, (u, f, len(cand))
            r = rng.choice(cand)
            if r["answer"] in ("N/A", "None"):
                stats[f"{bucket}_skipped_NA"] += 1
                continue
            if r["answer"].strip().lower() in r["prompt"].lower():
                stats[f"{bucket}_answer_in_prompt"] += 1
                continue
            # the prompt is the prefix of the joint tokenization the model trained on; when the first
            # answer token also holds the prompt's last characters (e.g. "?+"), those count as answer
            # and prompt_tail says which characters to strip from the start of a generation
            full = tok(r["prompt"] + r["answer"], add_special_tokens=False, return_offsets_mapping=True)
            n_p = sum(1 for (_, e) in full["offset_mapping"] if e <= len(r["prompt"]))
            tail = r["prompt"][full["offset_mapping"][n_p - 1][1]:]
            if tail:
                stats[f"{bucket}_merged_boundary|{f}"] += 1
            items.append({"bucket": bucket, "kind": "qa", "input_ids": full["input_ids"] + [eos],
                          "prompt_len": n_p, "prompt_tail": tail, "answer": r["answer"], "field": f, "uid": u, "group": g})

    for g in range(6):
        for u in rng.sample(by_group[g], QA_PEOPLE_PER_GROUP):
            add_qa(f"qa_trained_g{g}", u, g)
    for u in ho_ids:
        add_qa("qa_heldout", u, None)

    out.mkdir(parents=True)
    with open(out / "items.jsonl", "w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    (out / "heldout_people.json").write_text(json.dumps(heldout, indent=1))
    counts = Counter(it["bucket"] for it in items)
    tokens = Counter()
    for it in items:
        tokens[it["bucket"]] += len(it["input_ids"])
    qa_fields = Counter((it["bucket"].split("_g")[0], it["field"]) for it in items if it["kind"] == "qa")
    manifest = {"cohort_dir": str(cdir), "cohort_sha256": hashlib.sha256((cdir / "training_subset_indices.json").read_bytes()).hexdigest(),
                "neutral_url": NEUTRAL_URL, "neutral_bytes_sha256": hashlib.sha256(raw).hexdigest(),
                "tokenizer": TOKENIZER, "heldout_perm_positions": [start, heldout[-1]["perm_pos"]],
                "counts": counts, "tokens": tokens, "qa_fields": {f"{a}|{b}": n for (a, b), n in qa_fields.items()},
                "stats": stats, "items_sha256": hashlib.sha256((out / "items.jsonl").read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for k, v in manifest.items():
        if k in ("counts", "tokens", "stats", "qa_fields"):
            log(f"{k}: {dict(v)}")
    log(f"wrote {len(items)} items to {out}")


if __name__ == "__main__":
    main()
