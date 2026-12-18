"""Shared pieces for the 1B rerun (attribution/results_1b). One place for models, units, prompts and the answer loss.

Runs: run6 (Neuron), runB (Layer-2), runC (Layer-3), hybrid (Hybrid) from the mentor's repo, untuned `full/` checkpoints;
`toy` is the run 6 toy on this laptop, used only to test code.

Prompt format: "Q: {question}\\nA:" then " {answer}", loss on the answer tokens. No leading <eot> by default, because that
is how the extraction files were produced (lacuna-masked-pretraining/eval/format_extract.py: default special tokens,
which for this tokenizer adds none) and "known" facts are defined from them. `bos=True` prepends <eot>.
"""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
RES = Path(os.environ.get("LAB1B_RESULTS", ROOT / "attribution" / "results_1b"))
DATA = Path(os.environ.get("LAB1B_DATA", RES / "00_data" / "out"))
UNITS = Path(os.environ.get("LAB1B_UNITS", RES / "01_units" / "out"))
REPO = "MrGonao/lacuna-olmo2-1b-masked"
COMMIT = "a670a79b052d033d87d2d26be8230b14cca7e51e"
BASE = "allenai/OLMo-2-0425-1B"
BASE_REV = "stage1-step1907359-tokens4001B"
NAMES = {"run6": "Neuron", "runB": "Layer-2", "runC": "Layer-3", "hybrid": "Hybrid", "toy": "toy (run 6 toy)", "toyC": "toy (run C toy)"}
TRAINED = {"run6": [0, 1, 2, 3, 4, 5], "runB": [0, 3, 5], "runC": [0, 3, 5], "hybrid": [0, 3, 5], "toy": [0, 1, 2, 3, 4, 5], "toyC": [0, 3, 5]}
FIELDS = ["Birth City", "Driver's License", "Email Address", "Phone Number"]
EOT = 100257
PAD = 100277
TOY_MODEL = ROOT / "toy-model" / "models" / "small_tf_w512_c50_p5_neuron_lr1.5e-3_shared1.5e-4"
TOY_BASE = ROOT / "toy-model" / "models" / "small_tf_base_w512_lr4e-3"
TOYS = {"toy": TOY_MODEL, "toyC": ROOT / "toy-model" / "models" / "small_tf_w512_c50_mlp_lr1.5e-3_shared1.5e-4"}   # toyC: layer masks as Layer-3
TOY_PACK = {"toy": "pack_c50_p5", "toyC": "pack_c50"}
WEB = 6          # unit class: neuron of a masked layer that belongs to no group (Hybrid's web-only half)
NONE = -1        # unit class: neuron in no group's mask and not in a masked layer


def device():
    """cuda if there is one, else cpu. LAB1B_DEVICE overrides (mps on the laptop, only after 34_selection_resets' check K6)."""
    return os.environ.get("LAB1B_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


def load_tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)


def load_model(run, which="full", dtype=torch.float32, dev=None):
    """which: 'full' (the trained, untuned checkpoint) or 'base' (what training started from)."""
    from transformers import AutoModelForCausalLM
    if run in TOYS:
        m = AutoModelForCausalLM.from_pretrained(TOYS[run] if which == "full" else TOY_BASE, dtype=dtype)
    elif which == "base":
        m = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REV, dtype=dtype)
    else:
        m = AutoModelForCausalLM.from_pretrained(REPO, subfolder=f"{run}/full", revision=COMMIT, dtype=dtype, token=os.environ.get("HF_TOKEN"))
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(dev or device()).eval()


def load_units(run):
    """cls [layers, ff] int8: group id 0-5 for a neuron in that group's mask, WEB for a neuron of a masked layer that is in no
    group's mask, NONE otherwise."""
    if run == "toy":
        o = np.load(TOY_MODEL / "neuron_owner.npy")
        o = np.where(o < 0, WEB, o)                           # unmasked neurons of the masked layers 0-13
        return np.concatenate([o, NONE * np.ones((2, o.shape[1]), o.dtype)]).astype(np.int8)
    if run == "toyC":                                         # groups 0, 3, 5 on layers 5/8/11, 6/9/12, 7/10/13, as units_runC
        o = NONE * np.ones((16, 2048), np.int8)
        for g, ls in ((0, (5, 8, 11)), (3, (6, 9, 12)), (5, (7, 10, 13))):
            o[list(ls)] = g
        return o
    return np.load(UNITS / f"units_{run}.npz")["cls"]


def load_jsonl(path):
    return [json.loads(l) for l in open(path)]


def load_set(name, run=None):
    """q_all / q_eval / q_shuf from 00_data; for run == 'toy' the fixtures written by toy_fixture.py."""
    d = (RES / "_toy_test" / ("data" if run == "toy" else "data_toyC")) if run in TOYS else DATA
    rows = load_jsonl(d / f"{name}.jsonl")
    if rows and "name" not in rows[0]:
        names = {p["id"]: p["name"] for p in json.load(open(DATA / "people.json"))}
        for r in rows:
            r["name"] = names[r["id"]]
    return rows


def encode(tok, question, answer, bos=False):
    """ids of 'Q: {q}\\nA: {a}' and the number of prompt tokens. None if the answer doesn't tokenize as a clean suffix."""
    p = tok(f"Q: {question}\nA:", add_special_tokens=False).input_ids
    f = tok(f"Q: {question}\nA: {str(answer).strip()}", add_special_tokens=False).input_ids
    if f[:len(p)] != p or len(f) == len(p):
        return None
    if bos:
        p, f = [EOT] + p, [EOT] + f
    return f, len(p)


def name_span(tok, question, name, bos=False):
    """positions of the name's tokens: questions start with the name."""
    n = len(tok(f"Q: {name}", add_special_tokens=False).input_ids) - 2
    s = 2 + int(bos)
    return list(range(s, s + n))


def batchify(items, dev):
    """items: dicts with ids, n_prompt. Right padding. Returns ids, attention mask, answer-target mask over positions whose
    NEXT token is an answer token (so logits[ans] predict answer tokens)."""
    L = max(len(it["ids"]) for it in items)
    ids = torch.full((len(items), L), PAD, dtype=torch.long)
    att = torch.zeros((len(items), L), dtype=torch.long)
    ans = torch.zeros((len(items), L), dtype=torch.bool)
    for i, it in enumerate(items):
        n = len(it["ids"])
        ids[i, :n] = torch.tensor(it["ids"])
        att[i, :n] = 1
        ans[i, it["n_prompt"] - 1:n - 1] = True
        if it.get("tok_keep") is not None:                  # scored tokens only
            keep = torch.tensor(it["tok_keep"], dtype=torch.bool)
            ans[i, it["n_prompt"] - 1:n - 1] = keep
    return ids.to(dev), att.to(dev), ans.to(dev)


def answer_stats(logits, ids, ans):
    """per item: mean negative log-probability of the answer tokens (nats) and share of them predicted (argmax)."""
    a = ans[:, :-1]
    tgt = ids[:, 1:][a]                                       # only the answer positions go through the softmax
    lp = torch.log_softmax(logits[:, :-1][a].float(), -1)
    row = a.nonzero()[:, 0]
    n = a.sum(1).clamp(min=1)
    z = torch.zeros(len(ids), device=logits.device)
    t = z.index_add(0, row, lp.gather(-1, tgt[:, None])[:, 0])
    hit = z.index_add(0, row, (lp.argmax(-1) == tgt).float())
    return -t / n, hit / n, a.sum(1)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        f = Path(__file__).parent / ".commit"
        return f.read_text().strip() if f.exists() else "unknown"


def write_config(out_dir, name="config.json", **kw):
    """what every run records: models, code, prompt-set hashes, numerics, time."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(repo=REPO, repo_commit=COMMIT, base=BASE, base_revision=BASE_REV, script_commit=git_commit(),
               torch=torch.__version__, device=device(), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               tf32=bool(torch.backends.cuda.matmul.allow_tf32), started=time.strftime("%Y-%m-%d %H:%M:%S %Z"), **kw)
    json.dump(cfg, open(out_dir / name, "w"), indent=1, default=str)
    return cfg


def prep_items(tok, rows, bos=False, tokmask=None):
    """rows of a prompt set -> items with ids, n_prompt, and the row's fields. Rows whose answer doesn't tokenize as a suffix
    are dropped and counted."""
    items, dropped = [], 0
    for r in rows:
        e = encode(tok, r["question"], r["answer"], bos)
        if e is None:
            dropped += 1
            continue
        it = dict(r, ids=e[0], n_prompt=e[1])
        if tokmask is not None:
            n_ans = len(e[0]) - e[1]
            keep = [bool(tokmask.get((r["field"], j), True)) for j in range(n_ans)]
            if not any(keep):
                dropped += 1
                continue
            it["tok_keep"] = keep
        items.append(it)
    return items, dropped
