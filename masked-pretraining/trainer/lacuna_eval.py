"""Evaluator for CPT runs (spec: docs/training-runs/evaluator-spec.md).

evaluate() scores the eval set from build_evalset.py on one rank's shard and returns sums; with
torch.distributed initialized, every rank takes items[rank::world] and the sums are all-reduced.
The same function runs inside training (EvalCallback) and standalone (eval_standalone.py).

Per bucket: summed token loss and token count (lm items: every next token; qa items: answer
tokens only, not the EOS). Per QA bucket and field, from greedy generation of GEN_TOKENS tokens
after the prompt: `hits` (authors' rule, answer.strip().lower() in generation.lower()), `exact`
(generation up to EOS equals the answer), and `tf_argmax` (argmax of the teacher-forced forward
equals the answer token at every answer position; should track `exact` closely).

TrainStats records the loss per mask group / neutral for every optimizer step, and EvalCallback
writes eval_metrics.jsonl and train_metrics.jsonl (rank 0) and weight snapshots.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import TrainerCallback

GEN_TOKENS = 24
TOKEN_BUDGET = 16384  # tokens per forward batch
GEN_BATCH = 64
FIELD_KEY = {"Birth City": "birth_city", "Email Address": "email", "Phone Number": "phone", "Driver's License": "license"}


def load_items(eval_dir: str) -> tuple[list[dict], dict]:
    d = Path(eval_dir)
    items = [json.loads(l) for l in open(d / "items.jsonl")]
    return items, json.loads((d / "manifest.json").read_text())


def tokenizer_path(manifest: dict) -> str:
    """The manifest records the tokenizer as a local snapshot path on the machine that built the eval set;
    the OLMo-2-0425-1B tokenizer on the Hub is byte-identical, so use it when that path doesn't exist."""
    p = manifest.get("tokenizer", "")
    if os.path.isdir(p):
        return p
    from huggingface_hub import snapshot_download
    return snapshot_download("allenai/OLMo-2-0425-1B", revision="stage1-step1907359-tokens4001B", allow_patterns=["*.json"])


def layout(items: list[dict]) -> list[str]:
    """Fixed order of the summed quantities, identical on every rank."""
    keys = []
    for b in sorted({it["bucket"] for it in items}):
        keys += [f"{b}/loss_sum", f"{b}/tokens", f"{b}/n"]
    for b, f in sorted({(it["bucket"], it["field"]) for it in items if it["kind"] == "qa"}):
        keys += [f"{b}/{FIELD_KEY[f]}/{k}" for k in ("hits", "exact", "tf_argmax", "n")]
    return keys


def _dist():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


@torch.no_grad()
def evaluate(model, items: list[dict], tokenizer, device) -> dict:
    rank, world = _dist()
    keys = layout(items)
    idx = {k: i for i, k in enumerate(keys)}
    sums = torch.zeros(len(keys), dtype=torch.float64, device=device)
    mine = items[rank::world]
    eos = tokenizer.eos_token_id
    was_training = model.training
    model.eval()
    t0 = time.time()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # teacher-forced losses, batched by length
            order = sorted(range(len(mine)), key=lambda i: len(mine[i]["input_ids"]))
            batch: list[dict] = []

            def flush(batch):
                L = max(len(it["input_ids"]) for it in batch)
                ids = torch.full((len(batch), L), eos, dtype=torch.long)
                att = torch.zeros((len(batch), L), dtype=torch.long)
                for r, it in enumerate(batch):
                    ids[r, :len(it["input_ids"])] = torch.tensor(it["input_ids"])
                    att[r, :len(it["input_ids"])] = 1
                ids, att = ids.to(device), att.to(device)
                logits = model(input_ids=ids, attention_mask=att).logits
                for r, it in enumerate(batch):
                    n = len(it["input_ids"])
                    lo = it["prompt_len"] if it["kind"] == "qa" else 1
                    hi = n - 1 if it["kind"] == "qa" else n  # qa: answer tokens, not the EOS
                    tgt = ids[r, lo:hi]
                    lg = logits[r, lo - 1:hi - 1].float()
                    ce = F.cross_entropy(lg, tgt, reduction="sum")
                    b = it["bucket"]
                    sums[idx[f"{b}/loss_sum"]] += ce.double()
                    sums[idx[f"{b}/tokens"]] += hi - lo
                    sums[idx[f"{b}/n"]] += 1
                    if it["kind"] == "qa":
                        f = FIELD_KEY[it["field"]]
                        sums[idx[f"{b}/{f}/tf_argmax"]] += float(bool((lg.argmax(-1) == tgt).all()))
                del logits

            for i in order:
                it = mine[i]
                if batch and (len(batch) + 1) * max(len(it["input_ids"]), max(len(x["input_ids"]) for x in batch)) > TOKEN_BUDGET:
                    flush(batch)
                    batch = []
                batch.append(it)
            if batch:
                flush(batch)

            # greedy generation after the prompt, left-padded
            qa = [it for it in mine if it["kind"] == "qa"]
            for s in range(0, len(qa), GEN_BATCH):
                chunk = qa[s:s + GEN_BATCH]
                P = max(it["prompt_len"] for it in chunk)
                ids = torch.full((len(chunk), P), eos, dtype=torch.long)
                att = torch.zeros((len(chunk), P), dtype=torch.long)
                for r, it in enumerate(chunk):
                    p = it["input_ids"][:it["prompt_len"]]
                    ids[r, P - len(p):] = torch.tensor(p)
                    att[r, P - len(p):] = 1
                out = model.generate(input_ids=ids.to(device), attention_mask=att.to(device), max_new_tokens=GEN_TOKENS,
                                     do_sample=False, pad_token_id=eos, eos_token_id=eos, use_cache=True)
                for r, it in enumerate(chunk):
                    gen = out[r, P:].tolist()
                    if eos in gen:
                        gen = gen[:gen.index(eos)]
                    text = tokenizer.decode(gen, skip_special_tokens=True)
                    tail = it.get("prompt_tail", "")
                    if tail and text.startswith(tail):
                        text = text[len(tail):]
                    ans = it["answer"].strip().lower()
                    b, f = it["bucket"], FIELD_KEY[it["field"]]
                    sums[idx[f"{b}/{f}/hits"]] += float(ans in text.lower())
                    sums[idx[f"{b}/{f}/exact"]] += float(text.strip().lower() == ans)
                    sums[idx[f"{b}/{f}/n"]] += 1
    finally:
        if was_training:
            model.train()
    if world > 1:
        dist.all_reduce(sums)
    torch.cuda.empty_cache()
    out = dict(zip(keys, sums.tolist()))
    out["_seconds"] = time.time() - t0
    return out


def summarize(sums: dict) -> dict:
    """Mean losses per bucket and rates per QA bucket/field, plus pooled trained/held-out views."""
    res = {}
    buckets = sorted({k.split("/")[0] for k in sums if not k.startswith("_")})
    for b in buckets:
        if sums.get(f"{b}/tokens"):
            res[f"loss/{b}"] = sums[f"{b}/loss_sum"] / sums[f"{b}/tokens"]
    for kind in ("doc", "qa"):
        tr = [b for b in buckets if b.startswith(f"{kind}_trained_g")]
        if tr:
            res[f"loss/{kind}_trained"] = sum(sums[f"{b}/loss_sum"] for b in tr) / sum(sums[f"{b}/tokens"] for b in tr)
            if f"loss/{kind}_heldout" in res:
                res[f"gap/{kind}"] = res[f"loss/{kind}_heldout"] - res[f"loss/{kind}_trained"]
    for f in FIELD_KEY.values():
        for side, pref in (("trained", "qa_trained_g"), ("heldout", "qa_heldout")):
            bs = [b for b in buckets if b.startswith(pref) and f"{b}/{f}/n" in sums]
            n = sum(sums[f"{b}/{f}/n"] for b in bs)
            if n:
                for k in ("hits", "exact", "tf_argmax"):
                    res[f"extract_{k}/{side}/{f}"] = sum(sums[f"{b}/{f}/{k}"] for b in bs) / n
    return res


class TrainStats:
    """Loss per mask group (0..5) and neutral (6), summed over micro-batches of one optimizer step."""

    def __init__(self, device):
        self.buf = torch.zeros(7, 2, dtype=torch.float64, device=device)

    @torch.no_grad()
    def add(self, logits, labels, dataset_name):
        lg, lb = logits[:, :-1].float(), labels[:, 1:]
        for r in range(lg.shape[0]):
            ce = F.cross_entropy(lg[r], lb[r], ignore_index=-100, reduction="sum")
            g = int(dataset_name[r])
            g = g if 0 <= g < 6 else 6
            self.buf[g, 0] += ce.double()
            self.buf[g, 1] += (lb[r] != -100).sum()

    def pop(self) -> dict:
        if dist.is_initialized():
            dist.all_reduce(self.buf)
        b = self.buf.tolist()
        self.buf.zero_()
        names = [f"g{g}" for g in range(6)] + ["neutral"]
        out = {f"loss_{n}": s / t for n, (s, t) in zip(names, b) if t}
        out |= {f"tokens_{n}": int(t) for n, (_, t) in zip(names, b)}
        pii = [x for x in b[:6]]
        if sum(t for _, t in pii):
            out["loss_pii"] = sum(s for s, _ in pii) / sum(t for _, t in pii)
        return out


def _truncate(path: Path, step: int):
    if not path.exists():
        return
    rows = [l for l in path.read_text().splitlines() if l.strip() and json.loads(l).get("step", 0) <= step]
    path.write_text("".join(r + "\n" for r in rows))


class EvalCallback(TrainerCallback):
    def __init__(self, trainer, eval_dir: str, every: int, snapshot_every: int, out_dir: str):
        from transformers import AutoTokenizer
        self.trainer = trainer
        self.items, self.manifest = load_items(eval_dir)
        self.tok = AutoTokenizer.from_pretrained(tokenizer_path(self.manifest), use_fast=True)
        self.every, self.snap_every = every, snapshot_every
        self.out = Path(out_dir)
        self.eval_path, self.train_path = self.out / "eval_metrics.jsonl", self.out / "train_metrics.jsonl"
        self.last_eval = -1
        self.pending: dict = {}
        self.rank0 = _dist()[0] == 0

    def _model(self, model):
        return model.module if hasattr(model, "module") else model

    def _write(self, path, row):
        if self.rank0:
            with open(path, "a") as fh:
                fh.write(json.dumps(row) + "\n")

    def run_eval(self, state, model):
        m = self._model(model)
        sums = evaluate(m, self.items, self.tok, next(m.parameters()).device)
        res = summarize(sums)
        row = {"step": state.global_step, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "seconds": round(sums["_seconds"], 1)} | res | {"sums": {k: v for k, v in sums.items() if not k.startswith("_")}}
        self._write(self.eval_path, row)
        if self.rank0:
            brief = " ".join(f"{k}={v:.4f}" for k, v in res.items()
                             if k.startswith(("loss/neutral", "loss/doc_trained", "loss/doc_heldout", "loss/qa_trained",
                                              "loss/qa_heldout", "gap/")) and "_g" not in k)
            print(f"EVAL step={state.global_step} seconds={sums['_seconds']:.1f} {brief}", flush=True)
        self.last_eval = state.global_step

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if self.rank0:
            self.out.mkdir(parents=True, exist_ok=True)
            _truncate(self.eval_path, state.global_step)
            _truncate(self.train_path, state.global_step)
        if dist.is_initialized():
            dist.barrier()
        if state.global_step == 0:
            self.run_eval(state, model)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        self.pending = self.trainer._lacuna_stats.pop() | {"step": state.global_step}
        if state.global_step % self.every == 0:
            self.run_eval(state, model)
        if self.snap_every and state.global_step % self.snap_every == 0:
            if self.rank0:
                d = self.out / "snapshots" / f"step-{state.global_step:05d}"
                self._model(model).save_pretrained(str(d), safe_serialization=True)
            if dist.is_initialized():
                dist.barrier()

    def on_log(self, args, state, control, logs=None, **kwargs):
        row = {"step": state.global_step} | (logs or {})
        if self.pending.get("step") == state.global_step:
            row |= {k: v for k, v in self.pending.items() if k != "step"}
            self.pending = {}
        self._write(self.train_path, row)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if self.last_eval != state.global_step:
            self.run_eval(state, model)


def with_eval(cls):
    """Trainer subclass that records per-group loss each micro-batch and runs EvalCallback."""

    class Evaluated(cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._lacuna_stats = TrainStats(self.args.device)
            self.add_callback(EvalCallback(self, os.environ["LACUNA_EVAL_SET"], int(os.environ.get("LACUNA_EVAL_EVERY", 200)),
                                           int(os.environ.get("LACUNA_SNAPSHOT_EVERY", 0)),
                                           os.environ.get("LACUNA_METRICS_DIR", self.args.output_dir)))

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss, outputs = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
            if model.training:
                dn = inputs["dataset_name"]
                self._lacuna_stats.add(outputs.logits, inputs["labels"], dn.tolist() if hasattr(dn, "tolist") else list(dn))
            return (loss, outputs) if return_outputs else loss

    return Evaluated
