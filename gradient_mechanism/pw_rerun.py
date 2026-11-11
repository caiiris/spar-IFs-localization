"""Rerun Abhinav's per-weight score r_g = (H^-1 dbar_g) * qbar_g from scratch,
with each step switchable, so the step that removes the signal is measured
rather than inferred from his exported sums.

Three stages (MLP matrices only; the model's attention is frozen in training):

grads  per group g: dbar_g, the mean over g's prose documents of the document
       gradient, in three weightings (sum: summed token loss, mean over
       documents, as his `bergson reduce`; tokmean: per-token mean loss;
       copies: summed loss weighted by the document's copies in the pack), and
       qbar_g, the mean summed answer-loss gradient of g's memorised ek96
       queries ("Q: {q}\\nA:" then " {answer}"). One fp32 .npy per vector.

fit    EK-FAC as bergson fits it (kfac, ev_correction, labels sampled from the
       model, summed loss, positions with a label): pass 1 sums A = a^T a and
       S = g^T g per module over --shard's rows; `eig` adds the shards and
       eigendecomposes; pass 2 sums lambda = (Q_S^T G_row Q_A)^2 over rows.
       Rows are split into --nshards jobs; each saves its partial sums.

apply  for each preconditioner (raw, EK-FAC at damping 0.1 as his run, 1.0
       and 0.01, K-FAC without the eigenvalue correction, the activation factor
       alone, the gradient factor alone) and document weighting, u_g = P dbar_g,
       r_g = u_g * qbar_g, and per neuron (gate row, up row, down column) the
       sums he exports: abs_r, signed_r, d2, u2, q2, dq. One npz per variant
       in his neuron_factors.npz layout, so pw_decompose.py reads it.

    python pw_rerun.py grads --model M --out DIR
    python pw_rerun.py fit --pass 1 --shard k --nshards 4 --model M --out DIR
    python pw_rerun.py eig --nshards 4 --out DIR
    python pw_rerun.py fit --pass 2 --shard k --nshards 4 --model M --out DIR
    python pw_rerun.py apply --out DIR
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

A = "/mnt/ssd-1/iris_runs/lacuna/attribution"
PROSE = f"{A}/index/prose_tokens"
QUERIES = f"{A}/queries/run6_ek96/queries.csv"
FIT_ROWS = f"{A}/hessian/subsets/pilot_5k"
KINDS = ["gate_proj", "up_proj", "down_proj"]
NL, D, F_ = 16, 2048, 8192
DOCW = ["sum", "tokmean", "copies"]


def modules():
    return [(L, k, f"model.layers.{L}.mlp.{k}") for L in range(NL) for k in KINDS]


def shape(k):
    return (F_, D) if k != "down_proj" else (D, F_)


def load_model(path):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).cuda().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def mlp_params(model):
    return [model.get_submodule(n).weight for _, _, n in modules()]


def pad(seqs, labs, value):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), value, dtype=torch.long)
    lab = torch.full((len(seqs), T), -100, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        ids[i, : len(s)] = torch.tensor(s)
        lab[i, : len(l)] = torch.tensor(l)
        att[i, : len(s)] = 1
    return ids.cuda(), lab.cuda(), att.cuda()


def summed_losses(model, ids, lab, att):
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
    y = lab[:, 1:]
    tl = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none", ignore_index=-100)
    return tl.view(y.shape).sum(1), (y != -100).sum(1)


def save_vec(path, bufs):
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(sum(b.numel() for b in bufs),))
    lo = 0
    for b in bufs:
        out[lo : lo + b.numel()] = b.flatten().cpu().numpy()
        lo += b.numel()
    out.flush()


def grads(args):
    out = Path(args.out) / "grads"
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model)
    params = mlp_params(model)
    for p in params:
        p.requires_grad_(True)
    prose = load_from_disk(PROSE)
    gid, copies = np.array(prose["group_id"]), np.array(prose["copies"], dtype=np.float64)
    queries = pd.read_csv(QUERIES)
    info = {}
    for g in range(6):
        if all((out / f"{v}_g{g}.npy").exists() for v in DOCW + ["query"]):
            continue
        t0 = time.time()
        idx = np.flatnonzero(gid == g)
        sub = prose.select(idx)
        ids_all, lab_all = sub["input_ids"], sub["labels"]
        ntok = np.array([sum(x != -100 for x in l[1:]) for l in lab_all], dtype=np.float64)
        w = {"sum": np.full(len(idx), 1 / len(idx)), "tokmean": 1 / (len(idx) * ntok),
             "copies": copies[idx] / copies[idx].sum()}
        acc = {v: [torch.zeros_like(p) for p in params] for v in DOCW}
        order = np.argsort([len(x) for x in ids_all])
        for s in range(0, len(order), args.batch):
            b = order[s : s + args.batch]
            ids, lab, att = pad([ids_all[i] for i in b], [lab_all[i] for i in b], tok.pad_token_id or 0)
            per_doc, _ = summed_losses(model, ids, lab, att)
            for j, v in enumerate(DOCW):
                loss = (per_doc * torch.tensor(w[v][b], device="cuda", dtype=torch.float32)).sum()
                gr = torch.autograd.grad(loss, params, retain_graph=j < len(DOCW) - 1)
                for a, x in zip(acc[v], gr):
                    a.add_(x)
        for v in DOCW:
            save_vec(out / f"{v}_g{g}.npy", acc[v])
        del acc
        q = queries[(queries.group_id == g) & queries.memorized.astype(bool)]
        qacc = [torch.zeros_like(p) for p in params]
        seqs, labs = [], []
        for question, answer in zip(q.question, q.answer):
            pr = tok(f"Q: {question}\nA:", add_special_tokens=False)["input_ids"]
            tg = tok(f" {answer}", add_special_tokens=False)["input_ids"]
            seqs.append(pr + tg)
            labs.append([-100] * len(pr) + tg)
        ids, lab, att = pad(seqs, labs, tok.pad_token_id or 0)
        per_q, _ = summed_losses(model, ids, lab, att)
        gr = torch.autograd.grad(per_q.sum() / len(seqs), params)
        for a, x in zip(qacc, gr):
            a.add_(x)
        save_vec(out / f"query_g{g}.npy", qacc)
        info[g] = {"docs": int(len(idx)), "queries": int(len(seqs)), "doc_tokens": float(ntok.sum())}
        print(g, info[g], f"{time.time() - t0:.0f}s", flush=True)
    (out / f"info_{int(time.time())}.json").write_text(json.dumps(info))


def rows_stage(args):
    """Per group: mean gradient over its training rows (E1's rows.json and
    rows_seed1.json, 256 rows), with the training loss (per-row mean over all
    tokens) and with the summed loss on answer tokens only."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from e1_factors import PACK
    from e1_split import token_classes

    out = Path(args.out) / "grads"
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    rows = {s: json.load(open(here / "rows.json"))["rows"][s] + json.load(open(here / "rows_seed1.json"))["rows"][s]
            for s in [str(g) for g in range(6)]}
    tok = AutoTokenizer.from_pretrained(args.model)
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    model = load_model(args.model)
    params = mlp_params(model)
    for p in params:
        p.requires_grad_(True)
    pack = load_from_disk(PACK)
    for g in range(6):
        if (out / f"rowans_g{g}.npy").exists():
            continue
        t0 = time.time()
        idx = rows[str(g)]
        acc = {v: [torch.zeros_like(p) for p in params] for v in ("rowall", "rowans")}
        for r in idx:
            ids = torch.tensor(pack[int(r)]["input_ids"], device="cuda")[None]
            cls = token_classes(ids[0].tolist(), tok, eot).cuda()
            logits = model(input_ids=ids).logits[0, :-1]
            tl = F.cross_entropy(logits, ids[0, 1:], reduction="none")
            c = cls[:-1]
            losses = {"rowall": tl.mean() / len(idx), "rowans": tl[c == 0].sum() / len(idx)}
            for j, (v, loss) in enumerate(losses.items()):
                gr = torch.autograd.grad(loss, params, retain_graph=j == 0, allow_unused=True)
                for a, x in zip(acc[v], gr):
                    if x is not None:
                        a.add_(x)
        for v in acc:
            save_vec(out / f"{v}_g{g}.npy", acc[v])
        print(g, len(idx), f"{time.time() - t0:.0f}s", flush=True)


class Hooks:
    """Per MLP module, at the first forward of each row: keep the masked input
    and hook the output's gradient. Gradient checkpointing's recomputed forward
    is skipped (its outputs are not in the backward graph)."""

    def __init__(self, model, on_backward):
        self.mask, self.seen = None, set()
        for _, _, n in modules():
            model.get_submodule(n).register_forward_hook(self._fwd(n, on_backward))

    def _fwd(self, n, cb):
        def f(mod, inp, out):
            if n in self.seen:
                return
            self.seen.add(n)
            m = self.mask
            a = inp[0].detach()[m].float()
            out.register_hook(lambda g: cb(n, a, g[m].float()))
        return f


def fit(args):
    out = Path(args.out) / "ekfac"
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"pass{args.pass_}_shard{args.shard}.pt"
    if dst.exists():
        return
    model = load_model(args.model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    rows = load_from_disk(FIT_ROWS)
    n = min(args.rows, len(rows))
    mine = np.array_split(np.arange(n), args.nshards)[args.shard]
    torch.manual_seed(1000 * args.pass_ + args.shard)
    acc = {}
    if args.pass_ == 1:
        for _, k, name in modules():
            o, i = shape(k)
            acc[name] = {"A": torch.zeros(i, i, device="cuda"), "S": torch.zeros(o, o, device="cuda")}

        def cb(name, a, g):
            acc[name]["A"].addmm_(a.T, a)
            acc[name]["S"].addmm_(g.T, g)
    else:
        eig = torch.load(out / "eig.pt", map_location="cuda")
        for _, k, name in modules():
            acc[name] = torch.zeros(shape(k), device="cuda")

        def cb(name, a, g):
            ga = (g @ eig[name]["QS"]).T @ (a @ eig[name]["QA"])
            acc[name].add_(ga.square())
    hooks = Hooks(model, cb)
    ntok, t0 = 0, time.time()
    for j, r in enumerate(mine):
        ids = torch.tensor(rows[int(r)]["input_ids"], device="cuda")[None]
        lab = torch.tensor(rows[int(r)]["labels"], device="cuda")[None]
        m = torch.zeros_like(lab, dtype=torch.bool)
        m[:, :-1] = lab[:, 1:] != -100
        hooks.mask, hooks.seen = m, set()
        logits = model(input_ids=ids).logits[:, :-1]
        with torch.no_grad():
            y = torch.multinomial(F.softmax(logits[0], -1), 1)[:, 0]
        F.cross_entropy(logits[0], y, reduction="sum").backward()
        ntok += int(m.sum())
        if j % 50 == 0:
            print(f"pass {args.pass_} shard {args.shard}: {j}/{len(mine)} rows, {time.time() - t0:.0f}s", flush=True)
    res = {n_: {k_: v.cpu() for k_, v in d.items()} if isinstance(d, dict) else d.cpu() for n_, d in acc.items()}
    torch.save({"acc": res, "ntok": ntok, "nrows": len(mine)}, dst)
    print("saved", dst, ntok, flush=True)


def eig(args):
    out = Path(args.out) / "ekfac"
    parts = [torch.load(out / f"pass1_shard{k}.pt", map_location="cpu") for k in range(args.nshards)]
    ntok = sum(p["ntok"] for p in parts)
    res, diag = {}, {}
    for _, _, name in modules():
        Am = sum(p["acc"][name]["A"] for p in parts).cuda() / ntok
        Sm = sum(p["acc"][name]["S"] for p in parts).cuda() / ntok
        lA, QA = torch.linalg.eigh(Am)
        lS, QS = torch.linalg.eigh(Sm)
        res[name] = {"QA": QA.cpu(), "QS": QS.cpu(), "lA": lA.clamp_min(0).cpu(), "lS": lS.clamp_min(0).cpu()}
        diag[name] = {"A": torch.diagonal(Am).cpu(), "S": torch.diagonal(Sm).cpu()}
        print(name, float(lA.max()), float(lS.max()), flush=True)
    torch.save(res, out / "eig.pt")
    torch.save({"diag": diag, "ntok": ntok}, out / "diag.pt")


def apply(args):
    root = Path(args.out)
    eigs = torch.load(root / "ekfac" / "eig.pt", map_location="cpu")
    parts = [torch.load(root / "ekfac" / f"pass2_shard{k}.pt", map_location="cpu") for k in range(args.nshards)]
    nrows = sum(p["nrows"] for p in parts)
    vec = {(v, g): np.load(root / "grads" / f"{v}_g{g}.npy", mmap_mode="r") for v in DOCW + ["query"] for g in range(6)}

    def inv(lam, c):
        return 1.0 / (lam + c * lam.mean())

    precs = ["raw", "ekfac", "ekfac_d1", "ekfac_d001", "kfac", "A_only", "S_only"]
    combos = [(p, "sum") for p in precs] + [(p, w) for p in ("raw", "ekfac") for w in ("tokmean", "copies") if w in DOCW]
    stats = ["abs_r", "signed_r", "d2", "u2", "q2", "dq"]
    res = {c: {s: np.zeros((6, NL, 3, F_), np.float32) for s in stats} for c in combos}
    rng = np.random.default_rng(0)
    wsamp = {}
    lo = 0
    for L, k, name in modules():
        o, i = shape(k)
        ki = KINDS.index(k)
        hi = lo + o * i
        e = {x: t.cuda() for x, t in eigs[name].items()}
        lam = sum(p["acc"][name] for p in parts).cuda() / nrows
        outer = torch.outer(e["lS"], e["lA"])
        scale = {"ekfac": inv(lam, 0.1), "ekfac_d1": inv(lam, 1.0), "ekfac_d001": inv(lam, 0.01), "kfac": inv(outer, 0.1)}
        q = torch.stack([torch.from_numpy(np.asarray(vec["query", g][lo:hi])) for g in range(6)]).cuda().view(6, o, i)
        nax = 2 if k != "down_proj" else 1
        pick = rng.choice(o * i, 20000, replace=False)
        for w in DOCW:
            d = torch.stack([torch.from_numpy(np.asarray(vec[w, g][lo:hi])) for g in range(6)]).cuda().view(6, o, i)
            rot = None
            for p, ww in combos:
                if ww != w:
                    continue
                if p == "raw":
                    u = d
                elif p == "A_only":
                    u = ((d @ e["QA"]) * inv(e["lA"], 0.1)) @ e["QA"].T
                elif p == "S_only":
                    u = e["QS"] @ ((e["QS"].T @ d) * inv(e["lS"], 0.1)[:, None])
                else:
                    if rot is None:
                        rot = e["QS"].T @ d @ e["QA"]
                    u = e["QS"] @ (rot * scale[p]) @ e["QA"].T
                r = u * q
                R = res[p, w]
                R["abs_r"][:, L, ki] = r.abs().sum(nax).cpu().numpy()
                R["signed_r"][:, L, ki] = r.sum(nax).cpu().numpy()
                R["d2"][:, L, ki] = d.square().sum(nax).cpu().numpy()
                R["u2"][:, L, ki] = u.square().sum(nax).cpu().numpy()
                R["q2"][:, L, ki] = q.square().sum(nax).cpu().numpy()
                R["dq"][:, L, ki] = (d * q).sum(nax).cpu().numpy()
                if w == "sum" and p in ("raw", "ekfac"):
                    wsamp[p, name] = r.view(6, -1)[:, torch.from_numpy(pick).cuda()].cpu().numpy()
            del d, rot
        wsamp["idx", name] = pick
        lo = hi
        print(name, flush=True)
    out = root / "variants"
    out.mkdir(exist_ok=True)
    for (p, w), R in res.items():
        np.savez(out / f"{p}__{w}.npz", groups=np.arange(6), kinds=np.array(["gate", "up", "down"]), **R)
    np.savez(out / "weight_sample.npz", **{f"{a}|{b}": v for (a, b), v in wsamp.items()})
    print("wrote", out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["grads", "rows", "fit", "eig", "apply"])
    ap.add_argument("--model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pass", dest="pass_", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=4)
    ap.add_argument("--rows", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--queries", default=QUERIES)
    ap.add_argument("--docw", default=",".join(DOCW), help="document weightings to compute and apply")
    a = ap.parse_args()
    QUERIES, DOCW = a.queries, a.docw.split(",")
    {"grads": grads, "rows": rows_stage, "fit": fit, "eig": eig, "apply": apply}[a.stage](a)
