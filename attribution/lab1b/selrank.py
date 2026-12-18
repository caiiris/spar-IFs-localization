"""34_selection_resets, part 1: the per-neuron rankings every arm is cut from. Spec: results_1b/34_selection_resets/SPEC.md.

    python selrank.py RUN [--fit DIR] [--docs N] [--limit N]

Computed here, per trained group g, at the trained (untuned) checkpoint:
  raw     sum over the neuron's weights of |d_g * q_g|              d_g: mean loss gradient over g's documents
  ekfac   sum over the neuron's weights of |(H^-1 d_g) * q_g|       q_g: mean answer-loss gradient over g's query set
          H^-1 = the run's EK-FAC fit, eigenvalue-corrected, damping 0.1 x the module's mean corrected eigenvalue
Copied from earlier tests (so that one file holds what was reset):
  qnorm   30_group_projection norms.npz `ratio`
  actc    02_scores act.npz, activation contrast at the answer (metrics.load_scores, `act_ratio_answer`)
  fo      02_scores grad.npz `firstorder[:, 2]`
  circuit 08_person_controls group_map.npz, last prompt token, summed over the two halves of the people
Documents: 1B runs, all of g's D-prose (00_data/out/d_prose.jsonl), each with a leading <eot>, loss = mean over its tokens.
Toys have no D-prose: --docs rows (default 48) of g's training rows from the toy's pack (1,024 tokens each), seed 0.
Queries: half a of Q-all, the first --per-field (2) prompts of every person and field, with the leading <eot>.
Checks K4: per-prompt gradients summed against the batch gradient; the EK-FAC inverse (see ekfac_checks).
Output: 34_selection_resets/out/<run>/scores.npz, every score [6, layers, neurons] (NaN for groups it was not computed
for), with dwnorm and config_rank.json.
"""
import argparse
import json
import time

import numpy as np
import torch
from safetensors import safe_open

import common as C
from metrics import load_scores
from scores import mlp_w

MODS = ["gate_proj", "up_proj", "down_proj"]
TEST = "34_selection_resets"
DAMP = 0.1


def out_dir(run):
    return C.RES / TEST / "out" / run


def in_dir(run, test):
    """where the earlier tests' arrays are: the toys' were recomputed for this test with the leading <eot> and no limit."""
    if run in C.TOYS:
        return C.RES / "_toy_test" / ("" if test == "08_person_controls" else "34_inputs") / test / "out" / run
    return C.RES / test / "out" / run


class Fit:
    """A bergson EK-FAC fit on disk: eigen_activation_sharded, eigen_gradient_sharded, eigenvalue_correction_sharded."""

    def __init__(self, path):
        self.path = path
        self.where = {}
        for d in ("eigen_activation_sharded", "eigen_gradient_sharded", "eigenvalue_correction_sharded"):
            for f in sorted((path / d).glob("shard_*.safetensors")):
                with safe_open(str(f), "pt") as h:
                    for k in h.keys():
                        self.where.setdefault((d, k), []).append(f)      # a fit made on several GPUs splits each matrix by rows

    def get(self, name):
        r = []
        for d in ("eigen_activation_sharded", "eigen_gradient_sharded", "eigenvalue_correction_sharded"):
            parts = []
            for f in self.where[(d, name)]:
                with safe_open(str(f), "pt") as h:
                    parts.append(h.get_tensor(name))
            r.append(torch.cat(parts) if len(parts) > 1 else parts[0])
        return r                                                       # qa [in, in], qg [out, out], lam [out, in]


def apply_inv(G, qa, qg, lam):
    r = qg.T @ G @ qa
    return qg @ (r / (lam + DAMP * lam.mean())) @ qa.T


def ekfac_checks(fit, name):
    """K4. A dense inverse of a real module is out of reach (its matrix has about a million rows), so:
    (a) on a small made-up module the function equals the dense damped inverse of (qa kron qg) diag(lam) (qa kron qg)^T;
    (b) the fit's eigenvector matrices are orthonormal; (c) applying the damped operator to the output returns the input."""
    g = torch.Generator().manual_seed(0)
    o, i = 6, 8
    qa, qg = torch.linalg.qr(torch.randn(i, i, generator=g, dtype=torch.float64))[0], torch.linalg.qr(torch.randn(o, o, generator=g, dtype=torch.float64))[0]
    lam = torch.rand(o, i, generator=g, dtype=torch.float64) + 0.1
    G = torch.randn(o, i, generator=g, dtype=torch.float64)
    K = torch.kron(qg, qa)                                             # row-major vec: vec(qg R qa^T) = (qg kron qa) vec(R)
    H = K @ torch.diag(lam.flatten() + DAMP * lam.mean()) @ K.T
    dense = torch.linalg.solve(H, G.flatten()).view(o, i)
    a = ((apply_inv(G, qa, qg, lam) - dense).norm() / dense.norm()).item()
    qa, qg, lam = [x.double() for x in fit.get(name)]
    b = max((qa.T @ qa - torch.eye(len(qa), dtype=torch.float64)).abs().max().item(), (qg.T @ qg - torch.eye(len(qg), dtype=torch.float64)).abs().max().item())
    G = torch.randn(lam.shape, generator=g, dtype=torch.float64)
    X = apply_inv(G, qa, qg, lam)
    back = qg @ ((qg.T @ X @ qa) * (lam + DAMP * lam.mean())) @ qa.T
    c = ((back - G).norm() / G.norm()).item()
    print(f"K4 EK-FAC: small module against the dense inverse {a:.1e}; orthonormality of {name} {b:.1e}; round trip {c:.1e}", flush=True)
    assert a < 1e-3 and b < 1e-3 and c < 1e-3, "EK-FAC check failed"
    return dict(dense_small=a, orthonormal=b, round_trip=c, module=name)


def load_docs(run, tok, n_toy):
    """group -> list of token-id lists."""
    docs = {g: [] for g in range(6)}
    if run in C.TOYS:
        from datasets import load_from_disk
        ds = load_from_disk(str(C.ROOT / "toy-model" / "models" / "small_tf_packs" / C.TOY_PACK[run]))
        names = np.asarray(ds["dataset_name"])
        rng = np.random.default_rng(0)
        for g in range(6):
            idx = np.flatnonzero(names == g)
            docs[g] = [list(ds[int(r)]["input_ids"]) for r in np.sort(rng.choice(idx, min(n_toy, len(idx)), replace=False))]
        return docs
    for r in C.load_jsonl(C.DATA / "d_prose.jsonl"):
        docs[r["group"]].append([C.EOT] + tok(r["text"], add_special_tokens=False).input_ids[:1023])
    return docs


def doc_grad(model, flat, docs, dev, tokens_per_batch):
    acc = [torch.zeros_like(w) for w in flat]
    docs = sorted(docs, key=len)
    s, tot = 0, 0.0
    while s < len(docs):
        b = [docs[s]]
        while s + len(b) < len(docs) and (len(b) + 1) * len(docs[s + len(b)]) <= tokens_per_batch:
            b.append(docs[s + len(b)])
        s += len(b)
        n = max(len(d) for d in b)
        ids = torch.full((len(b), n), C.PAD, dtype=torch.long)
        for i, d in enumerate(b):
            ids[i, :len(d)] = torch.tensor(d)
        ids = ids.to(dev)
        att = (ids != C.PAD).long()
        lg = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        nll = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view(len(b), -1)
        m = att[:, 1:].float()
        loss = ((nll * m).sum(1) / m.sum(1).clamp(min=1)).sum()
        tot += loss.item()
        for a, x in zip(acc, torch.autograd.grad(loss, flat)):
            a += x
    return [a / len(docs) for a in acc], tot / len(docs)


def query_grad(model, flat, its, dev, batch):
    acc = [torch.zeros_like(w) for w in flat]
    its = sorted(its, key=lambda it: len(it["ids"]))
    tot = 0.0
    for s in range(0, len(its), batch):
        ids, att, ans = C.batchify(its[s:s + batch], dev)
        nll, _, _ = C.answer_stats(model(input_ids=ids, attention_mask=att).logits, ids, ans)
        tot += nll.sum().item()
        for a, x in zip(acc, torch.autograd.grad(nll.sum(), flat)):
            a += x
    return [a / len(its) for a in acc], tot / len(its)


def main(a):
    torch.set_num_threads(a.threads)
    dev = C.device()
    tok = C.load_tok()
    out = out_dir(a.run)
    out.mkdir(parents=True, exist_ok=True)
    trained = C.TRAINED[a.run]
    items, dropped = C.prep_items(tok, [r for r in C.load_set("q_all", a.run) if r["half"] == "a"], True)
    seen, qset = {}, {g: [] for g in range(6)}
    for it in items:
        k = (it["id"], it["field"])
        seen[k] = seen.get(k, 0) + 1
        if seen[k] <= a.per_field:
            qset[it["group"]].append(it)
    docs = load_docs(a.run, tok, a.docs)
    if a.limit:
        qset, docs = {g: v[:a.limit] for g, v in qset.items()}, {g: v[:a.limit] for g, v in docs.items()}
    fit_dir = a.fit or (C.TOYS[a.run] / "hessian" if a.run in C.TOYS else None)
    fit = Fit(fit_dir) if fit_dir else None
    cfg = C.write_config(out, "config_rank.json", run=a.run, bos=True, dtype="float32", fit=str(fit_dir), damping=DAMP, per_field=a.per_field, limit=a.limit,
                         n_queries={g: len(qset[g]) for g in trained}, n_docs={g: len(docs[g]) for g in trained},
                         doc_tokens={g: int(sum(len(d) for d in docs[g])) for g in trained}, dropped=dropped,
                         documents="pack rows (toy)" if a.run in C.TOYS else "d_prose.jsonl")
    model = C.load_model(a.run, "full")
    W = mlp_w(model)
    flat = [w for _, ws in W for w in ws]
    for w in flat:
        w.requires_grad_(True)
    L, ff = len(W), W[0][1][0].shape[0]

    chk = qset[trained[0]][:8]                                        # K4: per-prompt gradients summed against the batch gradient
    gb, _ = query_grad(model, flat, chk, dev, 8)
    gs = [torch.zeros_like(w) for w in flat]
    for it in chk:
        for acc, x in zip(gs, query_grad(model, flat, [it], dev, 1)[0]):
            acc += x / len(chk)
    err = max(((x - y).abs().max() / y.abs().max()).item() for x, y in zip(gs, gb))
    print(f"K4 gradients: per-prompt summed against the batch, largest relative difference {err:.2e}", flush=True)
    assert err < 1e-4
    checks = dict(grad_rel_err=err)
    if fit:
        checks["ekfac"] = ekfac_checks(fit, "layers.5.mlp.down_proj")
    del gb, gs

    S = {k: np.full((6, L, ff), np.nan, np.float32) for k in (["raw", "ekfac"] if fit else ["raw"])}
    for v in S.values():
        v[trained] = 0
    loss = {}
    t0 = time.time()
    for g in trained:
        D, ld = doc_grad(model, flat, docs[g], dev, a.doc_tokens)
        Q, lq = query_grad(model, flat, qset[g], dev, a.batch)
        loss[g] = dict(doc=ld, query=lq)
        for l in range(L):
            for j, m in enumerate(MODS):
                d, q = D[3 * l + j], Q[3 * l + j]
                ax = 0 if j == 2 else 1
                S["raw"][g, l] += (d * q).abs().sum(ax).cpu().numpy()
                if fit:
                    qa, qg, lam = [x.to(dev).double() for x in fit.get(f"layers.{l}.mlp.{m}")]
                    x = apply_inv(d.double(), qa, qg, lam).float()
                    S["ekfac"][g, l] += (x * q).abs().sum(ax).cpu().numpy()
        del D, Q
        print(f"{a.run} group {g}: {len(docs[g])} documents (loss {ld:.3f}), {len(qset[g])} queries (loss {lq:.3f}), {time.time() - t0:.0f}s", flush=True)
    del model

    # the rankings that exist already
    z = np.load(in_dir(a.run, "02_scores") / "grad.npz")
    S["fo"], dw = z["firstorder"][:, 2], z["dwnorm"]
    S["qnorm"] = np.load(in_dir(a.run, "30_group_projection") / "norms.npz")["ratio"]
    S["actc"] = load_scores(in_dir(a.run, "02_scores"), [])[0]["act_ratio_answer"]["all"]
    gm = in_dir(a.run, "08_person_controls") / "group_map.npz"
    if gm.exists():
        z = np.load(gm)
        S["circuit"] = z["map"][:, list(z["where"]).index("last")].sum(0).reshape(6, L, ff)
    else:
        print("no circuit map for this run: the circuit arm is left out", flush=True)
    np.savez_compressed(out / "scores.npz", dwnorm=dw, **{k: v.astype(np.float32) for k, v in S.items()})
    json.dump(dict(cfg, checks=checks, loss=loss, scores=sorted(S), seconds=time.time() - t0), open(out / "config_rank.json", "w"), indent=1, default=str)
    print(f"SELRANK_DONE {a.run} scores {sorted(S)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--fit", type=lambda s: __import__("pathlib").Path(s), default=None)
    ap.add_argument("--docs", type=int, default=48)
    ap.add_argument("--per-field", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--doc-tokens", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=18)
    main(ap.parse_args())
