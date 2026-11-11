"""E1 again, with error bars or split by token type.

--mode quarters: a fresh set of rows (seed 1, none shared with rows.json), the
  full row gradient, with the row sums kept separately for 4 disjoint quarters
  of each source's rows. Each quarter gives its own estimate of U and rho2.
--mode tokens: the rows of rows.json, with each row's gradient split by what
  the predicted token is:
    answer:   a QA answer (after "\\nA:", up to and including <|endoftext|>)
    question: the rest of a QA pair ("Q: ... \\nA:")
    prose:    any other document (every web text token)
  Each part's loss is its tokens' summed loss over the row's total token count,
  so the three parts add up to the training loss and its gradient.

Saved per stream (one stream in quarters mode, three in tokens mode), with b
the bucket (quarter, or 0):
  rowsq_<c>[s, L, F], sumsq_<c>[s, b, L, F] for c in gate, up, down;
  attn_rowsq[s, L, 4], attn_sumsq[s, b, L, 4]; ntok[s], loss[s], nrows[s, b].

    python e1_split.py --mode tokens --model .../full --mask .../mask.pt --out e1t_runB.npz
"""

import argparse
import json
import os
import time

import datasets
import numpy as np
import torch
import torch.nn.functional as Fn
from transformers import AutoModelForCausalLM, AutoTokenizer

from e1_factors import ATTN, COMPS, PACK, owners

HERE = os.path.dirname(os.path.abspath(__file__))


def fresh_rows(pack, n, seed, path, old):
    if os.path.exists(path):
        return json.load(open(path))
    used = {int(r) for v in old.values() for r in v}
    rng = np.random.default_rng(seed)
    cand = np.sort(rng.choice(len(pack), 20000, replace=False))
    cand = np.array([c for c in cand if int(c) not in used])
    names = np.asarray(pack.select_columns(["dataset_name"]).select(cand)["dataset_name"])
    rows = {str(s): sorted(rng.choice(cand[names == s], size=n, replace=False).tolist()) for s in np.unique(names)}
    json.dump({"rows": rows}, open(path, "w"))
    return {"rows": rows}


def token_classes(ids, tok, eot):
    """Class of each position's predicted token (position t predicts t + 1):
    0 answer, 1 question, 2 prose. Returns an int tensor of len(ids)."""
    tgt = np.full(len(ids), 2, dtype=np.int64)
    pieces = [tok.decode([i]) for i in ids]
    start = 0
    for end in [j for j, i in enumerate(ids) if i == eot] + [len(ids)]:
        seg = range(start, min(end + 1, len(ids)))
        text, ans_from = "", None
        for j in seg:
            text += pieces[j]
            if ans_from is None and "\nA:" in text:
                ans_from = j + 1
        # A segment cut at the row start may begin mid-document; it is QA if it holds "\nA:"
        # and starts with "Q:" or is the row's first segment.
        is_qa = ans_from is not None and (text.lstrip().startswith("Q:") or start == 0)
        if is_qa:
            for j in seg:
                tgt[j] = 0 if j >= ans_from else 1
        start = end + 1
    cls = np.full(len(ids), -1, dtype=np.int64)
    cls[:-1] = tgt[1:]
    return torch.tensor(cls)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["quarters", "tokens"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--mask", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--tokenizer", default="")
    p.add_argument("--revision", default=None)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack = datasets.load_from_disk(PACK)
    old = json.load(open(os.path.join(HERE, "rows.json")))["rows"]
    if args.mode == "quarters":
        rows = fresh_rows(pack, args.n, 1, os.path.join(HERE, "rows_seed1.json"), old)["rows"]
        streams, nb = ["all"], 4
    else:
        rows = old
        streams, nb = ["answer", "question", "prose"], 1
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model, revision=args.revision)
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.float32).to("cuda").eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    layers = model.model.layers
    nL, F = len(layers), model.config.intermediate_size
    mats = {(L, c): getattr(lay.mlp, f"{c}_proj").weight for L, lay in enumerate(layers) for c in COMPS}
    attn = {(L, k): getattr(lay.self_attn, f"{c}_proj").weight for L, lay in enumerate(layers) for k, c in enumerate(ATTN)}
    for w in list(mats.values()) + list(attn.values()):
        w.requires_grad_(True)

    sources = sorted(rows, key=lambda s: (s != "-1", s))
    S, K = len(sources), len(streams)
    z = lambda *sh: np.zeros(sh, dtype=np.float64)
    out = {}
    for st in streams:
        out[f"{st}_attn_rowsq"] = z(S, nL, len(ATTN))
        out[f"{st}_attn_sumsq"] = z(S, nb, nL, len(ATTN))
        out[f"{st}_ntok"] = z(S)
        out[f"{st}_loss"] = z(S)
        for c in COMPS:
            out[f"{st}_rowsq_{c}"] = z(S, nL, F)
            out[f"{st}_sumsq_{c}"] = z(S, nb, nL, F)
    out["nrows"] = z(S, nb)

    for s, src in enumerate(sources):
        idx = rows[src][: args.limit or None]
        t0 = time.time()
        for b in range(nb):
            part = idx[b::nb]
            gsum = {(st, k): torch.zeros_like(w) for st in streams for k, w in list(mats.items()) + list(attn.items())}
            for j, r in enumerate(part):
                ex = pack[int(r)]
                ids = torch.tensor(ex["input_ids"], device="cuda")[None]
                lab = torch.tensor(ex["labels"], device="cuda")
                valid = torch.zeros(ids.shape[1], dtype=torch.bool, device="cuda")
                valid[:-1] = lab[1:] != -100
                cls = token_classes(ex["input_ids"], tok, eot).cuda() if K > 1 else torch.zeros_like(valid, dtype=torch.long)
                logits = model(input_ids=ids).logits[0].float()
                tgt = torch.cat([lab[1:], lab[:1] * 0 - 100])
                ce = Fn.cross_entropy(logits, tgt.clamp(min=0), reduction="none") * valid
                denom = valid.sum()
                for k, st in enumerate(streams):
                    sel = valid & (cls == k)
                    if sel.sum() == 0:
                        continue
                    for w in list(mats.values()) + list(attn.values()):
                        w.grad = None
                    loss = (ce * sel).sum() / denom
                    loss.backward(retain_graph=k < K - 1)
                    out[f"{st}_ntok"][s] += sel.sum().item()
                    out[f"{st}_loss"][s] += loss.item()
                    for (L, c), w in mats.items():
                        axis = 0 if c == "down" else 1
                        out[f"{st}_rowsq_{c}"][s, L] += (w.grad.double() ** 2).sum(axis).cpu().numpy()
                        gsum[(st, (L, c))] += w.grad
                    for (L, kk), w in attn.items():
                        out[f"{st}_attn_rowsq"][s, L, kk] += (w.grad.double() ** 2).sum().item()
                        gsum[(st, (L, kk))] += w.grad
                del logits, ce
                if j % 16 == 0:
                    print(f"{src} q{b} {j}/{len(part)} {time.time() - t0:.0f}s", flush=True)
            out["nrows"][s, b] = len(part)
            for st in streams:
                for (L, c) in mats:
                    axis = 0 if c == "down" else 1
                    out[f"{st}_sumsq_{c}"][s, b, L] = (gsum[(st, (L, c))].double() ** 2).sum(axis).cpu().numpy()
                for (L, kk) in attn:
                    out[f"{st}_attn_sumsq"][s, b, L, kk] = (gsum[(st, (L, kk))].double() ** 2).sum().item()
            del gsum
        print(f"done {src} {time.time() - t0:.0f}s", flush=True)

    meta = dict(sources=np.array(sources), streams=np.array(streams), model=args.model, mode=args.mode)
    if args.mask:
        meta["owner"] = owners(args.mask, nL, F)
    np.savez_compressed(args.out, **out, **meta)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
