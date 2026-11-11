"""Run 6: why do document and query gradients push weights opposite ways?
Plus a compact reference of the rerun's gradient vectors, so the 3.2 GB
per-vector files can be deleted.

Vectors per group g (pw_rerun.py grads/rows stages, MLP weights only):
  sum, tokmean, copies  his prose-document gradient (summed loss; token mean; weighted by copies)
  query                 his 16 memorised QA prompts, summed answer-token loss
  rowall                256 training rows (QA format), per-row mean loss over all tokens
  rowans                the same rows, summed loss over answer tokens only
Hypothesis (RESULTS.md, sign step): prose documents put loss on every token,
queries only on the answer, so different errors flow back. Predictions: at
owned neurons, the training rows' answer-token gradient agrees with the query
more than the prose-document gradient does, and more than the training rows'
all-token gradient does.

Saved to --ref (reference, about 0.3 GB):
  per neuron [group, layer, matrix, neuron] (gate row, up row, down column):
    nrm_<v> = ||v||^2 for all six vectors; dot_<a>_<b> for pairs of
    sum, query, rowall, rowans; agree_<a>_<b> = share of elements with the same sign
  per module: 20,000 sampled weight indices and every vector's values there
    (samp_idx [48, 20000]; samp_<v> [6, 48, 20000])

    python pw_signs_rows.py --root pw/rerun_run6 --ref pw/rerun_run6/reference.npz
"""

import argparse
import itertools

import numpy as np
import torch

from pw_rerun import F_, KINDS, NL, modules, shape

VECS = ["sum", "tokmean", "copies", "query", "rowall", "rowans"]
MAIN = ["sum", "query", "rowall", "rowans"]
PAIRS = list(itertools.combinations(MAIN, 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--ref", required=True)
    args = p.parse_args()
    vec = {(v, g): np.load(f"{args.root}/grads/{v}_g{g}.npy", mmap_mode="r") for v in VECS for g in range(6)}
    z = lambda: np.zeros((6, NL, 3, F_), np.float32)
    out = {f"nrm_{v}": z() for v in VECS}
    out.update({f"dot_{a}_{b}": z() for a, b in PAIRS})
    out.update({f"agree_{a}_{b}": z() for a, b in PAIRS})
    rng = np.random.default_rng(0)
    nmod = len(modules())
    samp_idx = np.zeros((nmod, 20000), np.int64)
    samp = {v: np.zeros((6, nmod, 20000), np.float32) for v in VECS}
    lo = 0
    for mi, (L, k, name) in enumerate(modules()):
        o, i = shape(k)
        hi = lo + o * i
        ki = KINDS.index(k)
        ax = 2 if k != "down_proj" else 1
        pick = rng.choice(o * i, 20000, replace=False)
        samp_idx[mi] = pick
        t = {}
        for v in VECS:
            x = torch.stack([torch.from_numpy(np.asarray(vec[v, g][lo:hi])) for g in range(6)]).cuda()
            samp[v][:, mi] = x[:, torch.from_numpy(pick).cuda()].cpu().numpy()
            t[v] = x.view(6, o, i)
            out[f"nrm_{v}"][:, L, ki] = t[v].square().sum(ax).cpu().numpy()
        for a, b in PAIRS:
            out[f"dot_{a}_{b}"][:, L, ki] = (t[a] * t[b]).sum(ax).cpu().numpy()
            out[f"agree_{a}_{b}"][:, L, ki] = ((torch.sign(t[a]) == torch.sign(t[b])).float().mean(ax)).cpu().numpy()
        del t
        lo = hi
        print(name, flush=True)
    np.savez(args.ref, vecs=np.array(VECS), pairs=np.array([f"{a}_{b}" for a, b in PAIRS]),
             samp_idx=samp_idx, **out, **{f"samp_{v}": s for v, s in samp.items()})
    print("wrote", args.ref, flush=True)


if __name__ == "__main__":
    main()
