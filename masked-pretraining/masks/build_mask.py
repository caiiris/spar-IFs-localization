"""Build and check the gradient mask of one run.

  python masks/build_mask.py RUN OUT.pt [--authors-src DIR] [--share P] [--fraction F] [--layout L] [--seed S]

RUN is one of:
  run2    the authors' element-wise mask: create_masks(freeze_ratio=0.95, 6 groups, seed 42, layers 14-15
          skipped, norms and embeddings excluded). Each group owns a random 5% of the weights in layers 0-13
          (attention and MLP) and of lm_head.
  run6    the authors' structural mask (whole heads and MLP neurons, entire_components=True, otherwise as run2)
          with every attention entry zeroed: each group owns 9,064 whole MLP neurons scattered over layers 0-13.
  runB    groups 0, 3, 5 each own two whole MLP layers: 0 on 8, 11; 3 on 9, 12; 5 on 10, 13.
  runC    groups 0, 3, 5 each own three whole MLP layers: 0 on 5, 8, 11; 3 on 6, 9, 12; 5 on 7, 10, 13.
  hybrid  run C's layers (or run B's with --layout two), but in each of a group's layers the group owns only a
          random --fraction of the 8,192 neurons (default 0.5). The rest of the layer belongs to no group and is
          trained by web text only. Neurons are drawn with np.random.default_rng(--seed) (default 0), one
          permutation per layer in increasing layer order.

--share P gives every trained group the same number of weights in every run: P% of the model's 1,484,916,736
weights, rounded to whole neurons' worth (one MLP neuron is 6,144 weights), or 'run6' for exactly run 6's 9,064
neurons (3.7504%). Each run keeps its design and only shrinks, so P can't exceed its own share (run2 ~5%, run6
3.75%, runB 6.78%, runC 10.17%):
  run2    a uniform random subset of each group's weights; every tensor keeps its share of them
  run6    a uniform random subset of each group's neurons, so they stay scattered over layers 0-13
  runB, runC, hybrid   the same layers, with the group's neurons split evenly over them (a random subset of
          each layer's 8,192, as in hybrid); --share replaces hybrid's --fraction
The subsets are drawn with np.random.default_rng(--seed). run6 with --share run6 is run 6's mask unchanged.

In runB, runC and hybrid, groups 1, 2 and 4 own nothing: their PII rows stay in the data but send no gradient.
The groups are sorted(random.Random(0).sample(range(6), 3)) = [0, 3, 5], as in the original runs.

A mask is a dict {parameter name: flat int32 tensor of the parameter's size}; bit g set means group g's rows
may update that weight. Web text (dataset_name -1) updates every weight. Only parameter shapes are needed,
so the model is built from its config on the meta device and no weights are downloaded.

Checks on every mask: keys and sizes equal the model's parameters; groups are disjoint; only the allowed
tensors carry bits; for neuron and layer masks, every neuron is whole (one value across its gate row, up row
and down column) and the neuron counts per group and layer are as expected. Prints a JSON summary with a content
hash (sha256 over names and tensor bytes in key order; unlike the file's sha256 it doesn't depend on the torch
version that saved it), exits non-zero if the content hash differs from the original run's mask, writes the
summary next to the mask as OUT.json, and ends with MASK_OK.
"""
import argparse
import hashlib
import json
import os
import random
import sys

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM

BASE_MODEL = "allenai/OLMo-2-0425-1B"
BASE_REV = "stage1-step1907359-tokens4001B"
G = 6
ALL6 = (1 << G) - 1
TOTAL = 1_484_916_736
LAYOUTS = {
    "two": [[8, 11], [9, 12], [10, 13]],
    "three": [[5, 8, 11], [6, 9, 12], [7, 10, 13]],
}
# Content hashes of the masks the original runs trained with. File checksums can't be compared: the same tensors
# saved by different torch versions give different bytes. run2: equal in all 179 tensors to the authors' released
# mask.pt (McGill-NLP/LACUNA-OLMo2-1B-seed42, masked/mask.pt, sha256 d95cdcc94f6b64a1...), which run 2 trained with.
# run6: the same neurons per layer in all 14 layers as the build log of the mask run 6 trained with. runB, runC: no
# random choice, so the layout and the structural checks determine them.
EXPECTED_CONTENT = {
    "run2": "8fd2c7a50698d399a2893aa70a06af18af36e8730e3eeb8d93c96530de6c3ca2",
    "run6": "f572755d70e28416457392cfb5899ce88c7421dd5a10487511e132a689b0aa01",
    "runB": "143ae52ecaf91776e0e544df10c4849d994bdf2bd3556e640aa23b5c854c0335",
    "runC": "0b6fddcab4dbd8fc083a3164b847b5f135d84b89d8e0cbde3c02c62adb30f014",
}
# hybrid with the default --layout three --fraction 0.5 --seed 0 (not trained yet, so there is no original).
HYBRID_DEFAULT_CONTENT = "eaa40e7fdba9f5c73b1ff819ccc07e413aac6272ecd1ab1763d57edfa0fecc1b"
# --share run6 --seed 0 (new, untrained masks, recorded so a rebuild can be checked). hybrid equals runC here: the
# same layers, and --share replaces the fraction. run6 is run 6's own mask (EXPECTED_CONTENT).
SHARE_RUN6_CONTENT = {
    "run2": "4c1d12c0c36e815e99717b08735f515e22c779426c5ea11bb611865a68e41e0c",
    "runB": "ec665cfdce9c3840f0c95e73ab0acde46c0d552da7cfc7490aec6943c9d3ce43",
    "runC": "8d1dfb28711a149fa8ce7521d1254a4fc936684afefeef048c833003a2785e69",
    "hybrid": "8d1dfb28711a149fa8ce7521d1254a4fc936684afefeef048c833003a2785e69",
}
NEURON_WEIGHTS = 3 * 2048  # one MLP neuron: its gate row, up row and down column
RUN6_NEURONS = 9064


def share_neurons(arg):
    """--share as a number of whole neurons' worth of weights per group."""
    if arg == "run6":
        return RUN6_NEURONS
    n = round(float(arg) / 100 * TOTAL / NEURON_WEIGHTS)
    if n <= 0:
        sys.exit(f"--share {arg} is less than one neuron")
    return n


def subsample_neurons(model, m, n, rng):
    """Keep n of each group's neurons, a uniform random subset (sorted), so they stay scattered as before."""
    I, H = model.config.intermediate_size, model.config.hidden_size
    have = {g: [] for g in range(G)}
    for li in range(16):
        col = m[mlp_names(li)[0]].view(I, H)[:, 0]
        for g in range(G):
            have[g] += [(li, int(i)) for i in torch.nonzero((col >> g) & 1).flatten()]
    owned = {}
    for g in range(G):
        if n > len(have[g]):
            sys.exit(f"--share can only shrink a mask: group {g} owns {len(have[g]):,} neurons, asked for {n:,}")
        for k in np.sort(rng.choice(len(have[g]), n, replace=False)):
            li, i = have[g][k]
            owned.setdefault(li, {}).setdefault(g, []).append(i)
    return neuron_mask(model, owned)


def subsample_weights(m, total, rng):
    """Keep exactly `total` of each group's weights: each tensor keeps its share of them (largest remainder),
    chosen uniformly at random within the tensor."""
    new = {n: torch.zeros_like(t) for n, t in m.items()}
    for g in range(G):
        bits = {n: (t >> g) & 1 for n, t in m.items()}
        counts = {n: int(b.sum()) for n, b in bits.items()}
        owned = sum(counts.values())
        if total > owned:
            sys.exit(f"--share can only shrink a mask: group {g} owns {owned:,} weights, asked for {total:,}")
        quota = {n: total * c // owned for n, c in counts.items()}
        rest = total - sum(quota.values())
        for n in sorted(counts, key=lambda n: -(total * counts[n] % owned))[:rest]:
            quota[n] += 1
        for n, b in bits.items():
            if quota[n]:
                pos = torch.nonzero(b).flatten().numpy()
                keep = torch.as_tensor(pos[rng.choice(len(pos), quota[n], replace=False)])
                new[n][keep] |= 1 << g
    return new


def skeleton():
    cfg = AutoConfig.from_pretrained(BASE_MODEL, revision=BASE_REV)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    assert (cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size, cfg.hidden_size) == (16, 16, 8192, 2048)
    assert sum(p.numel() for p in model.parameters()) == TOTAL
    return model


def authors_masks(model, src, entire_components):
    sys.path.insert(0, src)
    try:
        import wandb  # noqa: F401  (imported by the authors' utils.py)
    except ImportError:
        import types
        sys.modules["wandb"] = types.ModuleType("wandb")
    from create_mask import create_masks
    return create_masks(freeze_ratio=0.95, n_masks=G, model=model, seed=42, layers_to_skip=[14, 15],
                        components=["all"], exclude_components=["norm", "embed_tokens"],
                        entire_components=entire_components)


def mlp_names(li):
    p = f"model.layers.{li}.mlp."
    return p + "gate_proj.weight", p + "up_proj.weight", p + "down_proj.weight"


def neuron_mask(model, owned):
    """owned: {layer: {group: array of neuron indices}} -> mask with those whole neurons."""
    I, H = model.config.intermediate_size, model.config.hidden_size
    m = {n: torch.zeros(p.numel(), dtype=torch.int32) for n, p in model.named_parameters()}
    for li, per_group in owned.items():
        col = torch.zeros(I, dtype=torch.int32)
        for g, idx in per_group.items():
            col[torch.as_tensor(np.asarray(idx), dtype=torch.long)] |= 1 << g
        gate, up, down = mlp_names(li)
        m[gate] = col[:, None].expand(I, H).reshape(-1).clone()
        m[up] = col[:, None].expand(I, H).reshape(-1).clone()
        m[down] = col[None, :].expand(H, I).reshape(-1).clone()
    return m


def check(model, m, run, expect):
    shapes = {n: p.shape for n, p in model.named_parameters()}
    I, H = model.config.intermediate_size, model.config.hidden_size
    assert list(m) == list(shapes), "mask keys differ from the model's parameters (or their order)"
    for n, t in m.items():
        assert t.dtype == torch.int32 and t.dim() == 1 and t.numel() == shapes[n].numel(), n
        if not t.any():
            continue
        assert not (t & ~ALL6).any(), f"{n}: bits above 5"
        assert (sum((t >> g) & 1 for g in range(G)) <= 1).all(), f"{n}: a weight is in two groups"
        layer = int(n.split("layers.")[1].split(".")[0]) if "layers." in n else None
        assert "norm" not in n and "embed_tokens" not in n, f"{n} carries bits"
        if run == "run2":
            assert n == "lm_head.weight" or layer in range(14), f"{n} carries bits"
        else:
            assert n.endswith(("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")), f"{n} carries bits"
            assert layer in expect["layers"], f"{n} carries bits"
    share = {g: round(100 * sum(int(((t >> g) & 1).sum()) for t in m.values()) / TOTAL, 3) for g in range(G)}
    out = {"run": run, "share_of_model_pct": share}
    if run != "run2":
        per_layer = {}
        for li in range(16):
            gate, up, down = (m[x] for x in mlp_names(li))
            gate, up, down = gate.view(I, H), up.view(I, H), down.view(H, I)
            col = gate[:, 0]
            assert (gate == col[:, None]).all() and (up == col[:, None]).all() and (down == col[None, :]).all(), \
                f"layer {li}: a neuron is not whole"
            counts = [int(((col >> g) & 1).sum()) for g in range(G)]
            if any(counts):
                per_layer[li] = counts
        per_group = [sum(c[g] for c in per_layer.values()) for g in range(G)]
        assert per_group == expect["neurons_per_group"], (per_group, expect["neurons_per_group"])
        if "per_layer" in expect:
            assert per_layer == expect["per_layer"], (per_layer, expect["per_layer"])
        out |= {"neurons_per_group": per_group, "neurons_per_layer": {str(k): v for k, v in per_layer.items()}}
    elif "weights_per_group" in expect:
        per_group = [sum(int(((t >> g) & 1).sum()) for t in m.values()) for g in range(G)]
        assert per_group == [expect["weights_per_group"]] * G, per_group
        out["weights_per_group"] = per_group
    else:
        assert all(0.04 < share[g] / 100 < 0.06 for g in range(G)), share
    return out


def content_hash(m):
    h = hashlib.sha256()
    for n, t in m.items():
        h.update(n.encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", choices=["run2", "run6", "runB", "runC", "hybrid"])
    ap.add_argument("out")
    ap.add_argument("--authors-src", default=os.path.join(os.environ.get("AUTHORS_DIR", ""), "src"),
                    help="the authors' lacuna-develop/src (needed for run2 and run6; default $AUTHORS_DIR/src)")
    ap.add_argument("--layout", choices=["two", "three"], default="three", help="hybrid only")
    ap.add_argument("--fraction", type=float, default=None,
                    help="hybrid only: share of each owned layer's neurons (default 0.5; not with --share)")
    ap.add_argument("--share", default=None,
                    help="weights each trained group may update, as a %% of the model, or 'run6' (9,064 neurons, "
                         "3.7504%%). The same number of weights per group in every run; see --share above")
    ap.add_argument("--seed", type=int, default=0, help="hybrid, and the subsample with --share")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists. Refusing to overwrite.")
    if a.share is not None and a.fraction is not None:
        sys.exit("--share sets the neurons per layer; don't pass --fraction with it")
    fraction = 0.5 if a.fraction is None else a.fraction

    model = skeleton()
    I = model.config.intermediate_size
    groups = sorted(random.Random(0).sample(range(G), 3))
    assert groups == [0, 3, 5]
    n_share = share_neurons(a.share) if a.share is not None else None
    rng = np.random.default_rng(a.seed)

    if a.run in ("run2", "run6"):
        if not os.path.isfile(os.path.join(a.authors_src, "create_mask.py")):
            sys.exit(f"no create_mask.py in {a.authors_src!r}: pass --authors-src lacuna-develop/src or set AUTHORS_DIR")
        m = authors_masks(model, a.authors_src, entire_components=(a.run == "run6"))
        expect = {}
        if a.run == "run6":
            for n in m:
                if "self_attn" in n:
                    m[n].zero_()
            if n_share is not None and n_share != 9064:
                m = subsample_neurons(model, m, n_share, rng)
            expect = {"layers": set(range(14)), "neurons_per_group": [n_share or 9064] * G}
        elif n_share is not None:
            m = subsample_weights(m, n_share * NEURON_WEIGHTS, rng)
            expect = {"weights_per_group": n_share * NEURON_WEIGHTS}
    else:
        layout = LAYOUTS["two" if a.run == "runB" else "three" if a.run == "runC" else a.layout]
        owner = {li: g for g, ls in zip(groups, layout) for li in ls}
        if n_share is not None:
            k_of = {}
            for g, ls in zip(groups, layout):
                base, extra = divmod(n_share, len(ls))
                if base + (extra > 0) > I:
                    sys.exit(f"--share {a.share}: {n_share:,} neurons per group don't fit in {len(ls)} layers "
                             f"of {I:,}; at most {100 * len(ls) * I * NEURON_WEIGHTS / TOTAL:.3f}%")
                k_of |= {li: base + (j < extra) for j, li in enumerate(sorted(ls))}
        else:
            k = I if a.run in ("runB", "runC") else int(round(fraction * I))
            assert 0 < k <= I, "--fraction must be in (0, 1]"
            k_of = {li: k for li in owner}
        owned = {}
        for li in sorted(owner):
            k = k_of[li]
            idx = np.arange(I) if k == I else np.sort(rng.permutation(I)[:k])
            owned[li] = {owner[li]: idx}
        m = neuron_mask(model, owned)
        expect = {"layers": set(owner),
                  "neurons_per_group": [sum(k_of[li] for li in owner if owner[li] == g) for g in range(G)],
                  "per_layer": {li: [k_of[li] if g == owner[li] else 0 for g in range(G)] for li in sorted(owner)}}
        if a.run == "hybrid":
            expect["config"] = {"layout": a.layout, "seed": a.seed,
                                **({"share": a.share} if n_share else {"fraction": fraction, "neurons_per_layer": k_of[min(owner)]})}

    summary = check(model, m, a.run, expect)
    if "config" in expect:
        summary["hybrid"] = expect["config"]
    if n_share is not None:
        summary["share"] = {"arg": a.share, "neurons_per_group": n_share, "weights_per_group": n_share * NEURON_WEIGHTS,
                            "pct": round(100 * n_share * NEURON_WEIGHTS / TOTAL, 4), "seed": a.seed}
    summary["groups_with_bits"] = [g for g in range(G) if summary["share_of_model_pct"][g] > 0]
    summary["content_sha256"] = content_hash(m)
    want = EXPECTED_CONTENT.get(a.run) if n_share is None or (a.run == "run6" and n_share == 9064) else None
    if a.run == "hybrid" and n_share is None and (a.layout, fraction, a.seed) == ("three", 0.5, 0):
        want = HYBRID_DEFAULT_CONTENT
    if n_share is not None and a.seed == 0 and a.share == "run6" and a.run in SHARE_RUN6_CONTENT:
        want = SHARE_RUN6_CONTENT[a.run]
    if want and summary["content_sha256"] != want:
        sys.exit(f"content hash {summary['content_sha256']} differs from the expected {want}; nothing written")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(m, a.out)
    summary["file_sha256"] = file_sha(a.out)
    print(json.dumps(summary, indent=1))
    if want:
        print(f"content hash matches the expected {a.run} mask")
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    print("MASK_OK")


if __name__ == "__main__":
    main()
