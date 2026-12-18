"""Unit classes of every MLP neuron, from the mentor's mask.pt. CPU only. Spec: attribution/results_1b/01_units/SPEC.md.

    set -a && source .env >/dev/null 2>&1 && set +a
    python attribution/lab1b/build_units.py
"""
import json
import os
import sys

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from common import COMMIT, NAMES, NONE, REPO, RES, TRAINED, WEB, sha

OUT = RES / "01_units" / "out"
L, FF, D = 16, 8192, 2048


def stop(msg):
    print("CHECK FAILED:", msg, flush=True)
    sys.exit(1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = os.environ.get("HF_TOKEN")
    summary = {}
    for run in ("hybrid", "runC", "runB", "run6"):
        mask = torch.load(hf_hub_download(REPO, f"{run}/mask.pt", token=tok, revision=COMMIT), map_location="cpu", mmap=True)
        meta = json.load(open(hf_hub_download(REPO, f"{run}/mask.json", token=tok, revision=COMMIT)))
        # U1: bits only on MLP matrices
        other = {k: int((mask[k] != 0).sum()) for k in mask if ".mlp." not in k}
        bad = {k: v for k, v in other.items() if v}
        if bad:
            stop(f"U1 {run}: mask bits outside the MLPs: {list(bad)[:5]}")
        cls = np.full((L, FF), NONE, np.int8)
        whole = True
        for l in range(L):
            g = mask[f"model.layers.{l}.mlp.gate_proj.weight"].view(FF, D)
            u = mask[f"model.layers.{l}.mlp.up_proj.weight"].view(FF, D)
            d = mask[f"model.layers.{l}.mlp.down_proj.weight"].view(D, FF)
            # U2: a neuron's gate row, up row and down column carry the same single value on every weight
            gv, uv, dv = g[:, 0], u[:, 0], d[0, :]
            if not ((g == gv[:, None]).all() and (u == uv[:, None]).all() and (d == dv[None, :]).all() and (gv == uv).all() and (gv == dv).all()):
                whole = False
                stop(f"U2 {run} layer {l}: mask bits are not whole neurons (gate row, up row, down column)")
            v = gv.numpy().astype(np.int64)
            # the value is a bit field: bit g set = group g
            nb = np.array([bin(int(x)).count("1") for x in np.unique(v)])
            if nb.max() > 1:
                stop(f"U2 {run} layer {l}: a neuron belongs to more than one group (values {np.unique(v)})")
            for grp in range(6):
                cls[l][v == (1 << grp)] = grp
            if (v != 0).any() and (v == 0).any():
                cls[l][v == 0] = WEB                      # masked layer, neuron in no group's mask
        # U3: counts against mask.json
        npl = {int(k): v for k, v in meta["neurons_per_layer"].items()}
        mine = {l: [int((cls[l] == g).sum()) for g in range(6)] for l in range(L)}
        for l in range(L):
            if mine[l] != npl.get(l, [0] * 6):
                stop(f"U3 {run} layer {l}: counts {mine[l]} differ from mask.json {npl.get(l)}")
        per_group = [int((cls == g).sum()) for g in range(6)]
        if per_group != meta["neurons_per_group"]:
            stop(f"U3 {run}: neurons per group {per_group} differ from mask.json {meta['neurons_per_group']}")
        # U4: groups with bits are the trained groups
        with_bits = [g for g in range(6) if per_group[g]]
        if with_bits != TRAINED[run] or meta.get("groups_with_bits", with_bits) != with_bits:
            stop(f"U4 {run}: groups with bits {with_bits}, expected {TRAINED[run]}")
        np.savez_compressed(OUT / f"units_{run}.npz", cls=cls)
        layers = {g: sorted(int(l) for l in range(L) if (cls[l] == g).any()) for g in with_bits}
        summary[run] = dict(model=NAMES[run], neurons_per_group=per_group, web_only_in_masked_layers=int((cls == WEB).sum()), no_mask=int((cls == NONE).sum()),
                            layers_per_group=layers, web_only_per_layer={int(l): int((cls[l] == WEB).sum()) for l in range(L) if (cls[l] == WEB).any()},
                            attention_bits=0, whole_neurons=whole, mask_json_content_sha256=meta.get("content_sha256"), mask_pt_file_sha256=meta.get("file_sha256"))
        print(f"{NAMES[run]:8s} ({run}): U1-U4 passed. Neurons per group {per_group}; web-only neurons in masked layers {summary[run]['web_only_in_masked_layers']:,}; "
              f"in no mask {summary[run]['no_mask']:,}; layers per group {layers}", flush=True)
        del mask
    files = sorted(p for p in OUT.iterdir() if p.name != "manifest.json")
    json.dump(dict(repo=REPO, commit=COMMIT, runs=summary, sha256={p.name: sha(p) for p in files}), open(OUT / "manifest.json", "w"), indent=1)
    print("saved", [p.name for p in files], flush=True)


if __name__ == "__main__":
    main()
