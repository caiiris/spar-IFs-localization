"""Achinav's per-weight EK-FAC localization (ekfac_per_parameter_scores.py +
mask_auroc.py) on one of our models, plus a neuron-level version.

For group g, weight p gets
    r[g, p] = (H^-1 dbar_g)[p] * qbar_g[p],
with dbar_g the mean gradient of group g's prose documents and qbar_g the mean
raw gradient of its memorized ek96 queries. Summed over p, r[g] is the mean
EK-FAC score of g's documents against g's memorized queries, which is checked
against the ek96 score tables.

Steps, each skipped if its output exists:
1. split the prose index by group; `bergson reduce` (mean, no projection)
   per group, as Achinav's run_group_reduce.sh;
2. stack the six means and apply the damped inverse Hessian
   (bergson.hessians.apply_hessian), as ekfac_per_parameter_scores.py;
3. r[g] = u_g * qbar_g, per matrix, with the check;
4. Achinav's mask_auroc.py on r (signed, |r|, and both as within-matrix
   ranks) against each group's mask, over layers 0-13 and all layers;
5. neurons: a neuron of layer L is row n of gate_proj and up_proj and column
   n of down_proj. Its score is the sum of |r| over those weights; its label
   for group g is whether g's mask covers it. AUROC per group over the MLP
   neurons of layers 0-13, pooled and within each layer. In run 6 this is the
   test at the mask's own grain; in B and C it reduces to which layers.

Large intermediates live on local disk; summaries on /mnt/ssd-1.

    CUDA_VISIBLE_DEVICES=0,...,7 python per_weight.py NAME
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from sklearn.metrics import roc_auc_score

A = Path("/mnt/ssd-1/iris_runs/lacuna/attribution")
LOCAL = Path.home() / "lacuna" / "attribution_local"
BERGSON = Path.home() / "lacuna" / "attribution_venv" / "bin" / "bergson"
PY = Path.home() / "lacuna" / "attribution_venv" / "bin" / "python"
ACHINAV = A / "bergson-loc" / "experiments" / "lacuna"
MODELS = {
    "run6": Path.home() / "lacuna/training-runs/cpt1B_complete48_qafmt_mlponly",
    "runB": Path.home() / "lacuna/local_runs/cpt1B_complete48_qafmt_twolayer_L8to13",
    "runC": Path.home() / "lacuna/local_runs/cpt1B_complete48_qafmt_threelayer_L5to13",
}
CKPT = {"run6": "instruction_tuned_one_space", "runB": "instruction_tuned_one_space_groups035",
        "runC": "instruction_tuned_one_space_groups035"}


def load_store(path):
    info = json.loads((Path(path) / "info.json").read_text())
    dtype = np.dtype(info.get("base_dtype") or np.dtype(info["dtype"]["formats"][0]).base)
    sizes = info["grad_sizes"]
    g = np.memmap(Path(path) / "gradients.bin", dtype=dtype, mode="r", shape=(info["num_grads"], sum(sizes.values())))
    return g, sizes


def offsets(sizes):
    out, lo = {}, 0
    for n, s in sizes.items():
        out[n] = (lo, lo + s)
        lo += s
    return out


def run(cmd, **kw):
    print(" ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def main():
    name = sys.argv[1]
    model = MODELS[name] / CKPT[name]
    work = LOCAL / name / "per_weight"
    out = A / "per_weight" / name
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    nproc = len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(","))

    # 1. per-group mean document gradients
    by_group = A / "index" / "by_group" / "prose"
    prose = load_from_disk(str(A / "index" / "prose_tokens"))
    groups = np.array(prose["group_id"])
    for g in range(6):
        if not (by_group / f"group_{g}").exists():
            prose.select(np.flatnonzero(groups == g)).save_to_disk(str(by_group / f"group_{g}"))
        if not (work / "reduce" / f"prose_{g}").exists():
            run([BERGSON, "reduce", work / "reduce" / f"prose_{g}", "--model", model,
                 "--dataset", by_group / f"group_{g}", "--precision", "fp32", "--use_tf32_matmuls", "true",
                 "--loss_reduction", "sum", "--projection_dim", "0", "--token_batch_size", "1024",
                 "--max_batch_size", "16", "--aggregation", "mean", "--nproc_per_node", nproc])

    # 2. stack and precondition
    rows = [f"prose_{g}" for g in range(6)]
    doc_means = work / "doc_means"
    if not doc_means.exists():
        infos = [json.loads((work / "reduce" / r / "info.json").read_text()) for r in rows]
        sizes = infos[0]["grad_sizes"]
        tmp = work / "doc_means.part"
        tmp.mkdir(exist_ok=True)
        mm = np.memmap(tmp / "gradients.bin", np.float32, "w+", shape=(6, sum(sizes.values())))
        for i, r in enumerate(rows):
            mm[i] = load_store(work / "reduce" / r)[0][0]
        mm.flush()
        (tmp / "info.json").write_text(json.dumps(dict(infos[0], num_grads=6, num_items=6, rows=rows), indent=2))
        tmp.rename(doc_means)
    u_dir = work / "doc_means_kfac"
    if not (u_dir / "done").exists():
        if u_dir.exists():
            u_dir.rename(work / f"doc_means_kfac.failed_{len(list(work.glob('doc_means_kfac.failed_*')))}")
        # apply_hessian runs one rank per visible GPU and needs exactly one rank per Hessian shard
        n_shards = len(list((A / "hessian" / name / "eigen_activation_sharded").glob("shard_*.safetensors")))
        gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[:n_shards]
        run([PY, "-m", "bergson.hessians.apply_hessian", "--hessian_method_path", A / "hessian" / name,
             "--gradient_path", doc_means, "--run_path", u_dir, "--ev_correction", "true"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus)))
        (u_dir / "done").touch()

    # 3. r = u * qbar, with the check against the ek96 scores
    qs = LOCAL / name / "query_sums"
    counts = json.loads((qs / "counts.json").read_text())["n"]
    q_sizes = json.loads((qs / "info.json").read_text())["grad_sizes"]
    q_off = offsets(q_sizes)
    u, u_sizes = load_store(u_dir)
    u_off = offsets(u_sizes)
    total = sum(q_sizes.values())
    queries = pd.read_csv(A / "queries" / f"{name}_ek96" / "queries.csv", keep_default_na=False)
    chunks = sorted((A / "scores" / name / "ekfac96").glob("chunk*"))
    sys.path.insert(0, str(Path(__file__).parent))
    from analyze import load_chunks
    ek = load_chunks([c / "prose" for c in chunks])
    info, max_abs = {"grad_sizes": q_sizes}, 0.0
    (work / "scores").mkdir(exist_ok=True)
    for g in range(6):
        if str(g) not in counts:
            continue
        rpath = work / "scores" / f"prose_{g}.bin"
        qbar = np.load(qs / f"sum_g{g}.npy", mmap_mode="r")
        r = np.memmap(rpath, np.float32, "w+", shape=(total,))
        per_matrix = {}
        for m, (lo, hi) in q_off.items():
            ulo, uhi = u_off[m]
            r[lo:hi] = u[g, ulo:uhi] * (qbar[lo:hi] / counts[str(g)])
            per_matrix[m] = float(r[lo:hi].sum(dtype=np.float64))
        r.flush()
        max_abs = max(max_abs, float(np.abs(r).max()))
        cols = np.flatnonzero((queries.group_id == g).to_numpy() & queries.memorized.to_numpy())
        expected = float(ek[groups == g][:, cols].mean())
        got = sum(per_matrix.values())
        info[f"prose_{g}"] = {"n_queries": int(counts[str(g)]), "sum": got, "ekfac_mean": expected,
                              "rel_diff": abs(got - expected) / abs(expected), "per_matrix": per_matrix}
        print(f"group {g}: sum r {got:.6g}, mean EK-FAC score {expected:.6g}, rel diff {info[f'prose_{g}']['rel_diff']:.2e}", flush=True)
    (work / "scores" / "info.json").write_text(json.dumps(info, indent=1))
    (out / "check.json").write_text(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_matrix"}
                                                for k, v in info.items() if k != "grad_sizes"}, indent=1))

    # 4. Achinav's mask_auroc.py, with a mask that has an entry for every scored matrix
    mask = torch.load(MODELS[name] / "mask.pt", map_location="cpu")
    full_mask = work / "mask_full.pt"
    if not full_mask.exists():
        full = {}
        for m in q_sizes:
            key = f"model.{m}.weight"
            full[key] = mask[key].to(torch.uint8) if key in mask else torch.zeros(int(q_sizes[m]), dtype=torch.uint8)
        torch.save(full, full_mask)
    groups_scored = [g for g in range(6) if str(g) in counts]
    if not (out / "mask_auroc" / "summary.csv").exists():
        log_hi = float(np.ceil(np.log10(max_abs)) + 1)
        env = dict(os.environ, LACUNA_DATA=str(work), LACUNA_MODEL=str(model))
        run([PY, ACHINAV / "mask_auroc.py", "--scores", work / "scores", "--mask", full_mask,
             "--out", out / "mask_auroc", "--indexes", "prose", "--log_hi", log_hi], cwd=ACHINAV, env=env)

    # 5. neurons
    rows_out = []
    for g in groups_scored:
        r = np.memmap(work / "scores" / f"prose_{g}.bin", np.float32, "r", shape=(total,))
        score, label, layer_of = [], [], []
        for L in range(14):
            parts = {}
            for kind in ("gate_proj", "up_proj", "down_proj"):
                m = f"layers.{L}.mlp.{kind}"
                lo, hi = q_off[m]
                shape = (8192, 2048) if kind != "down_proj" else (2048, 8192)
                w = np.abs(np.asarray(r[lo:hi]).reshape(shape))
                bits = mask.get(f"model.{m}.weight")
                bits = (bits.numpy().reshape(shape) >> g) & 1 if bits is not None else np.zeros(shape, np.uint8)
                parts[kind] = (w.sum(1), bits.any(1)) if kind != "down_proj" else (w.sum(0), bits.any(0))
            score.append(sum(p[0] for p in parts.values()))
            label.append(parts["gate_proj"][1] | parts["up_proj"][1] | parts["down_proj"][1])
            layer_of.append(np.full(8192, L))
        s, lab, lay = np.concatenate(score), np.concatenate(label), np.concatenate(layer_of)
        pooled = roc_auc_score(lab, s) if 0 < lab.sum() < len(lab) else np.nan
        within = [roc_auc_score(lab[lay == L], s[lay == L]) for L in range(14)
                  if 0 < lab[lay == L].sum() < (lay == L).sum()]
        rows_out.append({"group": g, "mask_neurons": int(lab.sum()), "auroc_pooled": pooled,
                         "auroc_within_layer_mean": float(np.mean(within)) if within else np.nan,
                         "layers_with_mixed_labels": len(within),
                         "top1pct_precision": float(lab[np.argsort(-s)[: len(s) // 100]].mean()),
                         "mask_fraction": float(lab.mean())})
        print(rows_out[-1], flush=True)
    pd.DataFrame(rows_out).to_csv(out / "neuron_auroc.csv", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
