"""Read pw_rerun.py's variants: the run 6 neuron test for every step switch,
the check against Abhinav's export, and the B/C contrast fixed in RESULTS.md.

    python pw_variants.py run6 pw/rerun_run6 [pw/run6/neuron_factors.npz]
    python pw_variants.py runB pw/rerun_runB [pw/runB/neuron_factors.npz]
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

KINDS = ["gate", "up", "down"]
TRAINED = (0, 3, 5)


def auroc(score, pos):
    r = rankdata(score)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def neuron_test(z, own, key="abs_r", kinds=(0, 1, 2), sign=1.0):
    """His test: group g's own neurons vs other groups' owned neurons, layers 0-13."""
    sel = own[:14] >= 0
    out = []
    for g in range(6):
        s = sign * sum(z[key][g, :14, k] for k in kinds)
        out.append(auroc(s[sel], (own[:14] == g)[sel]))
    return out


def run6(root, ref, own):
    var = {p.stem: dict(np.load(p)) for p in sorted((root / "variants").glob("*__*.npz"))}
    rows = {}
    for name, z in var.items():
        r = {}
        r["abs_r, all"] = neuron_test(z, own)
        for k, kind in enumerate(KINDS):
            r[f"abs_r, {kind}"] = neuron_test(z, own, kinds=(k,))
        r["signed_r, all"] = neuron_test(z, own, "signed_r")
        r["u2, all"] = neuron_test(z, own, "u2")
        r["d2, all"] = neuron_test(z, own, "d2")
        r["q2, all"] = neuron_test(z, own, "q2")
        gain = {k: z["u2"][:, :, k] / (z["d2"][:, :, k] + 1e-30) for k in range(3)}
        r["gain u2/d2, gate"] = neuron_test({"x": np.stack([gain[0]] * 3, 2)}, own, "x", kinds=(0,))
        r["gain u2/d2, down"] = neuron_test({"x": np.stack([gain[2]] * 3, 2)}, own, "x", kinds=(2,))
        rows[name] = r
    print("== run 6, his neuron test (own vs other groups' owned neurons, layers 0-13), min..max over 6 groups")
    keys = list(next(iter(rows.values())).keys())
    for name, r in rows.items():
        print(f"  {name}")
        for k in keys:
            print(f"     {k:20s} {min(r[k]):.3f}..{max(r[k]):.3f}  " + " ".join(f"{x:.2f}" for x in r[k]))
    check = {}
    if ref is not None:
        z = var["ekfac__sum"]
        print("== check against his export: Spearman over neurons, per matrix (group 0, layers 0-13), and his AUROC vs ours")
        for key in ["d2", "q2", "u2", "abs_r"]:
            sp = [spearmanr(ref[key][0, :14, k].ravel(), z[key][0, :14, k].ravel())[0] for k in range(3)]
            check[key] = sp
            print(f"  {key:6s} " + " ".join(f"{kind} {s:.3f}" for kind, s in zip(KINDS, sp)))
        print("  his abs_r test:", " ".join(f"{x:.3f}" for x in neuron_test(ref, own)))
        print("  ours         :", " ".join(f"{x:.3f}" for x in neuron_test(z, own)))
    ws = root / "variants" / "weight_sample.npz"
    wres = {}
    if ws.exists():
        w = np.load(ws)
        print("== single weights (20k sampled per matrix, layers 0-13): AUROC of g's weights vs other groups' masked weights")
        return rows, check, w
    return rows, check, None


def weight_test(w, mask_bits):
    """mask_bits[name] -> int array of the bitfield at the sampled positions."""
    out = {}
    for p in ("raw", "ekfac"):
        for sgn in ("abs", "signed"):
            a = []
            for g in range(6):
                s, lab = [], []
                for L in range(14):
                    for k in ("gate_proj", "up_proj", "down_proj"):
                        name = f"model.layers.{L}.mlp.{k}"
                        bits = mask_bits[name]
                        keep = bits != 0
                        r = w[f"{p}|{name}"][g][keep]
                        s.append(np.abs(r) if sgn == "abs" else r)
                        lab.append(((bits[keep] >> g) & 1).astype(bool))
                s, lab = np.concatenate(s), np.concatenate(lab)
                a.append(auroc(s, lab) if 0 < lab.sum() < len(lab) else np.nan)
            out[f"{p}, {sgn}"] = a
            print(f"  {p:6s} {sgn:7s} " + " ".join(f"{x:.3f}" for x in a))
    return out


def layered(z, own, key):
    """B/C contrast fixed in RESULTS.md (2026-11-11)."""
    ol = {L: int(own[L][0]) for L in range(16) if own[L][0] >= 0}
    signed = key in ("signed_r", "dq")
    res = {}
    for k, kind in enumerate(KINDS):
        m = {h: z[key][h, :, k].mean(-1) for h in TRAINED}  # [16]
        if signed:
            lev = {h: m[h] / np.abs(z[key][h, :, k]).mean() for h in TRAINED}
        else:
            lev = {h: np.log(m[h]) - np.log(m[h]).mean() for h in TRAINED}
        layers = sorted(ol)

        def contrast(assign):
            return np.array([lev[g][L] - np.mean([lev[h][L] for h in TRAINED if h != g]) for L, g in zip(layers, assign)])

        c = contrast([ol[L] for L in layers])
        stat = np.median(c)
        null = np.array([np.median(contrast(a)) for a in itertools.product(TRAINED, repeat=len(layers))])
        res[kind] = {"median": float(stat), "owner_low": int((c < 0).sum()), "n": len(layers),
                     "p_low": float((null <= stat).mean()), "c": c.round(3).tolist()}
    return res


def bc(root, own, ref):
    out = {}
    srcs = {}
    if (root / "variants").exists():
        srcs = {p.stem: dict(np.load(p)) for p in sorted((root / "variants").glob("*__*.npz"))}
    if ref is not None:
        srcs["his_export"] = ref
    for name, z in srcs.items():
        print(f"== {name}: owner contrast (log, group level over all 16 layers removed); median, owner-low count, exact p")
        out[name] = {}
        for key in ["abs_r", "d2", "u2", "q2", "signed_r", "dq"]:
            r = layered(z, own, key)
            out[name][key] = r
            print(f"  {key:8s} " + "  ".join(f"{k} {v['median']:+.2f} {v['owner_low']}/{v['n']} p={v['p_low']:.3f}" for k, v in r.items()))
    return out


if __name__ == "__main__":
    run, root = sys.argv[1], Path(sys.argv[2])
    ref = dict(np.load(sys.argv[3])) if len(sys.argv) > 3 else None
    own = np.load(f"e1_{run}.npz")["owner"]
    summary = {}
    if run == "run6":
        rows, check, w = run6(root, ref, own)
        summary = {"neuron": rows, "check": check}
        if w is not None:
            import torch
            mask = torch.load("/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_mlponly/mask.pt", map_location="cpu")
            bits = {}
            for L in range(14):
                for k in ("gate_proj", "up_proj", "down_proj"):
                    name = f"model.layers.{L}.mlp.{k}"
                    bits[name] = mask[f"{name}.weight"].numpy()[w[f"idx|{name}"]]
            summary["weights"] = weight_test(w, bits)
    else:
        summary = bc(root, own, ref)
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
