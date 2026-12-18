"""17_hessian_mask, part 3: how much does the EK-FAC inverse of an MLP weight matrix mix weights? Plan: the test's LOG.md
(2026-12-12). CPU, Abhinav's fit of the retrained Neuron model.

  python hessian_mix.py fetch          residual-side factors, layers 0-13, about 0.7 GB by byte range
  python hessian_mix.py run [--layers 0 3 7 11 13]   -> out/mix.json
  python hessian_mix.py report         -> mix_report.md, mix.png, inverse_weight.png
"""
import argparse, json, os, sys, time

import numpy as np
import torch

import hessian as H

torch.set_num_threads(int(os.environ.get("CORR_THREADS", "10")))
OUT, TEST = H.OUT, H.TEST
# module -> (neuron-side matrix name in hessian.MATS, folder of the residual-side factor, which axis of W [out, in] is neurons)
MODS = {"gate_proj": ("G_gate", "activation_sharded", 0), "up_proj": ("G_up", "activation_sharded", 0), "down_proj": ("A_down", "gradient_sharded", 1)}
NS, SEED = 2000, 0


def cmd_fetch():
    rev = (OUT / "hf_commit.txt").read_text().strip()
    lay = lambda n: int(n.split(".")[1])                                              # noqa
    H.fetch("activation_sharded", lambda n: n.endswith(("mlp.gate_proj", "mlp.up_proj")) and lay(n) < 14, rev)
    H.fetch("gradient_sharded", lambda n: n.endswith("mlp.down_proj") and lay(n) < 14, rev)


def eig(M, stored):
    M = np.asarray(M, dtype=np.float64)
    M = (M + M.T) / 2
    w, Q = torch.linalg.eigh(torch.from_numpy(M))
    w, Q = w.numpy() / np.sqrt(H.N_TOKENS), Q.numpy()
    big = stored > 1e-6 * stored.max()
    assert stored[0] <= stored[-1] and (np.abs(w - stored)[big] / stored[big]).max() < 1e-3, "eigenvalues do not match the stored ones"
    return M, Q


def s4(M):
    """part 1's S4 on one factor: rank agreement of the damped inverse's diagonal with 1 / (diagonal + damping), off-diagonal size."""
    from scipy.stats import spearmanr
    d = np.diag(M).copy()
    lam = H.DAMP * d.mean()
    Mi = torch.linalg.inv(torch.from_numpy(M + lam * np.eye(len(M)))).numpy()
    di = np.diag(Mi).copy()
    I2 = Mi ** 2
    np.fill_diagonal(I2, 0.0)
    C = M / np.sqrt(np.outer(d, d))
    np.fill_diagonal(C, 0.0)
    return dict(inv_spearman=float(spearmanr(di, 1 / (d + lam)).statistic), inv_offdiag_over_diag=float(np.median(np.sqrt(I2.sum(1)) / di)),
                mean_c2=float((C ** 2).sum() / (len(M) * (len(M) - 1))), pr_over_dim=float(np.trace(M) ** 2 / (M ** 2).sum() / len(M)))


def one(mod, layer, cls):
    from scipy.stats import spearmanr
    mname, folder, nax = MODS[mod]
    name = f"layers.{layer}.mlp.{mod}"
    eg, ea = H.eigvals("g", name)[0], H.eigvals("a", name)[0]
    Mn = H.mat(mname, layer)
    Mr = H.load(folder, name)
    (Mg, QG), (Ma, QA) = (eig(Mn, eg), eig(Mr, ea)) if nax == 0 else (eig(Mr, eg), eig(Mn, ea))
    L = H.load("eigenvalue_correction_sharded", name).astype(np.float64)                 # [g, a]
    assert L.shape == (len(eg), len(ea))
    K = np.outer(np.clip(eg, 0, None), np.clip(ea, 0, None))
    res = dict(residual_side=s4(Ma if nax == 0 else Mg), n_out=len(eg), n_in=len(ea))
    g = np.random.default_rng(SEED + layer)
    masked = np.flatnonzero(cls < 6)
    free = np.flatnonzero(cls == 6)
    neu = np.concatenate([g.choice(masked, NS // 2), g.choice(free, NS // 2)])
    rdim = g.integers(0, 2048, NS)
    io, ii = (neu, rdim) if nax == 0 else (rdim, neu)                                 # W[out, in]
    QG2, QA2 = QG ** 2, QA ** 2
    for tag, E in (("ekfac", L), ("kfac", K)):
        lam = H.DAMP * E.mean()
        S = 1.0 / (E + lam)
        S2 = S ** 2
        A = QG2[io] @ S                                                               # [n, a_in]: sum_a QG[i,a]^2 S[a,b]
        self_ = np.einsum("nb,nb->n", A, QA2[ii])                                     # [H^-1]_(ij),(ij)
        tot = np.einsum("nb,nb->n", QG2[io] @ S2, QA2[ii])                            # squared norm of H^-1 e_ij
        row = np.einsum("nb,nb->n", A ** 2, QA2[ii])                                  # mass in row i (same output unit)
        B = QA2[ii] @ S.T                                                             # [n, a_out]
        col = np.einsum("na,na->n", B ** 2, QG2[io])                                  # mass in column j (same input unit)
        sh = dict(self=self_ ** 2 / tot, same_out=(row - self_ ** 2) / tot, same_in=(col - self_ ** 2) / tot)
        sh["elsewhere"] = 1 - sh["self"] - sh["same_out"] - sh["same_in"]
        r = {k: dict(all=float(np.median(v)), masked=float(np.median(v[:NS // 2])), free=float(np.median(v[NS // 2:])), mean=float(v.mean())) for k, v in sh.items()}
        r["self_times_damping"] = dict(masked=float(np.median(self_[:NS // 2]) * lam), free=float(np.median(self_[NS // 2:]) * lam))
        r["neuron_axis"] = "out" if nax == 0 else "in"
        # M3: a matrix with no structure
        t = torch.get_num_threads()
        D = torch.from_numpy(g.standard_normal((len(eg), len(ea))).astype(np.float32))
        tQG, tQA = torch.from_numpy(QG.astype(np.float32)), torch.from_numpy(QA.astype(np.float32))
        X = tQG @ ((tQG.T @ D @ tQA) * torch.from_numpy(S.astype(np.float32))) @ tQA.T
        dinv = torch.from_numpy((QG2 @ S @ QA2.T).astype(np.float32))                 # diagonal of the inverse, per weight
        a, b, c = X.abs().flatten(), D.abs().flatten(), (D * dinv).abs().flatten()
        k = len(a) // 10
        ta = torch.zeros(len(a), dtype=torch.bool); ta[a.topk(k).indices] = True
        ov = lambda z: float(ta[z.topk(k).indices].float().mean())                    # noqa
        sub = torch.from_numpy(g.choice(len(a), 500000, replace=False))
        r["gauss"] = dict(top10_overlap_with_D=ov(b), top10_overlap_with_diag_rescale=ov(c), top10_overlap_diag_rescale_with_D=float(
                              (lambda z1, z2: (torch.zeros(len(a), dtype=torch.bool).index_fill_(0, z1.topk(k).indices, True))[z2.topk(k).indices].float().mean())(c, b)),
                          spearman_with_D=float(spearmanr(a[sub].numpy(), b[sub].numpy()).statistic),
                          spearman_with_diag_rescale=float(spearmanr(a[sub].numpy(), c[sub].numpy()).statistic),
                          cosine_with_D=float((X * D).sum() / X.norm() / D.norm()))
        res[tag] = r
        del D, X, tQG, tQA
    return res


def cmd_run(layers):
    cls = np.load(H.UNITS / "units_run6.npz")["cls"].astype(np.int64)
    f = OUT / "mix.json"
    res = json.load(open(f)) if f.exists() else {}
    for layer in layers:
        for mod in MODS:
            key = f"{mod}.{layer}"
            if key in res:
                continue
            t = time.time()
            r = res[key] = one(mod, layer, cls[layer])
            e = r["ekfac"]
            print(f"{key:14s} residual side rho {r['residual_side']['inv_spearman']:.2f}  EK-FAC: stays on the weight {e['self']['all']:.3f}, same out {e['same_out']['all']:.3f}, "
                  f"same in {e['same_in']['all']:.3f}, elsewhere {e['elsewhere']['all']:.3f}; Gaussian D top-10% overlap with |D| {e['gauss']['top10_overlap_with_D']:.2f}, "
                  f"with diagonal rescale {e['gauss']['top10_overlap_with_diag_rescale']:.2f}, cosine {e['gauss']['cosine_with_D']:.2f}  {time.time() - t:.0f}s", flush=True)
            json.dump(res, open(f, "w"), indent=1)


def cmd_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = json.load(open(OUT / "mix.json"))
    lines = ["# 17_hessian_mask part 3: how much the inverse mixes weights (built by `hessian_mix.py report`)", "",
             "Medians over 2,000 single weights per module and layer. Chance for a top-10% overlap: 0.10.", ""]
    for tag, nm in (("ekfac", "EK-FAC"), ("kfac", "K-FAC")):
        lines += [f"## {nm}", "", "| Module | Layer | Stays on the weight | masked / no-mask neuron | Same neuron, other weights | Same residual dimension, other weights | Elsewhere | "
                  "Gaussian D: top 10% in common with \\|D\\| | with \\|D × diag(H⁻¹)\\| | rank corr. with \\|D\\| | with diag. rescale | cosine with D |", "|" + "---|" * 12]
        for key in sorted(R, key=lambda k: (k.split(".")[0], int(k.split(".")[1]))):
            mod, layer = key.split(".")
            e = R[key][tag]
            sn, sr = ("same_out", "same_in") if e["neuron_axis"] == "out" else ("same_in", "same_out")
            gq = e["gauss"]
            lines.append(f"| {mod} | {layer} | {e['self']['all']:.3f} | {e['self']['masked']:.3f} / {e['self']['free']:.3f} | {e[sn]['all']:.3f} | {e[sr]['all']:.3f} | {e['elsewhere']['all']:.3f} | "
                         f"{gq['top10_overlap_with_D']:.2f} | {gq['top10_overlap_with_diag_rescale']:.2f} | {gq['spearman_with_D']:.2f} | {gq['spearman_with_diag_rescale']:.2f} | {gq['cosine_with_D']:.2f} |")
        lines.append("")
    lines += ["## Residual-side factors (part 1's S4)", "", "| Module | Layer | Rank agreement of the damped inverse's diagonal with 1 / (diagonal + damping) | Off-diagonal over diagonal of the inverse | Mean C² off the diagonal |", "|---|---|---|---|---|"]
    for key in sorted(R, key=lambda k: (k.split(".")[0], int(k.split(".")[1]))):
        s = R[key]["residual_side"]
        lines.append(f"| {key.split('.')[0]} | {key.split('.')[1]} | {s['inv_spearman']:.2f} | {s['inv_offdiag_over_diag']:.2f} | {s['mean_c2']:.3f} |")
    (TEST / "mix_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    col = {"gate_proj": "#d62728", "up_proj": "#2ca02c", "down_proj": "#1f77b4"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, mod in zip(axs, MODS):
        ks = sorted((k for k in R if k.startswith(mod)), key=lambda k: int(k.split(".")[1]))
        x = np.arange(len(ks))
        e = [R[k]["ekfac"] for k in ks]
        sn, sr = ("same_out", "same_in") if e[0]["neuron_axis"] == "out" else ("same_in", "same_out")
        parts = [("on the weight itself", [v["self"]["mean"] for v in e], "#222222"), ("same neuron, other weights", [v[sn]["mean"] for v in e], col[mod]),
                 ("same residual dimension", [v[sr]["mean"] for v in e], "#bbbbbb"), ("elsewhere in the matrix", [v["elsewhere"]["mean"] for v in e], "#eeeeee")]
        bot = np.zeros(len(ks))
        for lab, v, c in parts:
            ax.bar(x, v, bottom=bot, color=c, label=lab, edgecolor="white", lw=0.5)
            bot += np.array(v)
        ax.set_xticks(x); ax.set_xticklabels([k.split(".")[1] for k in ks]); ax.set_xlabel("layer"); ax.set_title(mod.replace("_proj", " projection"), fontsize=10)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    axs[0].set_ylabel("share of the squared mass of H⁻¹ applied to one weight")
    fig.suptitle("Neuron (retrain), EK-FAC inverse: where one weight's gradient goes (mean over 2,000 weights)", fontsize=10); fig.tight_layout()
    fig.savefig(TEST / "mix.png", dpi=150); plt.close(fig)
    # inverse weight per neuron class, from part 2
    S = {m: json.load(open(OUT / f"corr_stats_{m}.json")) for m in ("G_gate", "G_up", "A_down")}
    nm = {"G_gate": "gate projection", "G_up": "up projection", "A_down": "down projection"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, m in zip(axs, S):
        x = np.arange(14)
        ax.plot(x, [S[m][str(l)]["e4_uc_free"] for l in x], "o-", color="#888888", label="neurons in no mask", ms=4)
        ax.plot(x, [S[m][str(l)]["e4_uc_masked"] for l in x], "o-", color="#d62728", label="masked neurons", ms=4)
        ax.fill_between(x, [S[m][str(l)]["e4_uc_masked"] for l in x], [S[m][str(l)]["e4_uc_free"] for l in x], color="#d62728", alpha=0.12, lw=0)
        ax.set_title(nm[m], fontsize=10); ax.set_xlabel("layer"); ax.set_ylim(0, 0.55); ax.legend(fontsize=8, frameon=False)
    axs[0].set_ylabel("EK-FAC inverse weight on a neuron's weights\n(1 = no shrinking; median over neurons)")
    fig.suptitle("Neuron (retrain): the damped EK-FAC inverse shrinks masked neurons more than neurons in no mask", fontsize=10); fig.tight_layout()
    fig.savefig(TEST / "inverse_weight.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--layers", nargs="+", type=int, default=[0, 3, 7, 11, 13])
    a = ap.parse_args()
    if a.cmd == "fetch":
        cmd_fetch()
    elif a.cmd == "run":
        cmd_run(a.layers)
    elif a.cmd == "report":
        cmd_report()
    else:
        sys.exit(__doc__)
