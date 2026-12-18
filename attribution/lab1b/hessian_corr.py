"""17_hessian_mask, part 2: the S1 to S4 tests on the neuron-side matrix with EK-FAC's corrected eigenvalues.
Spec: results_1b/17_hessian_mask/SPEC_corrected.md. CPU only, cache only (no download).

  python hessian_corr.py selftest
  python hessian_corr.py checks                         K5, K6 on all 42 matrices -> out/corr_checks.json
  python hessian_corr.py run --mats G_gate [--layers ...]   -> out/corr_stats_<mat>.json
  python hessian_corr.py report                         -> out/corr_summary.json, corr_report.md, corr_*.png
"""
import argparse, json, os, sys, time

import numpy as np
import torch

import hessian as H

torch.set_num_threads(int(os.environ.get("CORR_THREADS", "4")))
OUT, TEST = H.OUT, H.TEST
SIDE = {"A_down": ("a", "down_proj", 1), "G_gate": ("g", "gate_proj", 0), "G_up": ("g", "up_proj", 0)}   # eig side, module, Λ axis of neurons
STABLE = 1e-5


def pieces(m, layer):
    """eigenvectors of the cached factor in the stored order, stored eigenvalues of both sides, Λ, and K5/K6."""
    side, proj, ax = SIDE[m]
    name = f"layers.{layer}.mlp.{proj}"
    M = H.mat(m, layer).astype(np.float64)
    M = (M + M.T) / 2
    w, Q = torch.linalg.eigh(torch.from_numpy(M))
    w, Q = w.numpy(), Q.numpy()                                             # ascending
    e = H.eigvals(side, name)[0]
    e_other = H.eigvals("a" if side == "g" else "g", name)[0]
    asc = bool(e[0] <= e[-1])
    if not asc:
        w, Q = w[::-1].copy(), Q[:, ::-1].copy()
    ws = w / np.sqrt(H.N_TOKENS)
    big = e > 1e-6 * e.max()
    k5 = dict(stored_ascending=asc, monotone=bool(np.all(np.diff(e) >= 0) if asc else np.all(np.diff(e) <= 0)),
              n_big=int(big.sum()), max_rel_big=float((np.abs(ws - e)[big] / e[big]).max()),
              max_abs_over_top=float(np.abs(ws - e).max() / e.max()))
    k5["ok"] = bool(k5["monotone"] and k5["max_rel_big"] < 1e-3)
    L = H.load("eigenvalue_correction_sharded", name).astype(np.float64)
    eg, ea = (e, e_other) if side == "g" else (e_other, e)
    from scipy.stats import spearmanr
    k6 = dict(shape=list(L.shape), expected=[len(eg), len(ea)])
    if list(L.shape) == [len(eg), len(ea)]:
        r = L.sum(1 - ax)
        ro = L.sum(ax)
        k6.update(rho_in_order=float(spearmanr(r, e).statistic), rho_reversed=float(spearmanr(r[::-1], e).statistic),
                  rho_other_side=float(spearmanr(ro, e_other).statistic), min_lambda=float(L.min()))
        k6["ok"] = bool(k6["rho_in_order"] > 0.5 and k6["rho_in_order"] > k6["rho_reversed"])
    else:
        r, k6["ok"] = None, False
    return dict(M=M, Q=Q, w=e, w_other=e_other, L=L, r=r, ax=ax, k5=k5, k6=k6)


def extras(p, cls):
    """E2 to E4 for one layer and matrix."""
    from scipy.stats import spearmanr
    Q, w, wo, L, r, ax = p["Q"], np.clip(p["w"], 0, None), np.clip(p["w_other"], 0, None), p["L"], p["r"], p["ax"]
    masked = cls < 6
    res = {}
    # E2
    rn, wn = r / r.sum(), w / w.sum()
    top = w >= np.quantile(w, 0.99)
    ok = (wn > 0) & (rn > 0)
    lr = np.log(rn[ok] / wn[ok])
    res["e2_spearman"] = float(spearmanr(r, w).statistic)
    res["e2_logratio_top1pct"] = float(np.median(np.log(rn[top] / wn[top])))
    res["e2_logratio_rest"] = float(np.median(lr[~top[ok]]))
    res["e2_top1pct_share_w"], res["e2_top1pct_share_r"] = float(wn[top].sum()), float(rn[top].sum())
    # E3
    Q2 = Q ** 2
    dc, dk = Q2 @ r, np.diag(p["M"]).copy()
    dc, dk = dc / dc.sum(), dk / dk.sum()
    q = dc / dk
    res["e3_ratio_masked"], res["e3_ratio_free"] = float(np.median(q[masked])), float(np.median(q[~masked]))
    res["e3_diag_ratio_k"] = float(np.median(dk[masked]) / np.median(dk[~masked]))
    res["e3_diag_ratio_c"] = float(np.median(dc[masked]) / np.median(dc[~masked]))
    res["e3_diag_auroc_k"], res["e3_diag_auroc_c"] = H.auroc(dk[masked], dk[~masked]), H.auroc(dc[masked], dc[~masked])
    gm = np.array([np.median(q[cls == g]) for g in range(6)])
    res["e3_group_over_mean"] = (gm / gm.mean()).tolist()
    # E4
    lam = H.DAMP * L.mean()
    sc = (1.0 / (L + lam)).mean(1 - ax)                                         # per neuron-side direction
    K = np.outer(w, wo) if ax == 0 else np.outer(wo, w)
    lamk = H.DAMP * K.mean()
    sk = (1.0 / (K + lamk)).mean(1 - ax)
    uc, uk = (Q2 @ sc) * lam, (Q2 @ sk) * lamk                                  # in units of 1 / damping: 1 = no curvature seen
    res["e4_uc_masked"], res["e4_uc_free"] = float(np.median(uc[masked])), float(np.median(uc[~masked]))
    res["e4_uk_masked"], res["e4_uk_free"] = float(np.median(uk[masked])), float(np.median(uk[~masked]))
    res["e4_auroc_free_c"], res["e4_auroc_free_k"] = H.auroc(uc[~masked], uc[masked]), H.auroc(uk[~masked], uk[masked])
    res["e4_spearman_c_k"] = float(spearmanr(uc, uk).statistic)
    res["e4_spearman_c_invdiag"] = float(spearmanr(uc, 1 / dc).statistic)
    for nm, u in (("c", uc), ("k", uk)):
        gm = np.array([np.median(u[cls == g]) for g in range(6)])
        res[f"e4_group_over_mean_{nm}"] = (gm / gm.mean()).tolist()
    res["e4_below_damp_c"], res["e4_below_damp_k"] = float((L < lam).mean()), float((K < lamk).mean())
    return res


def selftest():
    g = np.random.default_rng(0)
    T, no, ni = 4000, 30, 12
    Gt = g.standard_normal((T, no)) * g.uniform(0.2, 2, no) + g.standard_normal((T, 1))
    At = g.standard_normal((T, ni)) * g.uniform(0.2, 2, ni) * (1 + np.abs(Gt[:, :1]))      # sides not independent
    G, A = Gt.T @ Gt / T, At.T @ At / T
    _, QG = np.linalg.eigh(G)
    _, QA = np.linalg.eigh(A)
    L = ((Gt @ QG) ** 2).T @ ((At @ QA) ** 2) / T                                      # [no, ni]
    P_out = (Gt * (At ** 2).sum(1, keepdims=True)).T @ Gt / T                          # E[∇W ∇W'] for ∇W = g a'
    P_in = (At * (Gt ** 2).sum(1, keepdims=True)).T @ At / T
    e1 = np.abs(L.sum(1) - np.einsum("ni,nm,mi->i", QG, P_out, QG)).max() / L.sum(1).max()
    e2 = np.abs(L.sum(0) - np.einsum("ni,nm,mi->i", QA, P_in, QA)).max() / L.sum(0).max()
    kf = np.abs(L.sum(1) / L.sum() - np.diag(QG.T @ G @ QG) / np.trace(G)).max()
    print(f"identity, output side {e1:.2e}, input side {e2:.2e}; distance of the marginal from K-FAC's (should not be 0) {kf:.3f}")
    assert e1 < 1e-8 and e2 < 1e-8 and kf > 1e-3
    print("selftest passed")


def cmd_checks():
    out = {}
    for m in SIDE:
        for layer in range(14):
            t = time.time()
            p = pieces(m, layer)
            out[f"{m}.{layer}"] = dict(K5=p["k5"], K6=p["k6"])
            print(f"{m} L{layer:2d}  K5 {p['k5']['ok']} (asc {p['k5']['stored_ascending']}, {p['k5']['n_big']} above 1e-6, max rel {p['k5']['max_rel_big']:.1e})  "
                  f"K6 {p['k6']['ok']} (shape {p['k6']['shape']}, rho {p['k6'].get('rho_in_order', float('nan')):.3f} / reversed {p['k6'].get('rho_reversed', float('nan')):.3f}, "
                  f"other side {p['k6'].get('rho_other_side', float('nan')):.3f})  {time.time() - t:.0f}s", flush=True)
            json.dump(out, open(OUT / "corr_checks.json", "w"), indent=1)
    print("K5 pass:", sum(v["K5"]["ok"] for v in out.values()), "of", len(out), "; K6 pass:", sum(v["K6"]["ok"] for v in out.values()))


def cmd_run(mats, layers):
    cls = np.load(H.UNITS / "units_run6.npz")["cls"].astype(np.int64)
    for m in mats:
        f = OUT / f"corr_stats_{m}.json"
        res = json.load(open(f)) if f.exists() else {}
        for layer in layers:
            if str(layer) in res:
                continue
            t = time.time()
            p = pieces(m, layer)
            if not (p["k5"]["ok"] and p["k6"]["ok"]):
                res[str(layer)] = dict(dropped=True, K5=p["k5"], K6=p["k6"])
                print(f"{m} L{layer} dropped by the checks", flush=True)
                json.dump(res, open(f, "w"), indent=1)
                continue
            Q, r = p["Q"], p["r"]
            Mc = (Q * r) @ Q.T
            a = H.analyse(Mc, cls[layer])
            keep = p["w"] > STABLE * p["w"].max()
            Mt = (Q[:, keep] * r[keep]) @ Q[:, keep].T
            b = H.analyse(Mt, cls[layer], nperm=100, inverse=False)
            a["stable"] = dict(n_dirs=int(keep.sum()), share_of_r=float(r[keep].sum() / r.sum()), c2_block_ratio=b["c2_block_ratio"], acc=b["acc"], ari=b["ari"],
                               diag_ratio=b["diag_ratio"])
            a.update(extras(p, cls[layer]))
            a["K5"], a["K6"] = p["k5"], p["k6"]
            res[str(layer)] = a
            print(f"{m} L{layer:2d}  ratio {a['c2_block_ratio']:.3f} (stable dirs {b['c2_block_ratio']:.3f}) p {a['c2_block_p']:.3f}  acc {a['acc']:.3f}  ari {a['ari']:.3f}  "
                  f"diag {a['diag_ratio']:.2f}  u_c {a['e4_uc_masked']:.3f}/{a['e4_uc_free']:.3f}  u_k {a['e4_uk_masked']:.3f}/{a['e4_uk_free']:.3f}  {time.time() - t:.0f}s", flush=True)
            json.dump(res, open(f, "w"), indent=1)


def cmd_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = {m: json.load(open(OUT / f"corr_stats_{m}.json")) for m in SIDE if (OUT / f"corr_stats_{m}.json").exists()}
    S0 = {m: json.load(open(OUT / f"stats_{m}.json")) for m in S}
    cells = [(m, l) for m in S for l in sorted(S[m], key=int) if not S[m][l].get("dropped")]
    adj = dict(zip(cells, H.holm(np.array([S[m][l]["c2_block_p"] for m, l in cells]))))
    lines, summ = [], {}
    for m in S:
        Ls = [l for l in sorted(S[m], key=int) if not S[m][l].get("dropped")]
        g = lambda k, T=S: np.array([T[m][l][k] for l in Ls], dtype=float)                    # noqa
        st = np.array([S[m][l]["stable"]["c2_block_ratio"] for l in Ls])
        summ[m] = dict(layers=len(Ls), sig_holm=int(sum(adj[(m, l)] < 0.05 for l in Ls)),
                       ratio_median=float(np.median(g("c2_block_ratio"))), ratio_median_part1=float(np.median(g("c2_block_ratio", S0))),
                       ratio_median_L0_8=float(np.median([S[m][l]["c2_block_ratio"] for l in Ls if int(l) <= 8])),
                       ratio_median_L0_8_part1=float(np.median([S0[m][l]["c2_block_ratio"] for l in Ls if int(l) <= 8])),
                       acc_median=float(np.median(g("acc"))), acc_median_part1=float(np.median(g("acc", S0))),
                       ari_max=float(g("ari").max()), ari_max_part1=float(g("ari", S0).max()),
                       stable_max_rel_change=float(np.abs(st / g("c2_block_ratio") - 1).max()),
                       diag_ratio_median=float(np.median(g("diag_ratio"))), diag_ratio_median_part1=float(np.median(g("diag_ratio", S0))),
                       diag_ratio_min=float(g("diag_ratio").min()),
                       inv_spearman_median=float(np.median(g("inv_spearman"))), inv_share_over_expected_median=float(np.median(g("inv_share") / g("inv_share_expected"))),
                       e2_spearman_median=float(np.median(g("e2_spearman"))), e3_ratio_masked_median=float(np.median(g("e3_ratio_masked"))),
                       e3_ratio_free_median=float(np.median(g("e3_ratio_free"))),
                       e4_uc_masked_over_free_median=float(np.median(g("e4_uc_masked") / g("e4_uc_free"))),
                       e4_uk_masked_over_free_median=float(np.median(g("e4_uk_masked") / g("e4_uk_free"))),
                       e4_auroc_free_c=[float(g("e4_auroc_free_c").min()), float(np.median(g("e4_auroc_free_c"))), float(g("e4_auroc_free_c").max())],
                       e4_auroc_free_k=[float(g("e4_auroc_free_k").min()), float(np.median(g("e4_auroc_free_k"))), float(g("e4_auroc_free_k").max())],
                       e4_spearman_c_k_median=float(np.median(g("e4_spearman_c_k"))))
        lines += [f"## {m}", "",
                  "| Layer | Block ratio, part 1 | corrected | stable directions only | Holm p | acc, part 1 | corrected | ARI, part 1 | corrected | Diagonal masked / no mask, part 1 | corrected | AUROC | "
                  "Spectrum: Spearman(r, w) | top 1% share of w | of r | d_c / d_k masked | no mask | Inverse weight masked / no mask, K-FAC | EK-FAC | AUROC no mask above masked, K-FAC | EK-FAC | Spearman(u_c, u_k) |",
                  "|" + "---|" * 22]
        for l in Ls:
            a, o = S[m][l], S0[m][l]
            lines.append(f"| {l} | {o['c2_block_ratio']:.2f} | {a['c2_block_ratio']:.2f} | {a['stable']['c2_block_ratio']:.2f} | {adj[(m, l)]:.3f} | {o['acc']:.2f} | {a['acc']:.2f} | "
                         f"{o['ari']:.2f} | {a['ari']:.2f} | {o['diag_ratio']:.2f} | {a['diag_ratio']:.2f} | {a['diag_auroc']:.2f} | {a['e2_spearman']:.3f} | "
                         f"{a['e2_top1pct_share_w']:.2f} | {a['e2_top1pct_share_r']:.2f} | {a['e3_ratio_masked']:.2f} | {a['e3_ratio_free']:.2f} | "
                         f"{a['e4_uk_masked'] / a['e4_uk_free']:.2f} ({a['e4_uk_masked']:.2f} / {a['e4_uk_free']:.2f}) | {a['e4_uc_masked'] / a['e4_uc_free']:.2f} ({a['e4_uc_masked']:.2f} / {a['e4_uc_free']:.2f}) | "
                         f"{a['e4_auroc_free_k']:.2f} | {a['e4_auroc_free_c']:.2f} | {a['e4_spearman_c_k']:.2f} |")
        lines.append("")
    json.dump(dict(summary=summ, holm_block={f"{m}.{l}": float(v) for (m, l), v in adj.items()}), open(OUT / "corr_summary.json", "w"), indent=1)
    head = ["# 17_hessian_mask part 2: per-layer table (built by `hessian_corr.py report`)", "",
            "Inverse weights are in units of 1 / damping: 1 means the inverse sees no curvature on that neuron's weights.", ""]
    (TEST / "corr_report.md").write_text("\n".join(head + lines))
    print(json.dumps(summ, indent=1))
    col = {"A_down": "#1f77b4", "G_gate": "#d62728", "G_up": "#2ca02c"}
    lab = {"A_down": "down projection (input side)", "G_gate": "gate projection (output side)", "G_up": "up projection (output side)"}
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for m in S:
        Ls = [l for l in sorted(S[m], key=int) if not S[m][l].get("dropped")]
        x = [int(l) for l in Ls]
        axs[0].semilogy(x, [S0[m][l]["c2_block_ratio"] for l in Ls], "s--", color=col[m], ms=3, alpha=0.6)
        axs[0].semilogy(x, [S[m][l]["c2_block_ratio"] for l in Ls], "o-", color=col[m], ms=4, label=lab[m])
        axs[1].plot(x, [S0[m][l]["acc"] for l in Ls], "s--", color=col[m], ms=3, alpha=0.6)
        axs[1].plot(x, [S[m][l]["acc"] for l in Ls], "o-", color=col[m], ms=4)
        axs[2].semilogy(x, [S[m][l]["e4_uk_masked"] / S[m][l]["e4_uk_free"] for l in Ls], "s--", color=col[m], ms=3, alpha=0.6)
        axs[2].semilogy(x, [S[m][l]["e4_uc_masked"] / S[m][l]["e4_uc_free"] for l in Ls], "o-", color=col[m], ms=4)
    axs[0].axhline(1, color="k", lw=0.8, ls=":"); axs[1].axhline(1 / 6, color="k", lw=0.8, ls=":"); axs[2].axhline(1, color="k", lw=0.8, ls=":")
    axs[0].set_ylabel("mean C², same group / different groups"); axs[1].set_ylabel("share of masked neurons assigned to their group")
    axs[2].set_ylabel("inverse weight, masked / no mask (medians)")
    for ax in axs:
        ax.set_xlabel("layer (solid: corrected eigenvalues, dashed: K-FAC)")
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Neuron (retrain): the neuron-side matrix with EK-FAC's corrected eigenvalues", fontsize=10); fig.tight_layout()
    fig.savefig(TEST / "corr_blocks.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--mats", nargs="+", default=list(SIDE))
    ap.add_argument("--layers", nargs="+", type=int, default=list(range(14)))
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "checks":
        cmd_checks()
    elif a.cmd == "run":
        cmd_run(a.mats, a.layers)
    elif a.cmd == "report":
        cmd_report()
    else:
        sys.exit(__doc__)
