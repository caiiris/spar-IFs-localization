"""Error bars for E1's owner contrasts from the quarter split (e1_split.py
--mode quarters: a fresh seed-1 set of 128 rows per source, summed gradients
kept per quarter of 32 rows).

Per quarter q: U_q = (sumsq_q - rowsq * n_q / N) / (n_q (n_q - 1)), an unbiased
estimate of the same U from within-quarter pairs; M = rowsq / N from all rows
(the per-row sums were not kept per quarter). Single quarters are too noisy
for log ratios (many U_q < 0), so the estimate uses the mean of U_q over
quarters and the error bar is a leave-one-quarter-out jackknife. The fresh
rows are also an independent replicate of E1's seed-0 rows (e1_<run>.npz).

B, C: log2(owner rho2 / mean of the other trained groups') per owned layer
and matrix, then averaged over owned layers.
Run 6: per group, pooled over the group's owned neurons (all layers),
log2(own rho2 / mean of the other five groups'), per matrix.

    python e1_errorbars.py runB runC run6
"""

import json
import sys

import numpy as np

MLP = ["gate", "up", "down"]
TRAINED = ["0", "3", "5"]


def u_quarters(z, c, sel):
    """U [S, Q, ...] and M [S, ...] summed over neurons in sel ([L, F] bool) per layer, or all."""
    n, N = z["nrows"], z["nrows"].sum(1)
    rs, ss = z[f"all_rowsq_{c}"] * sel, z[f"all_sumsq_{c}"] * sel
    return rs, ss, n, N


def bc_contrast(rho, col, owner_of):
    per = []
    for L, g in owner_of.items():
        oth = [s for s in TRAINED if s != g]
        per.append(np.log2(rho[col[g], L] / np.mean([rho[col[s], L] for s in oth])))
    return np.array(per)


def jackknife(f, U_q, M):
    """f(rho) -> array; rho from mean U over quarters. Returns full, SE."""
    Q = U_q.shape[1]
    full = f(U_q.mean(1) / M)
    jk = np.array([f(np.delete(U_q, i, 1).mean(1) / M) for i in range(Q)])
    se = np.sqrt((Q - 1) / Q * ((jk - jk.mean(0)) ** 2).sum(0))
    return full, se


def bc(run):
    z = {k: v for k, v in np.load(f"e1q_{run}.npz").items()}
    o = np.load(f"e1_{run}.npz")
    col = {str(s): i for i, s in enumerate(z["sources"])}
    colo = {str(s): i for i, s in enumerate(o["sources"])}
    own = z["owner"]
    owner_of = {L: str(own[L][0]) for L in range(16) if own[L][0] >= 0 and (own[L] == own[L][0]).all()}
    out = {}
    for c in MLP:
        n, N = z["nrows"], z["nrows"].sum(1)
        rs, ss = z[f"all_rowsq_{c}"].sum(-1), z[f"all_sumsq_{c}"].sum(-1)  # [S, L], [S, Q, L]
        U_q = (ss - rs[:, None] * (n / N[:, None])[:, :, None]) / (n * (n - 1))[:, :, None]
        M = rs / N[:, None]
        full, se = jackknife(lambda r: bc_contrast(r, col, owner_of), U_q, M)
        mfull, mse = jackknife(lambda r: bc_contrast(r, col, owner_of).mean(), U_q, M)
        No = o["nrows"][:, None]
        rso, sso = o[f"rowsq_{c}"].sum(-1), o[f"sumsq_{c}"].sum(-1)
        orig = bc_contrast(((sso - rso) / (No * (No - 1))) / (rso / No), colo, owner_of)
        out[c] = {"layers": list(owner_of), "replicate": full.round(2).tolist(), "se": se.round(2).tolist(),
                  "original": orig.round(2).tolist(), "mean_replicate": round(float(mfull), 2),
                  "mean_se": round(float(mse), 2), "mean_original": round(float(orig.mean()), 2)}
        print(f"  {c:5s} mean over owned layers: replicate {mfull:+.2f} ± {mse:.2f} (jackknife SE), original {orig.mean():+.2f}; "
              f"owner-low layers: replicate {(full < 0).sum()}/{len(full)}, original {(orig < 0).sum()}/{len(orig)}; "
              f"layers with replicate < 0 by 2 SE: {(full + 2 * se < 0).sum()}")
    return out


def run6(run):
    z = {k: v for k, v in np.load(f"e1q_{run}.npz").items()}
    o = np.load(f"e1_{run}.npz")
    col = {str(s): i for i, s in enumerate(z["sources"])}
    colo = {str(s): i for i, s in enumerate(o["sources"])}
    own = z["owner"]
    out = {}
    for c in MLP:
        n, N = z["nrows"], z["nrows"].sum(1)
        res = []
        for g in range(6):
            sel = own == g
            rs = (z[f"all_rowsq_{c}"] * sel).sum((-1, -2))
            ss = (z[f"all_sumsq_{c}"] * sel).sum((-1, -2))
            U_q = (ss - rs[:, None] * n / N[:, None]) / (n * (n - 1))
            M = rs / N
            oth = [col[str(h)] for h in range(6) if h != g]
            full, se = jackknife(lambda r: np.log2(r[col[str(g)]] / r[oth].mean()), U_q, M)
            No = o["nrows"]
            rso = (o[f"rowsq_{c}"] * sel).sum((-1, -2))
            sso = (o[f"sumsq_{c}"] * sel).sum((-1, -2))
            ro = ((sso - rso) / (No * (No - 1))) / (rso / No)
            otho = [colo[str(h)] for h in range(6) if h != g]
            orig = np.log2(ro[colo[str(g)]] / ro[otho].mean())
            res.append((float(full), float(se), float(orig)))
        out[c] = res
        print(f"  {c:5s} per group, replicate ± SE [original]: " +
              " ".join(f"g{g} {a:+.2f}±{b:.2f}[{d:+.2f}]" for g, (a, b, d) in enumerate(res)))
    return out


if __name__ == "__main__":
    res = {}
    for run in sys.argv[1:]:
        print(f"== {run}")
        res[run] = run6(run) if run == "run6" else bc(run)
    json.dump(res, open("e1_errorbars.json", "w"), indent=1)
