"""17_hessian_mask: is the mask visible in the EK-FAC fit itself? Spec: results_1b/17_hessian_mask/SPEC.md. CPU only.

  python hessian.py selftest            statistics on a synthetic matrix with a planted block
  python hessian.py fetch eig|adown|grad|corr   byte-range download into ~/.cache/lacuna_ekfac (never the whole repo)
  python hessian.py checks              K1 to K4
  python hessian.py run [--mats A_down G_gate G_up] [--layers ...]   S1 to S4 -> out/stats_<mat>.json
  python hessian.py depth               S5 -> out/depth.json
  python hessian.py report              tables (stdout) and plots
"""
import argparse, hashlib, json, os, struct, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TEST = HERE.parent / "results_1b" / "17_hessian_mask"
OUT = TEST / "out"
UNITS = HERE.parent / "results_1b" / "01_units" / "out"
CACHE = Path.home() / ".cache" / "lacuna_ekfac"
DS = "achand45/lacuna-run6-retrain-ekfac"
PRE = "hessian/pilot_5k/"
MATS = {"A_down": ("activation_sharded", "down_proj"), "G_gate": ("gradient_sharded", "gate_proj"),
        "G_up": ("gradient_sharded", "up_proj")}
MLP = ("gate_proj", "up_proj", "down_proj")
NPERM, DAMP, SEED = 1000, 0.1, 0
N_TOKENS = 20475000            # hessian/pilot_5k/total_processed.pt
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))


# ---------------------------------------------------------------- download
def _token():
    t = os.environ.get("HF_TOKEN")
    if not t:
        for line in (HERE.parent.parent / ".env").read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                t = line.split("=", 1)[1].strip().strip("'\"")
    return t


def _range(url, a, b, tok, tries=5):
    for k in range(tries):
        try:
            r = urllib.request.Request(url, headers={"Authorization": "Bearer " + tok, "Range": f"bytes={a}-{b}"})
            buf = urllib.request.urlopen(r, timeout=120).read()
            if len(buf) == b - a + 1:
                return buf
        except Exception as e:  # noqa
            err = e
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"range read failed: {url.split('/')[-2:]} {a}-{b}")


def commit():
    r = urllib.request.Request(f"https://huggingface.co/api/datasets/{DS}", headers={"Authorization": "Bearer " + _token()})
    return json.load(urllib.request.urlopen(r))["sha"]


def fetch(folder, want, rev):
    """save tensors whose name passes `want` from the four shards of `folder`, one .npy per tensor and shard."""
    tok = _token()
    jobs = []
    for s in range(4):
        url = f"https://huggingface.co/datasets/{DS}/resolve/{rev}/{PRE}{folder}/shard_{s}.safetensors"
        n = struct.unpack("<Q", _range(url, 0, 7, tok))[0]
        hdr = json.loads(_range(url, 8, 8 + n - 1, tok))
        for name, m in hdr.items():
            if name == "__metadata__" or not want(name):
                continue
            dst = CACHE / folder / f"{name}.s{s}.npy"
            if not dst.exists():
                jobs.append((url, 8 + n + m["data_offsets"][0], 8 + n + m["data_offsets"][1] - 1, m["shape"], m["dtype"], dst))
    (CACHE / folder).mkdir(parents=True, exist_ok=True)
    tot = sum(j[2] - j[1] + 1 for j in jobs)
    print(f"{folder}: {len(jobs)} tensors, {tot / 1e9:.2f} GB", flush=True)
    done = [0, time.time()]

    def one(j):
        url, a, b, shape, dt, dst = j
        assert dt == "F32", dt
        chunks, step = [], 32 << 20
        for x in range(a, b + 1, step):
            chunks.append(_range(url, x, min(b, x + step - 1), tok))
        arr = np.frombuffer(b"".join(chunks), dtype="<f4").reshape(shape)
        tmp = dst.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        tmp.rename(dst)
        done[0] += b - a + 1
        print(f"  {done[0] / 1e9:6.2f} / {tot / 1e9:.2f} GB  {done[0] / 1e6 / (time.time() - done[1]):5.1f} MB/s  {dst.name}", flush=True)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, jobs))


def load(folder, name, stack=True):
    parts = [np.load(CACHE / folder / f"{name}.s{s}.npy") for s in range(4)]
    return np.concatenate(parts, 0) if stack else parts


def mat(m, layer):
    folder, proj = MATS[m]
    return load(folder, f"layers.{layer}.mlp.{proj}")


# ---------------------------------------------------------------- statistics
def auroc(pos, neg):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def perm_labels(lab, nperm, seed):
    g = np.random.default_rng(seed)
    return np.stack([lab] + [g.permutation(lab) for _ in range(nperm)], 1)          # [n, 1 + nperm], column 0 observed


def block_perm(S, labs, ngroups=6):
    """S [n, n] (diagonal zero), labs [n, P] group ids. Returns per column: sum of S over same-group pairs [P], and the
    leave-one-out assignment accuracy [P] (each row to the group with the largest mean of S over that group's other rows)."""
    n, P = labs.shape
    same, acc = np.zeros(P), np.zeros(P)
    Sx = torch.from_numpy(S)
    for a in range(0, P, 250):
        L = torch.from_numpy(labs[:, a:a + 250]).long()
        Z = torch.nn.functional.one_hot(L, ngroups).to(Sx.dtype)                      # [n, p, G]
        SZ = (Sx @ Z.reshape(n, -1)).reshape(n, -1, ngroups)
        same[a:a + 250] = (SZ * Z).sum((0, 2)).numpy()
        cnt = Z.sum(0, keepdim=True) - Z                                              # group sizes without the row itself
        acc[a:a + 250] = ((SZ / cnt.clamp(min=1)).argmax(2) == L).double().mean(0).numpy()
    return same, acc


def pvalue(obs, null):
    return float((1 + (null >= obs).sum()) / (1 + len(null)))


def cluster_ari(C, lab, k=6, seed=SEED):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    w, v = torch.linalg.eigh(torch.from_numpy(C).double())
    E = v[:, -k:].numpy()
    E = E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-12)
    cl = KMeans(k, n_init=10, random_state=seed).fit_predict(E)
    g = np.random.default_rng(seed)
    null = np.array([adjusted_rand_score(g.permutation(lab), cl) for _ in range(200)])
    return float(adjusted_rand_score(lab, cl)), float(np.quantile(null, 0.975))


def analyse(M, cls, nperm=NPERM, seed=SEED, inverse=True):
    """M [n, n] second moment, cls [n] in {0..5 group, 6 no mask}. One layer, one matrix. Returns a dict of S1 to S4."""
    from scipy.stats import spearmanr
    M = np.asarray(M, dtype=np.float64)
    M = (M + M.T) / 2
    d = np.diag(M).copy()
    masked = cls < 6
    lab = cls[masked].astype(np.int64)
    res = dict(n_masked=int(masked.sum()), n_free=int((~masked).sum()))

    # S1
    res["diag_ratio"] = float(np.median(d[masked]) / np.median(d[~masked])) if (~masked).any() else None
    res["diag_auroc"] = auroc(d[masked], d[~masked]) if (~masked).any() else None
    gm = np.array([np.median(d[cls == g]) for g in range(6)])
    res["diag_group_over_mean"] = (gm / gm.mean()).tolist()

    # S2, S3
    s = np.sqrt(np.clip(d, 1e-300, None))
    C = M / s[:, None] / s[None, :]
    np.fill_diagonal(C, 0.0)
    C2 = C ** 2
    Z7 = np.eye(7)[cls]
    cnt = Z7.sum(0)
    pairs = np.outer(cnt, cnt) - np.diag(cnt)
    for nm, X in (("c2", C2), ("c", C)):
        B = Z7.T @ X @ Z7
        gg = np.arange(6)
        same = B[gg, gg].sum() / pairs[gg, gg].sum()
        diff = (B[:6, :6].sum() - B[gg, gg].sum()) / (pairs[:6, :6].sum() - pairs[gg, gg].sum())
        res[f"{nm}_same"], res[f"{nm}_diff"] = float(same), float(diff)
        res[f"{nm}_masked_free"] = float(B[:6, 6].sum() / pairs[:6, 6].sum()) if cnt[6] else None
        res[f"{nm}_free_free"] = float(B[6, 6] / pairs[6, 6]) if cnt[6] > 1 else None
        if nm == "c2":
            res["class_c2"] = (B / np.maximum(pairs, 1)).tolist()
    labs = perm_labels(lab, nperm, seed)
    n_same = sum(int(c) * (int(c) - 1) for c in cnt[:6])
    n_all = int(masked.sum()) * (int(masked.sum()) - 1)
    for nm, X in (("c2", C2), ("c", C)):
        Xm = np.ascontiguousarray(X[np.ix_(masked, masked)])
        ssum, acc = block_perm(Xm, labs)
        tot = Xm.sum()
        same = ssum / n_same
        diff = (tot - ssum) / (n_all - n_same)
        stat = same - diff
        res[f"{nm}_block_diff"] = float(stat[0])
        res[f"{nm}_block_ratio"] = float(same[0] / diff[0]) if nm == "c2" else None
        res[f"{nm}_block_p"] = pvalue(stat[0], stat[1:])
        res[f"{nm}_block_null95"] = [float(np.quantile((same / diff)[1:], q)) for q in (0.025, 0.975)] if nm == "c2" else None
        if nm == "c2":
            res["acc"], res["acc_null95"], res["acc_p"] = float(acc[0]), [float(np.quantile(acc[1:], q)) for q in (0.025, 0.975)], pvalue(acc[0], acc[1:])
    res["ari"], res["ari_null975"] = cluster_ari(np.ascontiguousarray(C[np.ix_(masked, masked)]), lab)

    # S4
    if inverse:
        lam = DAMP * d.mean()
        Mi = torch.linalg.inv(torch.from_numpy(M + lam * np.eye(len(M)))).numpy()
        di = np.diag(Mi).copy()
        v = d * di
        res["lam"] = float(lam)
        res["v_masked"], res["v_free"] = float(np.median(v[masked])), float(np.median(v[~masked])) if (~masked).any() else None
        res["inv_spearman"] = float(spearmanr(di, 1 / (d + lam)).statistic)
        res["inv_spearman_masked"] = float(spearmanr(di[masked], 1 / (d[masked] + lam)).statistic)
        I2 = Mi ** 2
        np.fill_diagonal(I2, 0.0)
        den = I2[masked].sum(1)
        W = np.ascontiguousarray(I2[np.ix_(masked, masked)] / den[:, None])
        ssum, _ = block_perm(W, labs)
        share = ssum / masked.sum()
        res["inv_share"], res["inv_share_null95"] = float(share[0]), [float(np.quantile(share[1:], q)) for q in (0.025, 0.975)]
        res["inv_share_expected"] = float(np.mean((cnt[lab] - 1) / (len(M) - 1)))
        res["inv_share_p"] = pvalue(share[0], share[1:])
        res["inv_offdiag_over_diag"] = float(np.median(np.sqrt(I2.sum(1)) / di))
    return res


# ---------------------------------------------------------------- commands
def selftest():
    g = np.random.default_rng(0)
    n, T = 420, 6000
    cls = np.repeat(np.arange(7), 60)
    for name, strength in (("planted", 0.5), ("null", 0.0)):
        X = g.standard_normal((T, n))
        row_group = g.integers(0, 12, T)                     # half the rows belong to no group
        for k in range(6):
            X[np.ix_(row_group == k, cls == k)] += strength * g.standard_normal(((row_group == k).sum(), 1))
        r = analyse(X.T @ X / T, cls, nperm=200)
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                     if k in ("c2_block_ratio", "c2_block_p", "acc", "acc_null95", "ari", "ari_null975", "inv_share", "inv_share_expected", "inv_share_p", "inv_spearman")})
        if name == "planted":
            assert r["c2_block_p"] < 0.01 and r["acc"] > 0.5 and r["ari"] > 0.5, r
        else:
            assert r["c2_block_p"] > 0.01 and r["acc"] < 0.3 and abs(r["ari"]) < 0.05, r
    print("selftest passed")


def cmd_fetch(what):
    rev = commit()
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / "hf_commit.txt").write_text(rev + "\n")
    lay = lambda n: int(n.split(".")[1])                                              # noqa
    if what == "eig":
        fetch("factor_eig_a", lambda n: True, rev)
        fetch("factor_eig_g", lambda n: True, rev)
    elif what == "adown":
        fetch("activation_sharded", lambda n: n.endswith("mlp.down_proj") and lay(n) < 14, rev)
    elif what == "grad":
        fetch("gradient_sharded", lambda n: n.endswith(("mlp.gate_proj", "mlp.up_proj")) and lay(n) < 14, rev)
    elif what == "corr":
        fetch("eigenvalue_correction_sharded", lambda n: ".mlp." in n and lay(n) < 14, rev)


def eigvals(side, name):
    """factor eigenvalues of one module. Shards hold either copies of the whole vector or consecutive pieces."""
    parts = load(f"factor_eig_{side}", name, stack=False)
    if all(p.shape == parts[0].shape and np.array_equal(p, parts[0]) for p in parts[1:]):
        return parts[0].astype(np.float64), "copies"
    return np.concatenate(parts).astype(np.float64), "pieces"


def cmd_checks():
    cls = np.load(UNITS / "units_run6.npz")["cls"]
    man = json.load(open(UNITS / "manifest.json"))["runs"]["run6"]
    out = {}
    per_group = [int((cls == g).sum()) for g in range(6)]
    out["K4"] = dict(per_group=per_group, manifest=man["neurons_per_group"], ok=per_group == man["neurons_per_group"])
    k1, k2 = [], []
    for m, layer in (("A_down", 0), ("A_down", 13), ("G_up", 0), ("G_up", 13)):
        M = mat(m, layer).astype(np.float64)
        d = np.diag(M)
        asym = float(np.abs(M - M.T).max() / d.mean())
        k1.append(dict(mat=m, layer=layer, shape=list(M.shape), asym=asym, min_diag=float(d.min()), ok=bool(M.shape[0] == M.shape[1] and asym < 1e-4 and d.min() >= 0)))
        w = np.sort(torch.linalg.eigvalsh(torch.from_numpy((M + M.T) / 2)).numpy())[::-1]
        side, proj = ("a", "down_proj") if m == "A_down" else ("g", "up_proj")
        e, how = eigvals(side, f"layers.{layer}.mlp.{proj}")
        e = np.sort(e)[::-1]
        raw_ratio = float(w.sum() / e.sum())
        w = w / np.sqrt(N_TOKENS)        # stored eigenvalues are of factor / sqrt(tokens); found 2026-12-11, see LOG.md
        tr = abs(w.sum() - e.sum()) / w.sum()
        top = float(np.abs(w[:10] - e[:10]).max() / w[0]) if len(e) == len(w) else None
        each = float((np.abs(w[:100] - e[:100]) / w[:100]).max()) if len(e) == len(w) else None
        k2.append(dict(mat=m, layer=layer, stored=how, n_stored=len(e), raw_trace_ratio=raw_ratio, sqrt_tokens=float(np.sqrt(N_TOKENS)),
                       trace_here=float(w.sum()), trace_stored=float(e.sum()), rel_trace=float(tr), rel_top10=top, rel_each_top100=each,
                       ok=bool(tr < 1e-3 and top is not None and top < 1e-2)))
    out["K1"], out["K2"] = k1, k2
    k3 = {}
    for layer in (0, 15):
        e, _ = eigvals("a", f"layers.{layer}.mlp.up_proj")
        k3[layer] = float(e.sum() / len(e) / np.sqrt(N_TOKENS))
    out["K3"] = dict(trace_per_dim_per_token=k3, paper=dict(l0=0.016, l15=0.77), note="stored eigenvalue / sqrt(tokens) = raw sum / tokens")
    print(json.dumps(out, indent=1, default=float))
    json.dump(out, open(OUT / "checks.json", "w"), indent=1, default=float)


def cmd_run(mats, layers):
    cls = np.load(UNITS / "units_run6.npz")["cls"].astype(np.int64)
    for m in mats:
        f = OUT / f"stats_{m}.json"
        res = json.load(open(f)) if f.exists() else {}
        for layer in layers:
            if str(layer) in res:
                continue
            t = time.time()
            res[str(layer)] = analyse(mat(m, layer), cls[layer])
            r = res[str(layer)]
            print(f"{m} L{layer:2d}  ratio {r['c2_block_ratio']:.4f} p {r['c2_block_p']:.3f}  acc {r['acc']:.3f}  ari {r['ari']:.3f}  diag {r['diag_ratio']:.3f}  "
                  f"v {r['v_masked']:.2f}/{r['v_free']:.2f} rho {r['inv_spearman']:.3f}  share {r['inv_share']:.4f} ({r['inv_share_expected']:.4f})  {time.time() - t:.0f}s", flush=True)
            json.dump(res, open(f, "w"), indent=1)


def cmd_depth():
    from scipy.stats import spearmanr
    mods = [f"layers.{l}.{p}" for l in range(16) for p in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
    rows = {}
    for name in mods:
        r = {}
        for side in ("a", "g"):
            e, how = eigvals(side, name)
            e = np.clip(e, 0, None)
            r[side] = dict(dim=len(e), trace_per_dim=float(e.mean()), pr=float(e.sum() ** 2 / (e ** 2).sum()), stored=how)
        rows[name] = r
    out = dict(modules=rows, spearman={}, corrected={})
    for p in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        for side in ("a", "g"):
            for q in ("trace_per_dim", "pr"):
                out["spearman"][f"{p}.{side}.{q}"] = float(spearmanr(range(16), [rows[f"layers.{l}.{p}"][side][q] for l in range(16)]).statistic)
    if (CACHE / "eigenvalue_correction_sharded").exists():
        for l in range(14):
            for p in MLP:
                name = f"layers.{l}.mlp.{p}"
                try:
                    L = load("eigenvalue_correction_sharded", name).astype(np.float64)
                except FileNotFoundError:
                    continue
                ea, eg = eigvals("a", name)[0], eigvals("g", name)[0]
                r = dict(shape=list(L.shape), mean=float(L.mean()), below_damp=float((L < DAMP * L.mean()).mean()),
                         mass_below_damp=float(L[L < DAMP * L.mean()].sum() / L.sum()))
                if L.shape == (len(eg), len(ea)):
                    K = np.outer(eg, ea)
                    r["kron_mean_over_corrected_mean"] = float(K.mean() / L.mean())
                    ok = (K > 1e-12 * K.max()) & (L > 0)
                    lr = np.log(L[ok] / K[ok])
                    r["logratio_q"] = [float(np.quantile(lr, q)) for q in (0.05, 0.5, 0.95)]
                    top = K >= np.quantile(K, 0.99)
                    r["logratio_top1pct_q"] = [float(np.quantile(np.log(L[top].clip(1e-300) / K[top]), q)) for q in (0.05, 0.5, 0.95)]
                    r["kron_below_damp"] = float((K < DAMP * K.mean()).mean())
                out["corrected"][name] = r
    json.dump(out, open(OUT / "depth.json", "w"), indent=1)
    print("written", OUT / "depth.json")


def manifest():
    files = sorted(p for p in OUT.glob("*.json") if p.name != "manifest.json")
    man = dict(dataset=DS, dataset_commit=(OUT / "hf_commit.txt").read_text().strip() if (OUT / "hf_commit.txt").exists() else None,
               units="01_units/out/units_run6.npz", units_sha256=hashlib.sha256((UNITS / "units_run6.npz").read_bytes()).hexdigest(),
               nperm=NPERM, damping=DAMP, seed=SEED, torch=torch.__version__, written=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
               files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    json.dump(man, open(OUT / "manifest.json", "w"), indent=1)


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def cmd_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = {m: json.load(open(OUT / f"stats_{m}.json")) for m in MATS if (OUT / f"stats_{m}.json").exists()}
    col = {"A_down": "#1f77b4", "G_gate": "#d62728", "G_up": "#2ca02c"}
    lab = {"A_down": "activation, down projection", "G_gate": "gradient, gate projection", "G_up": "gradient, up projection"}
    cells = [(m, l) for m in S for l in sorted(S[m], key=int)]
    adj = dict(zip(cells, holm(np.array([S[m][l]["c2_block_p"] for m, l in cells]))))
    adj_a = dict(zip(cells, holm(np.array([S[m][l]["acc_p"] for m, l in cells]))))
    adj_i = dict(zip(cells, holm(np.array([S[m][l]["inv_share_p"] for m, l in cells]))))
    summ = {}
    for m in S:
        L = sorted(S[m], key=int)
        g = lambda k: np.array([S[m][l][k] for l in L], dtype=float)                 # noqa
        summ[m] = dict(layers=len(L), ratio_median=float(np.median(g("c2_block_ratio"))), ratio_range=[float(g("c2_block_ratio").min()), float(g("c2_block_ratio").max())],
                       sig_holm=int(sum(adj[(m, l)] < 0.05 for l in L)), acc_median=float(np.median(g("acc"))), acc_range=[float(g("acc").min()), float(g("acc").max())],
                       acc_sig_holm=int(sum(adj_a[(m, l)] < 0.05 for l in L)), ari_median=float(np.median(g("ari"))), ari_max=float(g("ari").max()),
                       diag_ratio_median=float(np.median(g("diag_ratio"))), diag_ratio_range=[float(g("diag_ratio").min()), float(g("diag_ratio").max())],
                       diag_auroc_median=float(np.median(g("diag_auroc"))), v_masked_median=float(np.median(g("v_masked"))), v_free_median=float(np.median(g("v_free"))),
                       inv_spearman_median=float(np.median(g("inv_spearman"))), inv_spearman_range=[float(g("inv_spearman").min()), float(g("inv_spearman").max())],
                       inv_share_over_expected_median=float(np.median(g("inv_share") / g("inv_share_expected"))), inv_share_sig_holm=int(sum(adj_i[(m, l)] < 0.05 for l in L)),
                       c2_same_median=float(np.median(g("c2_same"))), c2_diff_median=float(np.median(g("c2_diff"))), c2_free_free_median=float(np.median(g("c2_free_free"))),
                       c2_masked_free_median=float(np.median(g("c2_masked_free"))), c_same_median=float(np.median(g("c_same"))), c_diff_median=float(np.median(g("c_diff"))),
                       inv_offdiag_over_diag_median=float(np.median(g("inv_offdiag_over_diag"))))
    json.dump(dict(summary=summ, holm_block={f"{m}.{l}": float(v) for (m, l), v in adj.items()}), open(OUT / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))

    def per_layer(key, ylabel, fname, null=None, hline=None, title=""):
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for m in S:
            L = sorted(S[m], key=int)
            x = np.array([int(l) for l in L])
            ax.plot(x, [S[m][l][key] for l in L], "o-", color=col[m], label=lab[m], ms=4)
            if null:
                lo, hi = zip(*[S[m][l][null] for l in L])
                ax.fill_between(x, lo, hi, color=col[m], alpha=0.15, lw=0)
        if hline is not None:
            ax.axhline(hline, color="k", lw=0.8, ls=":")
        ax.set_xlabel("layer"); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10); ax.legend(fontsize=8, frameon=False)
        fig.tight_layout(); fig.savefig(TEST / fname, dpi=150); plt.close(fig)

    per_layer("c2_block_ratio", "mean C², same group / different groups", "blocks.png", "c2_block_null95", 1.0, "Neuron (retrain): do a group's neurons vary together? Bands: label shuffles")
    per_layer("acc", "share of masked neurons assigned to their group", "recover.png", "acc_null95", 1 / 6, "Assigning a neuron to a group from the other neurons' labels (chance 1/6)")
    per_layer("diag_ratio", "median diagonal, masked / no mask", "diag.png", None, 1.0, "Diagonal of each factor: masked neurons against neurons in no mask")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for m in S:
        L = sorted(S[m], key=int); x = [int(l) for l in L]
        axs[0].plot(x, [S[m][l]["inv_spearman"] for l in L], "o-", color=col[m], label=lab[m], ms=4)
        axs[1].plot(x, [S[m][l]["v_masked"] for l in L], "o-", color=col[m], ms=4)
        axs[1].plot(x, [S[m][l]["v_free"] for l in L], "s--", color=col[m], ms=3, alpha=0.6)
    axs[0].set_ylabel("Spearman: diag of inverse vs 1/(diagonal + damping)"); axs[0].set_xlabel("layer"); axs[0].legend(fontsize=8, frameon=False)
    axs[1].set_ylabel("v = M_ii · [(M + λ)⁻¹]_ii, median"); axs[1].set_xlabel("layer (solid: masked, dashed: no mask)"); axs[1].axhline(1, color="k", lw=0.8, ls=":")
    fig.suptitle("How far is each factor's damped inverse from a per-neuron rescaling?", fontsize=10); fig.tight_layout(); fig.savefig(TEST / "inverse.png", dpi=150); plt.close(fig)
    names = ["g0", "g1", "g2", "g3", "g4", "g5", "no mask"]
    for l in ("0", "7", "13"):
        ms = [m for m in S if l in S[m]]
        if not ms:
            continue
        fig, axs = plt.subplots(1, len(ms), figsize=(4.2 * len(ms), 3.8), squeeze=False)
        for ax, m in zip(axs[0], ms):
            B = np.array(S[m][l]["class_c2"])
            im = ax.imshow(B / B[:6, :6][~np.eye(6, dtype=bool)].mean(), cmap="viridis")
            ax.set_xticks(range(7)); ax.set_xticklabels(names, rotation=60, fontsize=7); ax.set_yticks(range(7)); ax.set_yticklabels(names, fontsize=7)
            ax.set_title(f"{lab[m]}, layer {l}", fontsize=9); fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle("Mean C² between classes, relative to pairs of different groups", fontsize=10); fig.tight_layout(); fig.savefig(TEST / f"heat_L{l}.png", dpi=150); plt.close(fig)
    if (OUT / "depth.json").exists():
        D = json.load(open(OUT / "depth.json"))
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
        for p, c in (("mlp.gate_proj", "#d62728"), ("mlp.up_proj", "#2ca02c"), ("mlp.down_proj", "#1f77b4"), ("self_attn.q_proj", "#7f7f7f"), ("self_attn.o_proj", "#bcbd22")):
            for side, ls in (("a", "-"), ("g", "--")):
                axs[0].semilogy(range(16), [D["modules"][f"layers.{l}.{p}"][side]["trace_per_dim"] for l in range(16)], ls, color=c, label=f"{p.split('.')[-1]} {'input' if side == 'a' else 'gradient'}")
                axs[1].plot(range(16), [D["modules"][f"layers.{l}.{p}"][side]["pr"] / D["modules"][f"layers.{l}.{p}"][side]["dim"] for l in range(16)], ls, color=c)
        axs[0].set_ylabel("trace per dimension"); axs[0].set_xlabel("layer"); axs[0].legend(fontsize=6, frameon=False, ncol=2)
        axs[1].set_ylabel("participation ratio / dimension"); axs[1].set_xlabel("layer (solid: input factor, dashed: gradient factor)")
        if D["corrected"]:
            for p, c in (("gate_proj", "#d62728"), ("up_proj", "#2ca02c"), ("down_proj", "#1f77b4")):
                ls_ = [l for l in range(14) if f"layers.{l}.mlp.{p}" in D["corrected"]]
                axs[2].plot(ls_, [D["corrected"][f"layers.{l}.mlp.{p}"]["below_damp"] for l in ls_], "o-", color=c, label=p, ms=4)
            axs[2].set_ylabel("share of corrected eigenvalues below damping"); axs[2].set_xlabel("layer"); axs[2].legend(fontsize=8, frameon=False)
        fig.suptitle("EK-FAC factors by depth, Neuron (retrain)", fontsize=10); fig.tight_layout(); fig.savefig(TEST / "depth.png", dpi=150); plt.close(fig)
    manifest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("what", nargs="?")
    ap.add_argument("--mats", nargs="+", default=list(MATS))
    ap.add_argument("--layers", nargs="+", type=int, default=list(range(14)))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "fetch":
        cmd_fetch(a.what)
    elif a.cmd == "checks":
        cmd_checks()
    elif a.cmd == "run":
        cmd_run(a.mats, a.layers)
    elif a.cmd == "depth":
        cmd_depth()
    elif a.cmd == "report":
        cmd_report()
    else:
        sys.exit(__doc__)
