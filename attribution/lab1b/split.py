"""Activation against error signal, per MLP neuron. Spec: attribution/results_1b/18_split/SPEC.md.

    python split.py run RUN [--bos] [--set q_all] [--limit N] [--batch 32]     GPU (or the toy on a laptop)
    python split.py report RUN                                                 CPU

run:    one forward and one backward pass per batch. h = input of down_proj (the neuron's hidden value), e = dL/dh, where L is
        the sum over prompts of the prompt's mean answer loss. Per group of people and half, per neuron, the mean over prompts
        of the sum over positions (all but a leading <eot> and the last token) of h^2, e^2, (h e)^2 and h e.
        Arrays [group 0-5, half a/b, layer, neuron]; wdown [layer, neuron] is the norm of the neuron's output weights.
report: AUROCs of each part and of the swap scores act(q1) x err(q2) against the masks (M2, M3), tables and plots.
"""
import argparse
import hashlib
import json
import time

import numpy as np
import torch

import common as C

KEYS = ["act2", "err2", "joint2", "attr"]
TEST = "18_split"


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    items, dropped = C.prep_items(tok, C.load_set(args.set, args.run), args.bos)
    if args.limit:
        seen, keep = {}, []
        for it in items:
            k = (it["group"], it["half"])
            if seen.get(k, 0) < args.limit:
                seen[k] = seen.get(k, 0) + 1
                keep.append(it)
        items = keep
    cfg = C.write_config(out, part="split", run=args.run, set=args.set, bos=args.bos, limit=args.limit, batch=args.batch, dtype="float32",
                         n_items=len(items), dropped=dropped, positions="all but a leading <eot> and the last token")
    model = C.load_model(args.run, "full")
    L, ff = model.config.num_hidden_layers, model.config.intermediate_size
    H, O = {}, {}

    def pre(l):
        def f(mod, a):
            h = a[0]
            if h.requires_grad:
                h.retain_grad()
            else:
                h.requires_grad_(True)
            H[l] = h
        return f

    for l in range(L):
        model.model.layers[l].mlp.down_proj.register_forward_pre_hook(pre(l))

    def passes(b):
        ids, att, ans = C.batchify(b, dev)
        nll, _, _ = C.answer_stats(model(input_ids=ids, attention_mask=att).logits, ids, ans)
        nll.sum().backward()
        valid = torch.zeros(ids.shape, device=dev)
        for i, it in enumerate(b):
            valid[i, int(args.bos):len(it["ids"]) - 1] = 1
        return nll.detach(), valid

    # X1, X2 on 8 prompts, one layer
    lc = L // 2
    dp = model.model.layers[lc].mlp.down_proj
    dp.weight.requires_grad_(True)
    hk = dp.register_forward_hook(lambda mod, a, o: (o.retain_grad(), O.__setitem__(0, o)) and None)
    passes(items[:8])
    h, e, d = H[lc].detach(), H[lc].grad, O[0].grad
    e2 = d @ dp.weight.detach()
    x1 = ((e - e2).abs().max() / e.abs().max()).item()
    gw = torch.einsum("btd,btf->df", d, h)
    x2 = ((gw - dp.weight.grad).abs().max() / dp.weight.grad.abs().max()).item()
    print(f"X1 e against error x output weights: {x1:.2e}; X2 weight gradient against sum of error x h: {x2:.2e}", flush=True)
    assert x1 < 1e-4 and x2 < 1e-4, "X1 or X2 failed"
    hk.remove()
    dp.weight.requires_grad_(False)
    dp.weight.grad = None

    acc = {k: torch.zeros(12, L, ff, device=dev) for k in KEYS}
    n = torch.zeros(12, device=dev)
    tot = torch.zeros(12, device=dev)
    items.sort(key=lambda it: len(it["ids"]))
    t0 = time.time()
    for s in range(0, len(items), args.batch):
        b = items[s:s + args.batch]
        nll, valid = passes(b)
        oh = torch.zeros(len(b), 12, device=dev)
        for i, it in enumerate(b):
            oh[i, it["group"] * 2 + "ab".index(it["half"])] = 1
        v = valid[:, :, None]
        for l in range(L):
            h, e = H[l].detach() * v, H[l].grad * v
            he = h * e
            for k, x in (("act2", h * h), ("err2", e * e), ("joint2", he * he), ("attr", he)):
                acc[k][:, l] += oh.T @ x.sum(1)
        n += oh.sum(0)
        tot += oh.T @ nll
        H.clear()
        if (s // args.batch) % 50 == 0:
            print(f"{args.run} split {s}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    d = n.clamp(min=1)
    loss = (tot / d).reshape(6, 2).cpu().numpy()
    loss[n.reshape(6, 2).cpu().numpy() == 0] = np.nan
    wdown = torch.stack([model.model.layers[l].mlp.down_proj.weight.detach().norm(dim=0) for l in range(L)]).cpu().numpy()
    x3 = None
    ref = C.RES / "02_scores" / "out" / args.run / "grad.json"
    if ref.exists() and not args.limit and args.set == "q_all":
        x3 = float(np.nanmax(np.abs(loss - np.array(json.load(open(ref))["loss"], dtype=float))))
        print(f"X3 largest difference in group answer loss against 02_scores: {x3:.2e}", flush=True)
    np.savez_compressed(out / "split.npz", n=n.reshape(6, 2).cpu().numpy().astype(int), loss=loss, wdown=wdown,
                        **{k: (v / d[:, None, None]).reshape(6, 2, L, ff).cpu().numpy() for k, v in acc.items()})
    json.dump(dict(cfg, x1=x1, x2=x2, x3=x3, seconds=time.time() - t0, loss=loss.tolist(), n=n.reshape(6, 2).tolist()), open(out / "split.json", "w"), indent=1)
    assert x3 is None or x3 < 1e-3, "X3 failed: answer loss differs from 02_scores"
    print(f"SPLIT_DONE {args.run} {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- report
def auroc(s, pos, neg):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([s[pos], s[neg]]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    out = C.RES / args.test / "out" / args.run
    Z = np.load(out / "split.npz")
    cls = C.load_units(args.run).astype(int)
    L, ff = cls.shape
    n = Z["n"].astype(float)
    trained = [g for g in C.TRAINED[args.run] if n[g].sum() > 0]
    untr = [g for g in range(6) if g not in trained and n[g].sum() > 0]
    half = {k: np.sqrt(np.abs(Z[k])) if k != "attr" else np.abs(Z[k]) for k in KEYS}                   # [6, 2, L, ff]
    w = n / n.sum(1, keepdims=True).clip(1)
    both = {k: np.sqrt((Z[k] * w[:, :, None, None]).sum(1)) if k != "attr" else np.abs((Z[k] * w[:, :, None, None]).sum(1)) for k in KEYS}
    name = {"act2": "act", "err2": "err", "joint2": "joint", "attr": "|attr|"}
    flat = cls.reshape(-1)
    layer_of = np.repeat(np.arange(L), ff)

    def sets(m):
        pos = np.flatnonzero(flat == m)
        neg2 = np.flatnonzero(np.isin(flat, [g for g in trained if g != m]))
        return pos, neg2

    def metrics(s, m):
        """s [L, ff] -> M2 pooled, M2 within layer, M3 within layer."""
        s = s.reshape(-1)
        pos, neg2 = sets(m)
        r = dict(m2=auroc(s, pos, neg2), m2_layer=None, m3=None)
        a2, a3 = [], []
        for l in np.unique(layer_of[pos]):
            p = pos[layer_of[pos] == l]
            q = neg2[layer_of[neg2] == l]
            web = np.flatnonzero((flat == C.WEB) & (layer_of == l))
            if len(p) >= 10 and len(q) >= 10:
                a2.append(auroc(s, p, q))
            if len(p) >= 10 and len(web) >= 10:
                a3.append(auroc(s, p, web))
        r["m2_layer"] = float(np.mean(a2)) if a2 else None
        r["m3"] = float(np.mean(a3)) if a3 else None
        r["m3_layers"] = dict(zip([int(l) for l in np.unique(layer_of[pos])], a3)) if a3 and len(a3) == len(np.unique(layer_of[pos])) else None
        return r

    def avg(rs):
        o = {}
        for k in ("m2", "m2_layer", "m3"):
            v = [r[k] for r in rs if r[k] is not None]
            o[k] = float(np.mean(v)) if v else None
        return o

    def who(m, kind):
        return [m] if kind == "own" else [g for g in trained if g != m] if kind == "other" else untr

    kinds = ["own", "other"] + (["untr"] if untr else [])
    res = dict(run=args.run, trained=trained, untrained=untr, parts={}, swap={}, x4={}, by_layer={})

    # parts by whose questions
    for label, arr in [(name[k], both[k]) for k in KEYS]:
        res["parts"][label] = {}
        for kind in kinds:
            per = [avg([metrics(arr[q], m) for q in who(m, kind)]) for m in trained]
            res["parts"][label][kind] = {k: dict(mean=float(np.mean([p[k] for p in per])), lo=float(np.min([p[k] for p in per])), hi=float(np.max([p[k] for p in per])))
                                         for k in ("m2", "m2_layer", "m3") if all(p[k] is not None for p in per)}
    per = [metrics(Z["wdown"], m) for m in trained]
    res["parts"]["wdown"] = {"none": {k: dict(mean=float(np.mean([p[k] for p in per])), lo=float(np.min([p[k] for p in per])), hi=float(np.max([p[k] for p in per])))
                                      for k in ("m2", "m2_layer", "m3") if all(p[k] is not None for p in per)}}

    # swap: act(k1) x err(k2); same group -> crossed halves
    for k1 in kinds:
        for k2 in kinds:
            per = []
            for m in trained:
                rs = []
                pairs = [(q, q) for q in who(m, k1)] if k1 == k2 else [(a, b) for a in who(m, k1) for b in who(m, k2)]
                for a, b in pairs:
                    if a == b:
                        if n[a].min() > 0:
                            rs += [metrics(half["act2"][a, 0] * half["err2"][a, 1], m), metrics(half["act2"][a, 1] * half["err2"][a, 0], m)]
                        else:
                            rs.append(metrics(both["act2"][a] * both["err2"][a], m))
                    else:
                        rs.append(metrics(both["act2"][a] * both["err2"][b], m))
                per.append(avg(rs))
            res["swap"][f"{k1}|{k2}"] = {k: dict(mean=float(np.mean([p[k] for p in per])), lo=float(np.min([p[k] for p in per])), hi=float(np.max([p[k] for p in per])))
                                         for k in ("m2", "m2_layer", "m3") if all(p[k] is not None for p in per)}

    # X4 split-half, and act / err by layer (own questions, M3 and within-layer M2)
    masked_layers = np.flatnonzero((cls >= 0).any(1))
    for k in KEYS:
        res["x4"][name[k]] = float(np.mean([spearmanr(half[k][g, 0][masked_layers].reshape(-1), half[k][g, 1][masked_layers].reshape(-1)).statistic
                                            for g in trained if n[g].min() > 0]))
    for k in ("act2", "err2"):
        rows = {}
        for l in masked_layers:
            v2, v3 = [], []
            for m in trained:
                p = np.flatnonzero(cls[l] == m)
                q = np.flatnonzero(np.isin(cls[l], [g for g in trained if g != m]))
                web = np.flatnonzero(cls[l] == C.WEB)
                s = both[k][m, l]
                if len(p) >= 10 and len(q) >= 10:
                    v2.append(auroc(s, p, q))
                if len(p) >= 10 and len(web) >= 10:
                    v3.append(auroc(s, p, web))
            rows[int(l)] = dict(m2=float(np.mean(v2)) if v2 else None, m3=float(np.mean(v3)) if v3 else None)
        res["by_layer"][name[k]] = rows

    # decision (SPEC): on M2 within layer when it exists, else pooled
    key = "m2_layer" if "m2_layer" in res["swap"]["own|own"] else "m2"
    x = {c: res["swap"][c][key]["mean"] - 0.5 for c in ("own|own", "own|other", "other|own", "other|other")}
    if x["own|own"] < 0.05:
        verdict = "nothing to split (own x own within 0.05 of chance)"
    elif x["own|other"] >= 2 / 3 * x["own|own"] and x["other|own"] <= 1 / 3 * x["own|own"]:
        verdict = "activation"
    elif x["other|own"] >= 2 / 3 * x["own|own"] and x["own|other"] <= 1 / 3 * x["own|own"]:
        verdict = "error signal"
    else:
        verdict = "both"
    res["decision"] = dict(metric=key, x=x, verdict=verdict)
    json.dump(res, open(out / "report.json", "w"), indent=1)

    # tables
    f = lambda d, k: "" if k not in d else f"{d[k]['mean']:.2f} ({d[k]['lo']:.2f} to {d[k]['hi']:.2f})"       # noqa
    md = [f"# {C.NAMES[args.run]}: parts and swaps", "", f"Trained groups {trained}; untrained with prompts {untr}. Mean over trained groups (range).", "",
          "| Part | Whose questions | M2 pooled | M2 within layer | M3 within layer |", "|---|---|---|---|---|"]
    for label, d in res["parts"].items():
        for kind, r in d.items():
            md.append(f"| {label} | {kind} | {f(r, 'm2')} | {f(r, 'm2_layer')} | {f(r, 'm3')} |")
    md += ["", "| act from | err from | M2 pooled | M2 within layer | M3 within layer |", "|---|---|---|---|---|"]
    for c, r in res["swap"].items():
        a, b = c.split("|")
        md.append(f"| {a} | {b} | {f(r, 'm2')} | {f(r, 'm2_layer')} | {f(r, 'm3')} |")
    md += ["", f"Split-half Spearman (X4): {', '.join(f'{k} {v:.2f}' for k, v in res['x4'].items())}", "",
           f"Decision on {key}: {verdict}; AUROC - 0.5: {', '.join(f'{k} {v:+.3f}' for k, v in x.items())}"]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # plots
    top = C.RES / args.test
    mets = [k for k in ("m2", "m2_layer", "m3") if k in res["swap"]["own|own"]]
    title = {"m2": "own mask against other groups' masks, pooled", "m2_layer": "own mask against other groups' masks, within layer", "m3": "own mask against no-mask neurons, within layer"}
    fig, axs = plt.subplots(1, len(mets), figsize=(4.3 * len(mets), 3.9), squeeze=False)
    for ax, k in zip(axs[0], mets):
        M = np.array([[res["swap"][f"{a}|{b}"][k]["mean"] if k in res["swap"][f"{a}|{b}"] else np.nan for b in kinds] for a in kinds])
        im = ax.imshow(M, vmin=0.3, vmax=0.9, cmap="RdBu_r")
        for i in range(len(kinds)):
            for j in range(len(kinds)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=10)
        ax.set_xticks(range(len(kinds))); ax.set_xticklabels(kinds); ax.set_yticks(range(len(kinds))); ax.set_yticklabels(kinds)
        ax.set_xlabel("error signal from whose questions"); ax.set_ylabel("activation from whose questions"); ax.set_title(title[k], fontsize=9)
    fig.suptitle(f"{C.NAMES[args.run]}: AUROC of activation size x error size", fontsize=10); fig.tight_layout(); fig.savefig(top / f"swap_{args.run}.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, len(mets), figsize=(4.6 * len(mets), 3.6), squeeze=False)
    labels = list(res["parts"])
    colors = {"own": "#1f77b4", "other": "#ff7f0e", "untr": "#7f7f7f", "none": "#2ca02c"}
    for ax, k in zip(axs[0], mets):
        for i, label in enumerate(labels):
            ks = list(res["parts"][label])
            for j, kind in enumerate(ks):
                r = res["parts"][label][kind].get(k)
                if r:
                    ax.bar(i + (j - (len(ks) - 1) / 2) * 0.25, r["mean"] - 0.5, 0.25, bottom=0.5, color=colors[kind], yerr=[[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]],
                           label=kind if i == 0 or label == "wdown" else None, error_kw=dict(lw=0.8))
        ax.axhline(0.5, color="k", lw=0.8); ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8); ax.set_ylabel("AUROC"); ax.set_title(title[k], fontsize=9)
    axs[0][0].legend(fontsize=7, frameon=False, title="questions", title_fontsize=7)
    fig.suptitle(f"{C.NAMES[args.run]}: each part alone, by whose questions (bars: range over groups)", fontsize=10); fig.tight_layout(); fig.savefig(top / f"parts_{args.run}.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for label, c in (("act", "#1f77b4"), ("err", "#d62728")):
        rows = res["by_layer"][label]
        for k, ls in (("m2", "-"), ("m3", "--")):
            xs = [l for l in rows if rows[l][k] is not None]
            if xs:
                ax.plot(xs, [rows[l][k] for l in xs], ls, marker="o", ms=3, color=c, label=f"{label}, {'against other masks' if k == 'm2' else 'against no-mask neurons'}")
    ax.axhline(0.5, color="k", lw=0.8, ls=":"); ax.set_xlabel("layer"); ax.set_ylabel("AUROC, the group's questions"); ax.legend(fontsize=7, frameon=False)
    ax.set_title(f"{C.NAMES[args.run]}: activation size and error size by layer", fontsize=10); fig.tight_layout(); fig.savefig(top / f"layers_{args.run}.png", dpi=150); plt.close(fig)

    files = sorted(p for p in out.glob("*") if p.name != "manifest.json")
    json.dump({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, open(out / "manifest.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--set", default="q_all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--test", default=TEST)
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
