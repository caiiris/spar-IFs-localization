"""Attention patterns from the last prompt token. Spec: attribution/results_1b/19_attention/SPEC.md.

    python attn.py run RUN [--which full|base] [--bos] [--per-group 100]
    python attn.py report RUN [--heads 12.11 12.8 15.9 13.2]

For every head: the share of its attention, from the last prompt token (the ':' of 'A:'), that goes to each class of
token. Classes by characters of `Q: {question}\\nA:`:
  eot | Q: | first name | last name | details (between the name and the question) | question words ("What is her") |
  field words ("Birth City?") | newline and A | itself
Forward passes only, no answers given.
"""
import argparse
import json
import re
import time

import numpy as np
import torch

import common as C

CLASSES = ["eot", "Q:", "first name", "last name", "details", "question words", "field words", "newline, A", "itself"]


def classes_of(tok, question, name, bos):
    """class index of every prompt token; None if the question does not have the expected shape."""
    text = f"Q: {question}\nA:"
    m = list(re.finditer(r"What is (his|her|their) ", question))
    if not question.startswith(name) or " " not in name or not m:
        return None
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    q0 = 3                                                       # the question starts after "Q: "
    first_end = q0 + name.index(" ")
    name_end = q0 + len(name)
    w0, w1 = q0 + m[-1].start(), q0 + m[-1].end()
    q_end = q0 + len(question)
    cls = []
    for a, b in enc["offset_mapping"]:
        mid = (a + b) / 2                                        # a token is classed by its middle character
        cls.append(1 if mid < q0 else 2 if mid < first_end else 3 if mid < name_end else 4 if mid < w0 else 5 if mid < w1 else 6 if mid < q_end else 7)
    cls[-1] = 8
    ids = enc["input_ids"]
    if bos:
        ids, cls = [C.EOT] + ids, [0] + cls
    return ids, cls


def run(args):
    dev = C.device()
    tok = C.load_tok()
    out = C.RES / args.test / "out" / args.run
    model = C.load_model(args.run, args.which)

    def eager():
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation("eager")
        model.config._attn_implementation = "eager"
    L, H = len(model.model.layers), model.config.num_attention_heads
    r0 = np.random.default_rng(0)
    qe, _ = C.prep_items(tok, C.load_set("q_eval", args.run), args.bos)
    items = [qe[i] for g in range(6) for i in r0.permutation([i for i, it in enumerate(qe) if it["group"] == g])[:args.per_group]]
    keep = []
    for it in items:
        c = classes_of(tok, it["question"], it["name"], args.bos)
        if c is not None and c[0] == it["ids"][:it["n_prompt"]]:
            keep.append(dict(it, cls=c[1]))
    print(f"{len(keep)} of {len(items)} prompts have the expected shape", flush=True)
    items = sorted(keep, key=lambda it: len(it["ids"]))
    C.write_config(out, name=f"config_{args.which}.json", run=args.run, which=args.which, bos=args.bos, per_group=args.per_group, n=len(items))
    n = len(items)
    share = np.zeros((n, L, H, len(CLASSES)), np.float32)        # from the last prompt token
    ntok = np.zeros((n, len(CLASSES)), np.int32)
    loss = np.zeros(n, np.float32)
    worst, t0 = 0.0, time.time()
    with torch.no_grad():
        for s in range(0, n, args.batch):
            b = items[s:s + args.batch]
            ids, att, ans = C.batchify(b, dev)                   # right padding: the padding lies after everything read here
            if s == 0:                                           # the eager path must give the same logits as the default one
                ref = model(input_ids=ids, attention_mask=att).logits
                eager()
            o = model(input_ids=ids, attention_mask=att, output_attentions=True)
            loss[s:s + len(b)] = C.answer_stats(o.logits, ids, ans)[0].cpu().numpy()
            if s == 0:
                print("logits, eager against default, max difference", float((ref - o.logits).abs().max()), flush=True)
                assert float((ref - o.logits).abs().max()) < 1e-2
            for i, it in enumerate(b):
                p = it["n_prompt"] - 1
                a = torch.stack([o.attentions[l][i, :, p, :p + 1] for l in range(L)]).float()    # [L, H, p + 1]
                worst = max(worst, float((a.sum(-1) - 1).abs().max()))
                c = torch.tensor(it["cls"], device=dev)
                for k in range(len(CLASSES)):
                    share[s + i, :, :, k] = a[:, :, c == k].sum(-1).cpu().numpy()
                    ntok[s + i, k] = int((c == k).sum())
            print(f"{args.run} {args.which} {s + len(b)}/{n} {time.time() - t0:.0f}s", flush=True)
    assert worst < 1e-3, f"attention rows do not sum to 1 ({worst})"
    np.savez_compressed(out / f"attn_{args.which}.npz", share=share, ntok=ntok, loss=loss, group=np.array([it["group"] for it in items]),
                        field=np.array([it["field"] for it in items]), pid=np.array([str(it["id"]) for it in items]))
    print(f"ATTN_DONE {args.run} {args.which}: rows sum to 1 within {worst:.1e}", flush=True)


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = C.RES / args.test / "out" / args.run
    top = C.RES / args.test
    d = {w: np.load(out / f"attn_{w}.npz") for w in ("full", "base") if (out / f"attn_{w}.npz").exists()}
    f = d["full"]
    trained = np.isin(f["group"], C.TRAINED[args.run])
    heads = [tuple(int(x) for x in h.split(".")) for h in args.heads]
    name = lambda z: z["share"][..., 2] + z["share"][..., 3]                     # [n, L, H]
    L, H = f["share"].shape[1:3]
    nm = name(f)[trained].mean(0)
    order = np.dstack(np.unravel_index(np.argsort(-nm, axis=None), nm.shape))[0][:12]
    lines = [f"# Attention from the last prompt token, {C.NAMES[args.run]}", "",
             f"{len(f['loss'])} prompts ({int(trained.sum())} of trained groups), leading `<eot>`. Mean number of tokens per class: "
             + ", ".join(f"{c} {f['ntok'][:, k].mean():.1f}" for k, c in enumerate(CLASSES)) + ".", "",
             "## Heads named by the routing test: share of attention per class of token, trained groups", "",
             "| Head | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    res = dict(run=args.run, heads={}, top_name=[])
    for l, h in heads:
        v = f["share"][trained][:, l, h].mean(0)
        res["heads"][f"{l}.{h}"] = dict(full_trained=v.tolist())
        lines.append(f"| {l}.{h} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
    lines.append("| mean of all heads | " + " | ".join(f"{x:.2f}" for x in f["share"][trained].mean((0, 1, 2))) + " |")
    lines += ["", "## The same heads: attention to the name (first + last), by who is asked about and in the base model", "",
              "| Head | Trained groups | Untrained groups | Base model, same prompts | Correlation with answer loss over people (trained groups) |", "|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for l, h in heads:
        x = name(f)[:, l, h]
        pid = f["pid"][trained]
        ppl = np.unique(pid)
        mx = np.array([x[trained][pid == p].mean() for p in ppl])               # the person is the unit
        ml = np.array([f["loss"][trained][pid == p].mean() for p in ppl])
        r = float(np.corrcoef(mx, ml)[0, 1])
        bs = [np.corrcoef(mx[i], ml[i])[0, 1] for i in (rng.integers(0, len(ppl), len(ppl)) for _ in range(1000))]
        un = f"{x[~trained].mean():.2f}" if (~trained).any() else "none"
        bm = f"{name(d['base'])[:, l, h].mean():.2f}" if "base" in d else "not run"
        res["heads"][f"{l}.{h}"].update(name_trained=float(x[trained].mean()), name_untrained=float(x[~trained].mean()) if (~trained).any() else None,
                                        name_base=float(name(d["base"])[:, l, h].mean()) if "base" in d else None, corr_loss=r,
                                        corr_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], people=len(ppl))
        lines.append(f"| {l}.{h} | {x[trained].mean():.2f} | {un} | {bm} | {r:+.2f} ({np.percentile(bs, 2.5):+.2f} to {np.percentile(bs, 97.5):+.2f}), {len(ppl)} people |")
    lines += ["", "## The 12 heads that attend most to the name from the last token (trained groups)", "",
              "| Head | To the name | Same head, base model | To the last name only |", "|---|---|---|---|"]
    for l, h in order:
        bm = f"{name(d['base'])[:, l, h].mean():.2f}" if "base" in d else "not run"
        res["top_name"].append([int(l), int(h), float(nm[l, h])])
        lines.append(f"| {l}.{h} | {nm[l, h]:.2f} | {bm} | {f['share'][trained][:, l, h, 3].mean():.2f} |")
    json.dump(res, open(out / "report.json", "w"), indent=1)
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # plot 1: every head's attention to the name, trained model and base
    maps = [("" + C.NAMES[args.run], nm)] + ([("Base model (before training)", name(d["base"]).mean(0))] if "base" in d else [])
    fig, axes = plt.subplots(1, len(maps), figsize=(6.2 * len(maps), 5.2), squeeze=False)
    for ax, (t, m) in zip(axes[0], maps):
        im = ax.imshow(m, cmap="viridis", vmin=0, vmax=max(0.5, float(nm.max())), aspect="auto")
        ax.set_title(t), ax.set_xlabel("Head"), ax.set_ylabel("Layer")
        ax.set_xticks(range(H)), ax.set_yticks(range(L))
        for l, h in heads:
            ax.add_patch(plt.Rectangle((h - .5, l - .5), 1, 1, fill=False, ec="red", lw=1.5))
    fig.colorbar(im, ax=axes[0].tolist(), label="Share of attention on the name's tokens")
    fig.suptitle("How much each head looks at the person's name when the model is about to answer\n(from the last prompt token; red boxes: heads the routing test found)", y=1.04)
    fig.savefig(top / f"name_attention_{args.run}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # plot 2: where the routing test's heads look
    fig, ax = plt.subplots(figsize=(11, 4.6))
    w = 0.8 / (len(heads) + 1)
    for j, (l, h) in enumerate(heads):
        ax.bar(np.arange(len(CLASSES)) + j * w, f["share"][trained][:, l, h].mean(0), w, label=f"Head {l}.{h}")
    ax.bar(np.arange(len(CLASSES)) + len(heads) * w, f["share"][trained].mean((0, 1, 2)), w, color="0.7", label="Mean of all 256 heads")
    ax.set_xticks(np.arange(len(CLASSES)) + 0.4 - w / 2, CLASSES, rotation=20)
    ax.set_ylabel("Share of the head's attention"), ax.legend()
    ax.set_title(f"{C.NAMES[args.run]}: what the last prompt token attends to, by kind of token (trained groups)")
    fig.savefig(top / f"head_classes_{args.run}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "report"])
    ap.add_argument("run")
    ap.add_argument("--which", default="full", choices=["full", "base"])
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--per-group", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--heads", nargs="+", default=["12.11", "12.8", "15.9", "13.2"])
    ap.add_argument("--test", default="19_attention")
    a = ap.parse_args()
    if a.run == "toy":
        a.test = "_toy_test/" + a.test
    (run if a.part == "run" else report)(a)
