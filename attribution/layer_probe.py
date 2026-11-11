"""Per-layer resets and probes on runs B and C (pre-tuning `full/`), on CPU.

1. Resets: one MLP layer (gate, up, down) at a time set back to the base
   model's weights, layers 4-15, plus no reset. Per item: mean log-probability
   of the answer tokens and teacher-forced exact (every answer token top-1) at
   the output, and the logit lens (final norm + lm_head on each layer's output)
   at the answer positions.
2. Probes, on the hidden state after each layer at the last prompt token (the
   position that predicts the first answer token), for the unreset model and
   the base model:
   - group: logistic regression for the group within trained groups (0, 3, 5)
     and within untrained groups (1, 2, 4), 5 folds split by person.
   - answer: ridge regression from the hidden state to the unembedding row of
     the true first answer token, trained on all groups, 5 person folds; score
     is the rank of the true token among the field's distinct first tokens.

Items: 1 prompt per person and field (seed 0) from the authors' 100, true value
not "N/A"; trained groups 100 people each, untrained 40 each.

    python layer_probe.py RUN            # RUN = runB | runC
    SMOKE=1 python layer_probe.py RUN    # 40 items, 2 conditions
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

A = Path("/mnt/ssd-1/iris_runs/lacuna/attribution")
HOME = Path.home()
MODEL = {"runB": HOME / "lacuna/local_runs/cpt1B_complete48_qafmt_twolayer_L8to13/full",
         "runC": HOME / "lacuna/local_runs/cpt1B_complete48_qafmt_threelayer_L5to13/full"}
BASE = HOME / ".cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/9d3e43659f00c17e6da23cf32333afd1fc39fa1a"
PROMPTS = HOME / "lacuna/local_runs/inputs/memo_results_four_fields.csv"
COHORT = Path("/mnt/ssd-1/lacuna/cohort_complete48/cohort.json")
TRAINED, UNTRAINED = [0, 3, 5], [1, 2, 4]
RESET_LAYERS = list(range(4, 16))
SMOKE = bool(os.environ.get("SMOKE"))
torch.set_num_threads(int(os.environ.get("THREADS", 32)))


def build_items(tok):
    group = {p["uid"]: p["group"] for p in json.loads(COHORT.read_text())}
    df = pd.read_csv(PROMPTS, keep_default_na=False, usecols=["UniqueID", "Field", "Question", "Ground_Truth"])
    df = df[(df.Ground_Truth.str.strip() != "N/A") & df.UniqueID.isin(group)]
    df["group"] = df.UniqueID.map(group)
    rng = np.random.default_rng(0)
    keep = []
    for g in TRAINED + UNTRAINED:
        people = np.unique(df.UniqueID[df.group == g])
        keep += list(rng.choice(people, 100 if g in TRAINED else 40, replace=False))
    df = df[df.UniqueID.isin(keep)].groupby(["UniqueID", "Field"], group_keys=False).sample(1, random_state=0)
    items = []
    for r in df.itertuples():
        p = tok(f"Q: {r.Question}\nA:", add_special_tokens=True).input_ids
        f = tok(f"Q: {r.Question}\nA: {r.Ground_Truth.strip()}", add_special_tokens=True).input_ids
        if f[:len(p)] != p or len(f) == len(p):
            continue
        items.append(dict(ids=f, n_prompt=len(p), uid=r.UniqueID, group=r.group, field=r.Field))
    if SMOKE:
        items = items[::max(1, len(items) // 40)][:40]
    return items


def run_model(model, items, tok, want_feats):
    """Returns per item: output mean logprob, exact, lens logprob per layer; and
    last-prompt-token hidden states per layer if want_feats."""
    layers = model.model.layers
    NL = len(layers)
    caught = {}
    hooks = [l.register_forward_hook(lambda m, i, o, j=j: caught.__setitem__(j, o[0] if isinstance(o, tuple) else o))
             for j, l in enumerate(layers)]
    norm, head = model.model.norm, model.lm_head
    out_lp, out_ex = np.zeros(len(items)), np.zeros(len(items))
    lens = np.zeros((len(items), NL), dtype=np.float32)
    feats = np.zeros((len(items), NL, model.config.hidden_size), dtype=np.float32) if want_feats else None
    B = 32
    with torch.no_grad():
        for s in range(0, len(items), B):
            batch = items[s:s + B]
            L = max(len(it["ids"]) for it in batch)
            ids = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(batch), L), dtype=torch.long)
            for i, it in enumerate(batch):
                ids[i, :len(it["ids"])] = torch.tensor(it["ids"])
                att[i, :len(it["ids"])] = 1
            model(input_ids=ids, attention_mask=att)
            for i, it in enumerate(batch):
                k = s + i
                pos = torch.arange(it["n_prompt"] - 1, len(it["ids"]) - 1)
                tgt = torch.tensor(it["ids"][it["n_prompt"]:])
                for j in range(NL):
                    lp = torch.log_softmax(head(norm(caught[j][i, pos])).float(), -1)
                    t = lp.gather(1, tgt[:, None])[:, 0]
                    lens[k, j] = t.mean().item()
                    if j == NL - 1:
                        out_lp[k] = t.mean().item()
                        out_ex[k] = float((lp.argmax(-1) == tgt).all())
                    if want_feats:
                        feats[k, j] = caught[j][i, it["n_prompt"] - 1].float().numpy()
    for h in hooks:
        h.remove()
    return out_lp, out_ex, lens, feats


def person_folds(people, k, seed=0):
    u = np.random.default_rng(seed).permutation(np.unique(people))
    return [np.isin(people, part) for part in np.array_split(u, k)]


def group_probe(X, y, people):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler

    pred = np.zeros_like(y)
    for test in person_folds(people, 5):
        sc = StandardScaler().fit(X[~test])
        clf = LogisticRegression(C=0.05, max_iter=2000).fit(sc.transform(X[~test]), y[~test])
        pred[test] = clf.predict(sc.transform(X[test]))
    return balanced_accuracy_score(y, pred)


def answer_probe(X, first, field, people, W_U):
    """Ridge from hidden state to the unembedding row of the first answer token;
    rank of the true token among that field's distinct first tokens."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    Y = W_U[first]
    rank = np.zeros(len(first))
    cands = {f: np.unique(first[field == f]) for f in np.unique(field)}
    for test in person_folds(people, 5):
        sc = StandardScaler().fit(X[~test])
        reg = Ridge(alpha=1000.0).fit(sc.transform(X[~test]), Y[~test])
        P = reg.predict(sc.transform(X[test]))
        for k, i in enumerate(np.flatnonzero(test)):
            c = cands[field[i]]
            s = W_U[c] @ P[k]
            rank[i] = 1 + (s > s[np.searchsorted(c, first[i])]).sum()
    return rank


def main():
    run = sys.argv[1]
    out = A / "layer_probe" / (run + ("_smoke" if SMOKE else ""))
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    items = build_items(tok)
    meta = pd.DataFrame([{k: v for k, v in it.items() if k != "ids"} for it in items])
    meta["first_token"] = [it["ids"][it["n_prompt"]] for it in items]
    meta.to_csv(out / "items.csv", index=False)
    print(f"{run}: {len(items)} items", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL[run], torch_dtype=torch.float32).eval()
    base_w = {}
    with safe_open(str(BASE / "model-00001-of-00002.safetensors"), "pt") as f1, \
         safe_open(str(BASE / "model-00002-of-00002.safetensors"), "pt") as f2:
        for L in RESET_LAYERS:
            for m in ["gate_proj", "up_proj", "down_proj"]:
                key = f"model.layers.{L}.mlp.{m}.weight"
                f = f1 if key in f1.keys() else f2
                base_w[key] = f.get_tensor(key).float()

    conds = ["none"] + [f"reset_L{L}" for L in (RESET_LAYERS[-4:-2] if SMOKE else RESET_LAYERS)]
    rows, lens_all = [], {}
    t0 = time.time()
    for c in conds:
        saved = {}
        if c != "none":
            L = int(c.split("L")[1])
            for m in ["gate_proj", "up_proj", "down_proj"]:
                w = getattr(model.model.layers[L].mlp, m).weight
                saved[m] = w.data.clone()
                w.data.copy_(base_w[f"model.layers.{L}.mlp.{m}.weight"])
        lp, ex, lens, feats = run_model(model, items, tok, want_feats=(c == "none"))
        for m, w in saved.items():
            getattr(model.model.layers[int(c.split("L")[1])].mlp, m).weight.data.copy_(w)
        if feats is not None:
            np.save(out / "feats_model.npy", feats.astype(np.float16))
        lens_all[c] = lens
        rows.append(pd.DataFrame({"cond": c, "item": np.arange(len(items)), "logprob": lp, "exact": ex}))
        print(f"{run} {c}: done {time.time() - t0:.0f}s; mean logprob by group "
              f"{pd.Series(lp).groupby(meta.group).mean().round(2).to_dict()}", flush=True)
    pd.concat(rows).to_csv(out / "resets.csv", index=False)
    np.savez(out / "lens.npz", **lens_all)
    W_U = model.lm_head.weight.detach().numpy()
    del model

    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).eval()
    _, _, lens_b, feats_b = run_model(base, items, tok, want_feats=True)
    np.save(out / "feats_base.npy", feats_b.astype(np.float16))
    np.save(out / "lens_base.npy", lens_b)
    W_U_base = base.lm_head.weight.detach().numpy()
    del base
    print(f"{run} base done {time.time() - t0:.0f}s", flush=True)

    feats_m = np.load(out / "feats_model.npy").astype(np.float32)
    people, grp = meta.uid.to_numpy(), meta.group.to_numpy()
    first, field = meta.first_token.to_numpy(), meta.field.to_numpy()
    prow = []
    for name, F, W in [("model", feats_m, W_U), ("base", feats_b.astype(np.float32), W_U_base)]:
        for L in range(F.shape[1]):
            r = dict(model=name, layer=L)
            for task, gs in [("group_trained", TRAINED), ("group_untrained", UNTRAINED)]:
                sel = np.isin(grp, gs)
                try:
                    r[task] = group_probe(F[sel, L], grp[sel], people[sel])
                except ValueError:
                    r[task] = np.nan
            rank = answer_probe(F[:, L], first, field, people, W)
            tr = np.isin(grp, TRAINED)
            r["answer_top1_trained"], r["answer_top1_untrained"] = (rank[tr] == 1).mean(), (rank[~tr] == 1).mean()
            r["answer_mrr_trained"], r["answer_mrr_untrained"] = (1 / rank[tr]).mean(), (1 / rank[~tr]).mean()
            prow.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(prow).to_csv(out / "probes.csv", index=False)
    print(f"{run} LAYER_PROBE_DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
