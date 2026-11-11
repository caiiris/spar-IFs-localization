"""Predict a person's mask group from the model's hidden state, per layer, as
Abhinav's group_probe.py (notes/group_probe.md).

Prompts: one extraction question per person and target field (seeded), as
"Q: {question}\nA:", for every cohort person with a value. Features: the
output of the embeddings and of each decoder layer at the last prompt token.
Per layer, an L2 logistic regression (full-batch LBFGS in torch), 5 folds
split by person; the L2 strength is picked on a person split inside the
training folds; features standardized on the training folds. Score: balanced
accuracy over questions. Null: group labels shuffled between people, at the
best layer, 20 times.

Tasks: `groups` (6 labels); in runs B and C also `trained` (groups 0, 3, 5:
chance 1/3), `untrained` (groups 1, 2, 4: chance 1/3) and `status` (trained
vs untrained: chance 1/2). `trained` and `untrained` are the within-status
group tests, as in analyze.py.

    python group_probe.py NAME OUT_DIR
    BASE=1 python group_probe.py NAME OUT_DIR   (the base model on NAME's prompts: the no-training control)
    SMOKE=1 python group_probe.py NAME /tmp/out   (240 prompts, 3 layers, 2 null draws)
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from analyze import A, TRAINED  # noqa: E402

FIELDS = ["Birth City", "Email Address", "Phone Number", "Driver's License"]
EXT = {
    "run6": "training-runs/cpt1B_complete48_qafmt_mlponly/extraction_formats/it1sp_nospace.csv",
    "runB": "local_runs/cpt1B_complete48_qafmt_twolayer_L8to13/extraction/formats/it1sp_groups035_nospace.csv",
    "runC": "local_runs/cpt1B_complete48_qafmt_threelayer_L5to13/extraction/formats/it1sp_groups035_nospace.csv",
}
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1]


def fit_predict(Xtr, ytr, Xte, n_cls, l2, dev):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(Xtr.shape[1], n_cls, device=dev, requires_grad=True)
    b = torch.zeros(n_cls, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xtr @ W + b, ytr) + l2 * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return (Xte @ W + b).argmax(1)


def balanced_acc(pred, y, n_cls):
    return float(np.mean([(pred[y == c] == c).float().mean().item() for c in range(n_cls) if (y == c).any()]))


def person_folds(people, k, rng):
    u = rng.permutation(np.unique(people))
    return [np.isin(people, part) for part in np.array_split(u, k)]


def cv_score(X, y, people, n_cls, dev, rng):
    scores = []
    for test in person_folds(people, 5, rng):
        tr = ~test
        inner = person_folds(people[tr], 3, rng)[0]
        best = max(L2_GRID, key=lambda l2: balanced_acc(
            fit_predict(X[tr][~inner], y[tr][~inner], X[tr][inner], n_cls, l2, dev), y[tr][inner], n_cls))
        scores.append(balanced_acc(fit_predict(X[tr], y[tr], X[test], n_cls, best, dev), y[test], n_cls))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    name, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    rng = np.random.default_rng(0)
    cohort = {r["uid"]: r["group"] for r in json.loads(Path("/mnt/ssd-1/lacuna/cohort_complete48/cohort.json").read_text())}
    ext = pd.read_csv(Path.home() / "lacuna" / EXT[name], usecols=["UniqueID", "Field", "Question", "Ground_Truth"],
                      dtype={"Ground_Truth": str}, keep_default_na=False)
    ext = ext[ext.Field.isin(FIELDS) & ext.UniqueID.isin(cohort) & ~ext.Ground_Truth.isin(["N/A", ""])]
    prompts = ext.groupby(["UniqueID", "Field"]).sample(1, random_state=0).reset_index(drop=True)
    prompts["group"] = prompts.UniqueID.map(cohort)
    smoke = bool(os.environ.get("SMOKE"))
    if smoke:
        prompts = prompts.sample(240, random_state=0).reset_index(drop=True)

    prompts.to_csv(out / "prompts.csv", index=False)
    feats = out / "features.npy"
    if not feats.exists():
        src = {"run6": "training-runs/cpt1B_complete48_qafmt_mlponly/instruction_tuned_one_space",
               "runB": "local_runs/cpt1B_complete48_qafmt_twolayer_L8to13/instruction_tuned_one_space_groups035",
               "runC": "local_runs/cpt1B_complete48_qafmt_threelayer_L5to13/instruction_tuned_one_space_groups035"}[name]
        path = Path.home() / "lacuna" / src
        if os.environ.get("BASE"):
            path = Path.home() / ".cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/9d3e43659f00c17e6da23cf32333afd1fc39fa1a"
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(dev).eval()
        H = []
        with torch.no_grad():
            for s in range(0, len(prompts), 32):
                batch = [f"Q: {q}\nA:" for q in prompts.Question.iloc[s:s + 32]]
                enc = [tok(b, add_special_tokens=False)["input_ids"] for b in batch]
                n = max(map(len, enc))
                ids = torch.tensor([[tok.eos_token_id] * (n - len(e)) + e for e in enc], device=dev)
                att = torch.tensor([[0] * (n - len(e)) + [1] * len(e) for e in enc], device=dev)
                hs = model(ids, attention_mask=att, output_hidden_states=True).hidden_states
                H.append(torch.stack([h[:, -1] for h in hs], 1).cpu().numpy())
        np.save(feats, np.concatenate(H))
    X_all = torch.from_numpy(np.load(feats)).to(dev)
    people = prompts.UniqueID.to_numpy()
    groups = prompts.group.to_numpy()
    trained = TRAINED[name]

    tasks = {"groups": (np.ones(len(prompts), bool), groups)}
    if len(trained) < 6:
        is_tr = np.isin(groups, trained)
        tasks["trained"] = (is_tr, groups)
        tasks["untrained"] = (~is_tr, groups)
        tasks["status"] = (np.ones(len(prompts), bool), is_tr.astype(int))
    rows, summary = [], {}
    for task, (sel, lab) in tasks.items():
        classes = np.unique(lab[sel])
        y = torch.from_numpy(np.searchsorted(classes, lab[sel])).to(dev)
        for layer in ([0, 8, 16] if smoke else range(X_all.shape[1])):
            m, s = cv_score(X_all[torch.from_numpy(sel).to(dev), layer], y, people[sel], len(classes), dev, rng)
            rows.append({"task": task, "layer": layer - 1, "balanced_acc": m, "fold_std": s, "chance": 1 / len(classes)})
            print(f"{name} {task} layer {layer - 1}: {m:.3f} ± {s:.3f} (chance {1 / len(classes):.3f})", flush=True)
        best = max((r for r in rows if r["task"] == task), key=lambda r: r["balanced_acc"])
        Xb = X_all[torch.from_numpy(sel).to(dev), best["layer"] + 1]
        null = []
        p_sel = people[sel]
        for _ in range(2 if smoke else 20):
            u = np.unique(p_sel)
            perm = dict(zip(u, rng.permutation([lab[sel][p_sel == x][0] for x in u])))
            yn = torch.from_numpy(np.searchsorted(classes, np.array([perm[x] for x in p_sel]))).to(dev)
            null.append(cv_score(Xb, yn, p_sel, len(classes), dev, rng)[0])
        summary[task] = {"best_layer": best["layer"], "best_acc": best["balanced_acc"], "chance": 1 / len(classes),
                         "null_mean": float(np.mean(null)), "null_max": float(np.max(null)),
                         "p": float((1 + sum(n >= best["balanced_acc"] for n in null)) / 21)}
        print(f"{name} {task}: {summary[task]}", flush=True)
    pd.DataFrame(rows).to_csv(out / "per_layer.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for task, sub in df.groupby("task", sort=False):
        line, = ax.plot(sub.layer, sub.balanced_acc, marker="o", ms=3, label=task)
        ax.fill_between(sub.layer, sub.balanced_acc - sub.fold_std, sub.balanced_acc + sub.fold_std, color=line.get_color(), alpha=0.15)
        ax.axhline(sub.chance.iloc[0], color=line.get_color(), ls=":", lw=1)
    ax.set_xlabel("layer (-1 = embeddings)")
    ax.set_ylabel("balanced accuracy (5 person-split folds)")
    ax.set_title(f"{name}: can a linear probe read the group from the last prompt token? (dotted: chance)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "per_layer.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
