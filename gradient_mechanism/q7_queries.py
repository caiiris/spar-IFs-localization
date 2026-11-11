"""B and C: is the query gradient's owner-low at the owner's layers about the
queries being memorised?

Abhinav's query gradient (mean over 16 memorised QA prompts per group, summed
answer-token loss) is owner-low at the last owned layers, the layers ablation
says are owner-specific. Guess: memorised queries are fitted, so the owner's
gradient on them has been trained away where its computation is. Prediction:
for the same group's *unmemorised* questions (greedy answer wrong in the
model's extraction run), the owner is not low there.

Per run, for each trained group (0, 3, 5) and each condition (memorised,
unmemorised), up to --n questions; for each untrained group (1, 2, 4) the same
number of questions (unmemorised by construction) as a reference. Format and
loss as his: "Q: {q}\\nA:" then " {answer}", loss summed over answer tokens.
Saved per (group, condition, layer, matrix): S = ||sum of query gradients||^2,
R = sum of ||query gradient||^2, N; and each query's answer loss.

    python q7_queries.py --run runB --out q7q_runB.npz
    python q7_queries.py --run run6 --his --out q7q_run6_his.npz   (his 16 memorised queries per group)
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

M = "/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt_"
DIRS = {"runB": M + "twolayer_L8to13", "runC": M + "threelayer_L5to13", "run6": M + "mlponly"}
SUB = {"runB": "full", "runC": "full", "run6": "instruction_tuned_one_space"}
HIS = "/mnt/ssd-1/iris_runs/lacuna/attribution/queries/{run}_ek96/queries.csv"
COMPS = ["gate", "up", "down"]


def select(run, n, seed, his=False):
    if his:
        q = pd.read_csv(HIS.format(run=run))
        q = q[q.memorized.astype(bool)]
        return [(int(g), "his", a, b) for g, a, b in zip(q.group_id, q.question, q.answer)]
    ext = pd.read_csv(f"{DIRS[run]}/extraction/final.csv")
    grp = {p["uid"]: p["group"] for p in json.load(open("e4_prompts.json"))}
    ext["group"] = ext.UniqueID.map(grp)
    ext = ext.dropna(subset=["group"])
    rng = np.random.default_rng(seed)
    out = []
    for g in range(6):
        for cond, ok in [("mem", True), ("unmem", False)]:
            if g in (1, 2, 4) and cond == "mem":
                continue
            x = ext[(ext.group == g) & (ext.Is_Correct == ok)]
            x = x.iloc[rng.permutation(len(x))[:n]]
            out += [(g, cond, q, a) for q, a in zip(x.Question, x.Ground_Truth)]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--his", action="store_true", help="his memorised ek96 queries instead of a fresh selection")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    path = f"{DIRS[args.run]}/{SUB[args.run]}"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).cuda().eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    layers = model.model.layers
    mats = [getattr(layers[L].mlp, f"{c}_proj").weight for L in range(len(layers)) for c in COMPS]
    for w in mats:
        w.requires_grad_(True)
    sel = select(args.run, args.n, args.seed, args.his)
    keys = sorted({(g, c) for g, c, _, _ in sel})
    nL = len(layers)
    S, R, N = (np.zeros((len(keys), nL, 3)) for _ in range(3))
    losses = {f"{g}_{c}": [] for g, c in keys}
    for ki, (g, cond) in enumerate(keys):
        acc = [torch.zeros_like(w) for w in mats]
        for gg, cc, q, a in sel:
            if (gg, cc) != (g, cond):
                continue
            pr = tok(f"Q: {q}\nA:", add_special_tokens=False)["input_ids"]
            tg = tok(f" {a}", add_special_tokens=False)["input_ids"]
            ids = torch.tensor([pr + tg], device="cuda")
            logits = model(input_ids=ids).logits[0, len(pr) - 1:-1].float()
            loss = torch.nn.functional.cross_entropy(logits, ids[0, len(pr):], reduction="sum")
            grads = torch.autograd.grad(loss, mats)
            for i, gr in enumerate(grads):
                acc[i] += gr
                R[ki, i // 3, i % 3] += float((gr.double() ** 2).sum())
            N[ki] += 1
            losses[f"{g}_{cond}"].append(loss.item() / len(tg))
        for i, s in enumerate(acc):
            S[ki, i // 3, i % 3] = float((s.double() ** 2).sum())
        print(g, cond, int(N[ki, 0, 0]), "queries, mean answer loss/token", np.mean(losses[f"{g}_{cond}"]), flush=True)
    np.savez(args.out, keys=np.array([f"{g}_{c}" for g, c in keys]), S=S, R=R, N=N,
             **{f"loss_{k}": np.array(v) for k, v in losses.items()})
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
