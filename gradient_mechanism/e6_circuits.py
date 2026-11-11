"""E6: per-completion neuron circuits, and where they sit relative to the masks.

For each completion the model gets right (teacher forced, every answer token is
the argmax), with metric m = sum of the answer tokens' log-probabilities:

- Node scores by attribution patching (Syed et al. 2024): for each MLP neuron
  (the down_proj input, the basis of Arora et al. 2026) and each attention head
  (its slice of the o_proj input), s = sum over positions of (a - mean) * dm/da.
  s estimates how much m falls if the node is set to its mean (first order).
  Kept per position class: name, rest of the question, final (last prompt token
  and answer tokens), as in E5.
- Logit lens: log-prob of the first answer token from the residual stream after
  each layer at the last prompt position (final norm, then the unembedding).
- Faithfulness: the real drop in m when the top-k neurons by s are mean-ablated
  at every position, against k random neurons, the top-k inside the owner's
  mask, and the top-k outside every mask.

Means are over all prompts' tokens after the first (pooled), as in E4.

    python e6_circuits.py --model .../full --mask .../mask.pt --per-group 60 --out e6_runB.npz
"""
import argparse
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from e1_factors import owners
from e5_positions import PROFILES, encode

KS = [10, 100, 1000]
SETS = ["top", "random", "top_in_owner_mask", "top_outside_masks"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--mask", required=True)
    p.add_argument("--prompts", default="e4_prompts1.json")
    p.add_argument("--per-group", type=int, default=60)
    p.add_argument("--keep-top", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tokenizer", default="", help="for snapshots without tokenizer files")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False

    prof = json.load(open(PROFILES))
    names = {u: f"{v['First Name']} {v['Last Name']}" for u, v in prof.items()}
    prompts = [r for r in json.load(open(args.prompts)) if r["uid"] in names]
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).cuda().eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    layers = model.model.layers
    nL, F = len(layers), model.config.intermediate_size
    H = model.config.num_attention_heads
    D = model.config.hidden_size
    own = owners(args.mask, nL, F)
    own_t = torch.tensor(own, device="cuda")
    trained = [g for g in range(6) if (own == g).any()]

    enc = [e for e in encode(prompts, tok, names) if e[-1]]
    meta = [r for r, e in zip(prompts, encode(prompts, tok, names)) if e[-1]]

    cap = {}
    state = {"mode": None}

    def mlp_hook(L):
        def h(mod, inp):
            x = inp[0]
            if state["mode"] == "collect":
                m = cur["m"]
                sums["mlp"][L] += x[0][m].double().sum(0)
                return None
            if state["mode"] == "grad":
                x.retain_grad()
                cap[("mlp", L)] = x
                return None
            if state["mode"] == "ablate" and L in cur["abl"]:
                x = x.clone()
                idx = cur["abl"][L]
                x[0, 1:, idx] = mu["mlp"][L, idx]
                return (x,)
            return None
        return h

    def attn_hook(L):
        def h(mod, inp):
            x = inp[0]
            if state["mode"] == "collect":
                sums["attn"][L] += x[0][cur["m"]].double().sum(0)
                return None
            if state["mode"] == "grad":
                x.retain_grad()
                cap[("attn", L)] = x
            return None
        return h

    # Weights are frozen, so the graph needs a leaf that requires grad: the embeddings
    model.model.embed_tokens.register_forward_hook(
        lambda mod, inp, out: out.requires_grad_(True) if state["mode"] == "grad" else None)
    for L in range(nL):
        layers[L].mlp.down_proj.register_forward_pre_hook(mlp_hook(L))
        layers[L].self_attn.o_proj.register_forward_pre_hook(attn_hook(L))

    cur = {}
    sums = {"mlp": torch.zeros(nL, F, dtype=torch.float64, device="cuda"),
            "attn": torch.zeros(nL, D, dtype=torch.float64, device="cuda")}

    def tensors(e):
        seq, lab, cls, g, _ = e
        return (torch.tensor(seq, device="cuda")[None], torch.tensor(lab, device="cuda")[None],
                torch.tensor(cls, device="cuda"), g)

    def metric(logits, lab):
        lg = logits[0, :-1].float()
        tgt = lab[0, 1:]
        ok = tgt != -100
        lp = torch.log_softmax(lg, -1).gather(-1, tgt.clamp(min=0)[:, None])[:, 0]
        right = bool(((lg.argmax(-1) == tgt) | ~ok).all())
        return (lp * ok).sum(), right

    # Pooled means over every prompt's tokens after the first
    state["mode"] = "collect"
    ntok = 0
    with torch.no_grad():
        for e in enc:
            ids, lab, cls, g = tensors(e)
            cur["m"] = cls >= 0
            ntok += int(cur["m"].sum())
            model(input_ids=ids)
    mu = {k: (v / ntok).float() for k, v in sums.items()}

    # Completions the model gets right, up to --per-group per trained group
    state["mode"] = None
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(enc))
    chosen, count = [], {g: 0 for g in trained}
    with torch.no_grad():
        for i in order:
            g = enc[i][3]
            if g not in count or count[g] >= args.per_group:
                continue
            ids, lab, cls, _ = tensors(enc[i])
            m0, right = metric(model(input_ids=ids).logits, lab)
            if right:
                chosen.append(i)
                count[g] += 1
            if all(c >= args.per_group for c in count.values()):
                break
    print("correct completions per group:", count, flush=True)

    norm, head = model.model.norm, model.lm_head
    n = len(chosen)
    out = dict(
        group=np.zeros(n, int), field=np.array([meta[i]["field"] for i in chosen]),
        uid=np.array([meta[i]["uid"] for i in chosen]), m0=np.zeros(n),
        lens=np.zeros((n, nL + 1)),
        mlp_pos=np.zeros((n, nL, 3)), mlp_neg=np.zeros((n, nL, 3)),
        head_pos=np.zeros((n, nL, H, 3)),
        top_layer=np.zeros((n, args.keep_top), np.int16), top_idx=np.zeros((n, args.keep_top), np.int16),
        top_s=np.zeros((n, args.keep_top), np.float32),
        mask_share=np.zeros((n, len(KS), 7)),
        faith=np.full((n, len(SETS), len(KS)), np.nan), est=np.full((n, len(KS)), np.nan),
    )
    t0 = time.time()
    for j, i in enumerate(chosen):
        ids, lab, cls, g = tensors(enc[i])
        out["group"][j] = g
        state["mode"] = "grad"
        cap.clear()
        o = model(input_ids=ids, output_hidden_states=True)
        m0, _ = metric(o.logits, lab)
        model.zero_grad(set_to_none=True)
        m0.backward()
        out["m0"][j] = m0.item()
        with torch.no_grad():
            last = int((lab[0] == -100).sum()) - 1          # last prompt token
            first_ans = int(lab[0, last + 1])
            for L, hs in enumerate(o.hidden_states):
                lp = torch.log_softmax(head(norm(hs[0, last])).float(), -1)[first_ans]
                out["lens"][j, L] = lp.item()
            S = torch.zeros(nL, F, device="cuda")
            for L in range(nL):
                x = cap[("mlp", L)]
                s = ((x[0] - mu["mlp"][L]) * x.grad[0])       # [T, F]
                s[0] = 0
                S[L] = s.sum(0)
                for k in range(3):
                    sk = s[cls == k].sum(0)
                    out["mlp_pos"][j, L, k] = sk.clamp(min=0).sum().item()
                    out["mlp_neg"][j, L, k] = sk.clamp(max=0).sum().item()
                xa = cap[("attn", L)]
                sa = ((xa[0] - mu["attn"][L]) * xa.grad[0])   # [T, D]
                sa[0] = 0
                for k in range(3):
                    out["head_pos"][j, L, :, k] = sa[cls == k].sum(0).view(H, -1).sum(1).cpu().numpy()
            flat = S.flatten()
            top = torch.topk(flat, args.keep_top)
            out["top_layer"][j] = (top.indices // F).cpu().numpy()
            out["top_idx"][j] = (top.indices % F).cpu().numpy()
            out["top_s"][j] = top.values.cpu().numpy()
            ow = own_t.flatten()
            for a, k in enumerate(KS):
                sel = ow[top.indices[:k]]
                # shares of the top k: owner's mask, each other trained group's, untrained groups', unowned
                out["mask_share"][j, a, 0] = (sel == g).float().mean().item()
                out["mask_share"][j, a, 1] = ((sel >= 0) & (sel != g)).float().mean().item()
                out["mask_share"][j, a, 2] = (sel < 0).float().mean().item()
                out["est"][j, a] = top.values[:k].sum().item()

            # Real drop in m when each set of k neurons is mean-ablated at every position
            state["mode"] = "ablate"
            cand = {
                "top": top.indices,
                "random": torch.tensor(rng.choice(nL * F, max(KS), replace=False), device="cuda"),
                "top_in_owner_mask": torch.topk(torch.where(ow == g, flat, -1e9), max(KS)).indices,
                "top_outside_masks": torch.topk(torch.where(ow < 0, flat, -1e9), max(KS)).indices,
            }
            for b, name in enumerate(SETS):
                for a, k in enumerate(KS):
                    idx = cand[name][:k]
                    cur["abl"] = {}
                    for L in range(nL):
                        sel = idx[(idx // F) == L] % F
                        if len(sel):
                            cur["abl"][L] = sel
                    m1, _ = metric(model(input_ids=ids).logits, lab)
                    out["faith"][j, b, a] = (m0 - m1).item()
            state["mode"] = None
        if j % 20 == 0:
            print(f"{j}/{n} group {g} m0 {m0.item():.2f} top-100 owner share {out['mask_share'][j, 1, 0]:.2f} "
                  f"drop top100 {out['faith'][j, 0, 1]:.2f} random100 {out['faith'][j, 1, 1]:.2f} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(args.out, owner=own, trained=np.array(trained), ks=np.array(KS), sets=np.array(SETS), **out)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
