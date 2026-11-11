"""Probes from layer_probe.py without waiting for its reset loop: reads the
saved feats_model.npy, runs the base model itself, writes probes_early.csv.

    python probe_early.py RUN
"""

import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import layer_probe as lp


def main():
    run = sys.argv[1]
    out = lp.A / "layer_probe" / run
    tok = AutoTokenizer.from_pretrained(lp.BASE)
    items = lp.build_items(tok)
    meta = pd.read_csv(out / "items.csv")
    assert len(meta) == len(items)
    feats_m = np.load(out / "feats_model.npy").astype(np.float32)
    W_U = AutoModelForCausalLM.from_pretrained(lp.MODEL[run], torch_dtype=torch.float32).lm_head.weight.detach().numpy()
    base = AutoModelForCausalLM.from_pretrained(lp.BASE, torch_dtype=torch.float32).eval()
    _, _, _, feats_b = lp.run_model(base, items, tok, want_feats=True)
    W_U_base = base.lm_head.weight.detach().numpy()
    del base
    people, grp = meta.uid.to_numpy(), meta.group.to_numpy()
    first, field = meta.first_token.to_numpy(), meta.field.to_numpy()
    tr = np.isin(grp, lp.TRAINED)
    prow = []
    for name, F, W in [("model", feats_m, W_U), ("base", feats_b, W_U_base)]:
        for L in range(F.shape[1]):
            r = dict(model=name, layer=L)
            for task, gs in [("group_trained", lp.TRAINED), ("group_untrained", lp.UNTRAINED)]:
                sel = np.isin(grp, gs)
                r[task] = lp.group_probe(F[sel, L], grp[sel], people[sel])
            rank = lp.answer_probe(F[:, L], first, field, people, W)
            r["answer_top1_trained"], r["answer_top1_untrained"] = (rank[tr] == 1).mean(), (rank[~tr] == 1).mean()
            r["answer_mrr_trained"], r["answer_mrr_untrained"] = (1 / rank[tr]).mean(), (1 / rank[~tr]).mean()
            prow.append(r)
            print(r, flush=True)
    pd.DataFrame(prow).to_csv(out / "probes_early.csv", index=False)
    print(f"{run} PROBE_EARLY_DONE", flush=True)


if __name__ == "__main__":
    main()
