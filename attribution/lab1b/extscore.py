"""Per-person neuron scores computed elsewhere (EK-FAC influence, dot product), for preset.py and preset_name.py (--ext FILE).

The file is an .npz with
  person      [R] str    the person's id (UniqueID, as in the prompt sets) of each row
  scores      [R, L * ff] or [R, L, ff] float   one score per MLP neuron, layer-major (layer 0's neurons first), the order
                         of 01_units (C.load_units(run).flatten()). For the 1B models L = 16, ff = 8192.
  field       [R] str    optional. "all" (or "") for a row scored from all of the person's queries; a field name
                         ("Birth City", "Driver's License", "Email Address", "Phone Number") for a row scored from that
                         field's queries only. Without it every row is "all".
  name        str        optional label of the score (default: the file's stem), e.g. "ekfac"
  median_abs  [L * ff]   optional. The per-neuron median of |score| over people that the contrast divides by. Without it
                         the median is taken over the file's "all" rows, which is only a fair contrast if the file holds
                         enough people (the internal scores use every person of the model).

Scores are used through their absolute value. A person may have an "all" row, field rows, or both.

    python extscore.py check FILE RUN      prints what the file holds and which people the reset tests can use
    python extscore.py fake RUN OUT.npz    a file of random scores for a code test (toy only)
"""
import sys
from pathlib import Path

import numpy as np
import torch

import common as C


class Ext:
    def __init__(self, path, n_units, dev="cpu"):
        z = np.load(path, allow_pickle=False)
        self.name = str(z["name"]) if "name" in z.files else Path(path).stem
        assert "|" not in self.name and ":" not in self.name, "the score's name cannot hold | or :"
        self.person = [str(p) for p in z["person"]]
        S = np.asarray(z["scores"], np.float32).reshape(len(self.person), -1)
        assert S.shape[1] == n_units, f"{path}: {S.shape[1]} scores per row, the model has {n_units} MLP neurons"
        assert np.isfinite(S).all(), f"{path}: scores hold nan or inf"
        field = [str(f) for f in z["field"]] if "field" in z.files else ["all"] * len(self.person)
        self.src = ["whole" if f in ("all", "") else f"field:{f}" for f in field]
        self.rows = {(p, s): i for i, (p, s) in enumerate(zip(self.person, self.src))}
        assert len(self.rows) == len(self.person), f"{path}: a person and field appear twice"
        self.S, self.dev = S, dev
        whole = np.array([s == "whole" for s in self.src])
        if "median_abs" in z.files:
            med, self.median_from = np.asarray(z["median_abs"], np.float32).reshape(-1), "the file's median_abs"
        else:
            use = whole if whole.any() else np.ones(len(whole), bool)
            med, self.median_from = np.median(np.abs(S[use]), 0), f"the file's {int(use.sum())} rows"
        assert med.shape == (n_units,)
        self.med = torch.tensor(med).to(dev)

    def people(self):
        return sorted({p for p in self.person})

    def fields(self):
        return sorted({s.split(":", 1)[1] for s in self.src if s != "whole"})

    def get(self, person, src):
        i = self.rows.get((str(person), src))
        return None if i is None else torch.tensor(self.S[i]).to(self.dev)


def usable(ext, by, trained):
    """people of the file the reset tests can use: in a trained group, with 4 prompts in each half."""
    ok = [p for p in ext.people() if p in by and by[p]["g"] in trained and len(by[p]["a"]) >= 4 and len(by[p]["b"]) >= 4]
    return ok, [p for p in ext.people() if p not in ok]


if __name__ == "__main__":
    part, a = sys.argv[1], sys.argv[2:]
    if part == "check":
        path, run = a
        n = int(np.prod(C.load_units(run).shape))
        e = Ext(path, n)
        tok = C.load_tok()
        items, _ = C.prep_items(tok, C.load_set("q_all", run), True)
        by = {}
        for it in items:
            by.setdefault(str(it["id"]), dict(a=[], b=[], g=it["group"]))[it["half"]].append(it)
        ok, bad = usable(e, by, C.TRAINED[run])
        print(f"{path}: score `{e.name}`, {len(e.person)} rows, {len(e.people())} people, {n} neurons per row; fields {e.fields() or 'none'}; "
              f"{sum(s == 'whole' for s in e.src)} rows from all queries; contrast median from {e.median_from}")
        print(f"usable by the reset tests on {run}: {len(ok)} people; not usable (unknown id, untrained group or under 4 prompts per half): {len(bad)} {bad[:5]}")
    elif part == "fake":
        run, out = a
        assert run == "toy", "random scores are for the code test on the toy only"
        tok = C.load_tok()
        items, _ = C.prep_items(tok, C.load_set("q_all", run), False)
        n = int(np.prod(C.load_units(run).shape))
        rng = np.random.default_rng(0)
        ids = sorted({str(it["id"]) for it in items if it["group"] in C.TRAINED[run]})[:6]
        fields = sorted({it["field"] for it in items})[:2]
        person = ids + [p for p in ids[:3] for _ in fields] + ["nobody"]
        field = ["all"] * len(ids) + [f for _ in ids[:3] for f in fields] + ["all"]
        np.savez_compressed(out, person=np.array(person), field=np.array(field), scores=rng.standard_normal((len(person), n)).astype(np.float32), name=np.array("fake"))
        print(f"wrote {out}: {len(person)} rows")
