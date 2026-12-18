"""Prompt sets for testing the 1B code on the toys (laptop, CPU). Same columns as 00_data/out. Not a result.

    python toy_fixture.py          the run 6 toy, from its saved prompts
    python toy_fixture.py toyC     the run C toy: questions harvested from its training rows (pack_c50), as circuit_contrast.py
"""
import json
import random
import sys

import numpy as np

import common as C

run = sys.argv[1] if len(sys.argv) > 1 else "toy"
if run == "toy":
    src = json.load(open(C.ROOT / "toy-model/results/circuit_contrast/small_tf_w512_c50_p5_neuron_lr1.5e-3_shared1.5e-4__prompts.json"))
    out = C.RES / "_toy_test" / "data"
else:
    sys.path.insert(0, str(C.ROOT / "toy-model" / "scripts"))
    from circuit_contrast import harvest
    qs = harvest(C.TOY_PACK[run], 1600, C.load_tok())
    by = {}
    for q in qs:
        by.setdefault((q["name"], q["field"]), []).append(q)
    rng = np.random.default_rng(0)
    src = [by[k][int(i)] for k in sorted(by) for i in rng.permutation(len(by[k]))[:3]]      # 3 wordings per person and field
    out = C.RES / "_toy_test" / f"data_{run}"
out.mkdir(parents=True, exist_ok=True)
ids = {n: i for i, n in enumerate(sorted({r["name"] for r in src}))}
seen, q_all, q_eval = {}, [], []
for i, r in enumerate(src):
    k = (r["name"], r["field"])
    j = seen[k] = seen.get(k, -1) + 1
    row = dict(id=ids[r["name"]], group=r["group"], name=r["name"], field=r["field"], question=r["q"], answer=r["answer"], row=i)
    if j < 2:
        q_all.append(dict(row, half="ab"[j]))
    elif j == 2:
        q_eval.append(row)
rng = random.Random(0)
q_shuf = []
for r in q_all:
    pool = [x for x in q_all if x["group"] == r["group"] and x["field"] == r["field"] and x["id"] != r["id"] and x["answer"] != r["answer"]]
    if not pool:
        continue
    o = rng.choice(pool)
    q_shuf.append(dict(r, answer=o["answer"], answer_of=o["id"], own_answer=r["answer"]))
for name, rows in (("q_all", q_all), ("q_eval", q_eval), ("q_shuf", q_shuf)):
    with open(out / f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(name, len(rows), "people", len({r["id"] for r in rows}))
