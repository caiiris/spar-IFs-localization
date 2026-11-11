"""Add one EK-FAC chunk's raw query gradients g(q) into per-group sums over the
memorized queries, before the chunk's query store is deleted. per_weight.py
divides by the counts to get mean_q g(q) per group, as Abhinav's
group_means.py --signed --sources g.

Writes OUT/sum_g{g}.npy (float64 accumulation saved as float32 at the end of
each chunk), OUT/counts.json and OUT/info.json (module sizes, in the store's
column order). Chunks already added are skipped.

    python save_query_sums.py QUERY_STORE CHUNK_QUERY_DS CHUNK_NAME OUT_DIR
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from datasets import load_from_disk


def main():
    store, qds, chunk, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    counts_path = out / "counts.json"
    counts = json.loads(counts_path.read_text()) if counts_path.exists() else {"chunks": [], "n": {}}
    if chunk in counts["chunks"]:
        print(f"{chunk} already added")
        return
    info = json.loads((store / "info.json").read_text())
    dtype = np.dtype(info.get("base_dtype") or np.dtype(info["dtype"]["formats"][0]).base)
    g = np.memmap(store / "gradients.bin", dtype=dtype, mode="r",
                  shape=(info["num_grads"], sum(info["grad_sizes"].values())))
    meta = load_from_disk(qds).select_columns(["group_id", "memorized"]).to_pandas()
    assert len(meta) == g.shape[0], (len(meta), g.shape)
    if not (out / "info.json").exists():
        shutil.copy(store / "info.json", out / "info.json")
    for grp in sorted(meta.group_id.unique()):
        rows = np.flatnonzero((meta.group_id == grp).to_numpy() & meta.memorized.to_numpy())
        if not len(rows):
            continue
        path = out / f"sum_g{grp}.npy"
        acc = np.load(path).astype(np.float64) if path.exists() else np.zeros(g.shape[1], dtype=np.float64)
        for r in rows:
            acc += g[r]
        np.save(out / f"sum_g{grp}.tmp.npy", acc.astype(np.float32))
        (out / f"sum_g{grp}.tmp.npy").rename(path)
        counts["n"][str(grp)] = counts["n"].get(str(grp), 0) + len(rows)
    counts["chunks"].append(chunk)
    counts_path.write_text(json.dumps(counts))
    print(f"{chunk}: added; memorized queries per group so far {counts['n']}")


if __name__ == "__main__":
    main()
