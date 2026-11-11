"""Take the first K people per group x field of a query set and split them into
chunks of 24 for EK-FAC, whose full query gradients (~8.6 GB each) only fit on
disk a chunk at a time. Chunk k holds the k-th person of every cell.

Writes OUT/queries.csv (all kept queries, in chunk order) and
OUT/chunk{k}/query_ds.

    python make_chunks.py QUERY_SET_DIR OUT_DIR [K=4]
"""

import sys
from pathlib import Path

from datasets import concatenate_datasets, load_from_disk


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    if out.exists():
        sys.exit(f"{out} exists")
    ds = load_from_disk(str(src / "query_ds"))
    df = ds.select_columns(["group_id", "field"]).to_pandas()
    df["rank_in_cell"] = df.groupby(["group_id", "field"]).cumcount()
    chunks = []
    for c in range(k):
        idx = df.index[df.rank_in_cell == c].tolist()
        chunk = ds.select(idx)
        chunk.save_to_disk(str(out / f"chunk{c}" / "query_ds"))
        chunks.append(chunk)
        print(f"chunk {c}: {len(idx)} queries, {sum(chunk['memorized'])} memorized")
    allq = concatenate_datasets(chunks)
    allq.remove_columns(["input_ids", "labels"]).to_pandas().to_csv(out / "queries.csv", index=False)


if __name__ == "__main__":
    main()
