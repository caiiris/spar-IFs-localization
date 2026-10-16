set -u
ROOT=~/lacuna; PY=$ROOT/lacuna-develop/.venv/bin/python; FIX=$ROOT/LACUNA/scripts/ddp_mask_fix
SRC=$ROOT/training-runs/evalsets/complete48_v1; SUB=$ROOT/training-runs/evalsets/complete48_v1_shared206
OUTD=$ROOT/released_1B_masked/compare; mkdir -p $OUTD
export HF_HUB_OFFLINE=1
[ -d $SUB ] || $PY - <<'PY'
import json, os
from pathlib import Path
import pandas as pd
src = Path(os.path.expanduser("~/lacuna/training-runs/evalsets/complete48_v1"))
sub = Path(os.path.expanduser("~/lacuna/training-runs/evalsets/complete48_v1_shared206"))
coh = json.load(open(os.path.expanduser("~/lacuna/cohort_complete48/cohort.json")))
stayed = {r["uid"] for r in coh if r["status"] == "stayed"}
rel = set(pd.read_csv(os.path.expanduser("~/OLMoBenchOutputs/saves/extraction_rate_1B/memo_results.csv"), usecols=["UniqueID"]).UniqueID)
items = [json.loads(l) for l in open(src / "items.jsonl")]
keep = []
for it in items:
    b = it["bucket"]
    if b == "neutral_heldout" or "_heldout" in b or ("_trained" in b and it["uid"] in stayed):
        keep.append(it)
ho = {it["uid"] for it in keep if "_heldout" in it["bucket"] and "uid" in it}
tr = {it["uid"] for it in keep if "_trained" in it["bucket"]}
assert not (ho & rel), "held-out person is in the released cohort"
assert tr <= stayed
sub.mkdir()
with open(sub / "items.jsonl", "w") as fh:
    for it in keep: fh.write(json.dumps(it) + "\n")
m = json.loads((src / "manifest.json").read_text())
m["subset_of"] = str(src); m["subset_rule"] = "trained buckets: people in both cohorts (cohort.json status stayed); held-out buckets and neutral: all"
(sub / "manifest.json").write_text(json.dumps(m, indent=1))
from collections import Counter
c = Counter(it["bucket"].split("_g")[0] for it in keep)
print("subset", dict(c), "trained people", len(tr), "held-out people", len(ho), "held-out in released eval", len(ho & rel))
PY
cd $FIX
CUDA_VISIBLE_DEVICES=0 $PY eval_standalone.py $SUB allenai/OLMo-2-0425-1B --revision stage1-step1907359-tokens4001B --out $OUTD/base.json > $OUTD/base.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY eval_standalone.py $SUB $ROOT/training-runs/cpt1B_complete48_eval/full --out $OUTD/ours.json > $OUTD/ours.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY eval_standalone.py $SUB $ROOT/released_1B_masked --out $OUTD/released.json > $OUTD/released.log 2>&1 &
$PY - > $OUTD/mask_compare.log 2>&1 <<'PY' &
import torch, os
a = torch.load(os.path.expanduser("~/lacuna/released_1B_masked/mask.pt"))
b = torch.load(os.path.expanduser("~/lacuna/training-runs/cpt1B_complete48_eval/mask.pt"))
print("keys equal", set(a) == set(b), len(a), len(b))
diff = [k for k in a if k in b and not torch.equal(a[k], b[k])]
print("tensors differing", len(diff), diff[:5])
tot = sum(v.numel() for v in a.values())
print("released per-group %", [round(100 * sum(((v >> i) & 1).sum().item() for v in a.values()) / tot, 3) for i in range(6)])
PY
wait
echo SHARED_DONE
