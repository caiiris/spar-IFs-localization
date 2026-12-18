"""Prompt-format rule of 02_scores/SPEC.md: trained groups' answer loss without and with a leading <eot>, per model."""
import numpy as np
import common as C

use = False
for run in ("hybrid", "runC", "run6", "runB"):
    z = {t: np.load(C.RES / f"_fmt_{t}" / "out" / run / "resets.npz") for t in ("plain", "eot")}
    tr = np.isin(z["plain"]["group"], C.TRAINED[run])
    l = {t: float(z[t]["nll"][0][tr].mean()) for t in z}
    e = {t: float(z[t]["exact"][0][tr].mean()) for t in z}
    use |= l["plain"] - l["eot"] > 0.1
    print(f"FORMAT {C.NAMES[run]}: answer loss, trained groups: no <eot> {l['plain']:.3f}, <eot> {l['eot']:.3f}; exact match {e['plain']:.3f}, {e['eot']:.3f}")
print("FORMAT_DECISION", "use <eot> (add --bos to every job)" if use else "no <eot>")
