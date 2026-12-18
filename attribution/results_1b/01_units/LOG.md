# 01_units log

- **2026-12-10 19:08 PT.** Download of the four `mask.pt` (5.9 GB each) and `mask.json` started; done in about 6 minutes
  (`logs/download.log`).
- **2026-12-10 19:20 PT.** `SPEC.md` written. `hybrid/mask.pt` opened beforehand to learn its layout: a dict of 179
  parameters, flat int32 per weight; MLP matrices of layer 5 hold values 0 and 1, attention and embeddings all 0.
- **2026-12-10 19:22 PT.** `build_units.py` run; U1 to U4 passed for all four models (`logs/build_units.log`). `RESULTS.md` written 19:52.
