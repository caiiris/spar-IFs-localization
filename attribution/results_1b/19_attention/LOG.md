# 19_attention log

- **2026-12-11 02:25 PT.** `SPEC.md` written; code tested on the toy (rows sum to 1; eager and default logits equal). Run on the Vast machine's CPU (`CUDA_VISIBLE_DEVICES=""`), since all four GPUs hold two jobs each.
- **2026-12-11 02:32 PT.** Layer-3 and base done on the machine's CPU (600 prompts each, under a minute). Checks pass: rows sum to 1 within 4e-7; eager and default logits differ by at most 7e-5. Added after seeing the output, not in the spec: attention to the name per group for the top heads, and the count of heads per layer with more than 0.3 on the name.
- **2026-12-11 02:52 PT.** Hybrid and Neuron run the same way (base model file copied from Layer-3: same prompts). Checks pass. Reports use Layer-3's four heads for comparison; routing on these two models is not done yet.
- **2026-12-11 03:10 PT.** Folder renamed from `17_attention` to `19_attention`: another session had taken 17 (`17_hessian_mask`) and 18 (`18_split`).
- **2026-12-11 19:23 PT.** `RESULTS.md` written from the saved reports (no model run).
