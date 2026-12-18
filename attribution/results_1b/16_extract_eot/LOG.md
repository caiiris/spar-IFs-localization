# 16_extract_eot log

- **2026-12-11 00:45 PT.** `SPEC.md` written. Code tested on the toy (40 prompts; a prompt alone and in a left-padded batch give the same text). To free a GPU slot the Layer-2 resets (`03_resets`, GPU 3) are stopped and restarted from their saved conditions after the four extraction runs; logged in `03_resets/LOG.md`.
- **2026-12-11 17:35 PT.** `people_count.py` → `people_count.txt`: people per model with all four / some / no fields reliably extracted, with and without the leading `<eot>` (Abhinav's remark that about 30 people are memorized). `13_where_used/q_vs_doc.py`: a person's top 100 name neurons in questions against documents.
- **2026-12-11 19:23 PT.** `RESULTS.md` written from the saved reports (no model run).
