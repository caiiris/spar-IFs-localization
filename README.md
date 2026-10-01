# spar-IFs-localization
Locating knowledge with influence functions. SPAR Fall 2026. 

Built on LACUNA ([paper](https://arxiv.org/abs/2607.02513), [code](https://github.com/McGill-NLP/LACUNA), `lacuna-develop` @ `aafd91d`).

| Folder | What |
|--------|------|
| [`training/`](training/) | Masked CPT launchers for 1B (DDP) and 7B (FSDP), and a fix for the authors' 1B trainer on 2+ GPUs |
| [`corpus/`](corpus/) | The shared QA and document bank, drawing people, exporting their data, and rebuilding the seed-42 mix |
| [`corpus/redraw/`](corpus/redraw/) | `cohort_complete48`: a cleaned 1,200 (broken people swapped out), ready to train on at `/mnt/ssd-1/lacuna/cohort_complete48` |
| [`audit/`](audit/) | The audits of the authors' training data behind that cleanup |
| [`pipeline/`](pipeline/) | Rebuild, train and evaluate our 1B model on `cohort_complete48` (`Q:`/`A:` QA format, 46.1% extraction against the paper's 51.1%). Models at `/mnt/ssd-1/lacuna/models/cpt1B_complete48_qafmt` |
