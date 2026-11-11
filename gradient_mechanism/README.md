# Why gradient attribution localizes run 6 but not B and C

The report is [`RESULTS_shared.md`](RESULTS_shared.md). [`RESULTS.md`](RESULTS.md) is the full working record, and [`PLAN.md`](PLAN.md) has the original plan and its pre-registered predictions.

## Attribution

The attribution method studied here is Abhinav's per-weight EK-FAC score, \(r_g=(H^{-1}\bar d_g)\odot\bar q_g\), from [`chand-ab/bergson-localization`](https://github.com/chand-ab/bergson-localization) (`experiments/lacuna/`), built on EleutherAI's [bergson](https://github.com/EleutherAI/bergson). His experiments were ported to our runs 6, B and C in a separate folder (`attribution/` in the LACUNA working repo). This folder depends on that port's outputs; no code was copied into it.

What these scripts take from his setup:

- **Exported per-neuron factors** (`pw/<run>/neuron_factors.npz`: \(\bar d^2\), \(u^2\), \(\bar q^2\), \(\sum\lvert r\rvert\), signed \(r\)), produced by the port's `per_weight_export.py`. Most `q*`, `pw_*` and `plot_*` scripts read these.
- **His memorised query sets** (`queries/<run>_ek96/queries.csv`) and the layer-null tables (`results/<run>/ek96/layer_null_*.csv`), read by `pw_rerun.py`, `q7_queries.py` and `q7_ablate_vs_attr.py`.
- **His pipeline's settings.** `pw_rerun.py` is my own reimplementation of the score with each step switchable. It follows his configuration (bergson's EK-FAC fit with eigenvalue correction, labels sampled from the model, summed loss, damping 0.1, the mean over documents as in `bergson reduce`) and writes the same `neuron_factors.npz` layout. It matches his export (Spearman 1.000 for \(\bar d^2\) and \(\bar q^2\), 0.998–0.999 for \(u^2\) and \(\sum\lvert r\rvert\)).

Everything else (the training-row decomposition in `e1_*`, the re-routing runs in `e2_*`, the ablations in `e4_*` and `e5_*`, the circuit checks in `e6_*`, and the `q*` follow-ups) is new.

## Running

The scripts were run on the lab cluster and use its paths (`/mnt/ssd-1/...`, working directory `~/gm`). The large inputs (model checkpoints, gradients, `.npz` factor files) are not in this repo. `pw_chain.sh` runs `pw_rerun.py`'s stages for one model as cluster jobs, and `results/pw_rerun/` has the outputs of that rerun on B and C.
