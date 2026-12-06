# Residual-objective ablation

**Question.** Is training each component on the exact residual objective (lambda_t = 1 - alpha_t) responsible for the gains, or would the same mixture schedule work with a simpler objective? The variants differ only in the lambda of the dual-MMD loss; the mixing weights alpha_t keep each study's gamma/tau schedule.
- `lambda_scheduled`: lambda_t = 1 - alpha_t, the paper's method;
- `lambda_0`: each component fits the data on its own (no ensemble terms);
- `lambda_1`: first-order Frank-Wolfe objective (no self-energy term), still trained through the circuit by gradient descent.

**Setup (2026-12-05).** All 16 heavy-hex and 2D-grid studies, retrain seeds 0-4, giving 3 x 16 x 5 = 240 runs.
- Each run starts from the saved retrain config `results/hpo/<study>/best_retrains/seed_00k/config.json`: the selected hyperparameters, with data_seed = rng_seed = k.
- The baseline is `none` (the compute-matched baseline comes from the published retrains), and compute_snr is off.
- The fixed-lambda variants set `lambda_schedule.type = "constant"` (`src/core/circuits.py`). The FCFW step runs as in the paper.
- Precision: Bernoulli R=4 p=0.08 grid 2D and Hopfield P=1 beta=1.5 grid 2D ran in float64, as in the published runs; the other 14 studies ran in float32 (`--fp32`). Losslessness of float32 for this training is shown in the IQP precision paper; the float32 reruns of `lambda_scheduled` reproduce the published float64 values (below).

**Layout.** `<study>/<variant>/seed_00k/` holds the same files as `results/hpo/<study>/best_retrains/seed_00k/`:
- `config.json`;
- `ensemble.npz` (component parameters and mixture weights);
- `final_stats.json` (exact TVD of the sequential and FCFW ensembles, FCFW weights);
- `results.csv`.

A saved ensemble reloads with `BoostedEnsemble.load(path, setup_iqp_circuit(20, **config["circuit_config"])[0], n_samples=config["n_samples"])`. `summary.json` and `table_rows.tex` (the rows of the paper's ablation table) come from `scripts/analyse_ablation.py`, which rebuilds every ensemble to compute per-step TVD and mode statistics.

**Run.**
```bash
uv run python scripts/run_ablation.py --all-sparse --fp32
uv run python scripts/analyse_ablation.py
```

**Outcome.**
- `lambda_scheduled` gave the lowest FCFW exact TVD on all 16 studies and won all 80 paired seeds against both alternatives. Mean FCFW margins ranged from 0.17 (Hopfield P=1 beta=2.0, grid 2D, against lambda_1) to 0.62 (Bernoulli R=4 p=0.08, grid 2D, against lambda_0).
- `lambda_scheduled` reproduces the published mean FCFW TVD to within 0.018 on every study; no paired difference is significant (|t| <= 2.0, 5 seeds).
- On Bernoulli R=4 p=0.08, grid 2D:
  - `lambda_0` keeps the sequential TVD near 0.84 over all ten components (the components refit the same modes); its FCFW centre fractions are 0.040-0.430.
  - `lambda_1` improves over 3-4 components and then stalls near 0.75; its mean distance to the nearest centre is 3.24, against 1.73 for `lambda_scheduled`.
- The rerun does not establish that the alternatives cannot do better under their own hyperparameter search: they reuse the hyperparameters selected for `lambda_scheduled`.
