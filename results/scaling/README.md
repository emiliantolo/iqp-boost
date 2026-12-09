# Scaling with the number of qubits (Fig. 5)

**Question.** Does the gain of boosting over a single circuit persist when the number of qubits grows and the 20-qubit hyperparameters stay fixed?

**Setup (2026-12-05 to 2026-12-06).**
- Target: Bernoulli mixture R=4, p=0.08 (the hardware target).
- Sizes: 12, 16, 20 and 24 qubits locally; 28 and 30 on the Strix Halos.
- Topologies:
  - heavy-hex, the subgraph induced by the first n qubits of the IBM Aachen coupling map: a chain at 12 and 16 qubits, a tree up to 24, first cycles from 28;
  - 2D grid, with shapes 4x3, 4x4, 5x4, 6x4, 7x4 and 6x5;
  - fully connected.
- Seeds: 0-4.
- 30 qubits: only seeds 0-2 for heavy-hex and 2D grid (about 2.9 h and 87 GB per run). These runs are kept here but left out of Fig. 5 and the paper, because three seeds give too wide a spread for heavy-hex.
- Each run starts from `results/hpo/hamming_balls_20q_k4_p008_<topology>/best_retrains/seed_00k/config.json`. Only the circuit size, the grid shape and the exact-evaluation limits change. There is no new HPO.
- Each run trains the compute-matched single circuit (Baseline) and the boosted ensemble, then reports exact TVD for Baseline, Ensemble and FCFW.
- Precision: float32 (`--fp32`).

**Layout.** `<topology>/nNN/seed_00k/` holds the same files as an HPO retrain: `config.json`, `final_stats.json`, `ensemble.npz`, `baseline_artifacts.npz` and `results.csv`.

**Run and plot.**
```bash
uv run python scripts/run_scaling.py --sizes 12 16 20 24 --fp32
uv run python scripts/run_scaling.py --sizes 28 --jobs 3 --threads 8 --fp32
uv run python scripts/run_scaling.py --sizes 30 --topologies heavy_hex grid_2d --jobs 1 --fp32
uv run python scripts/plot_scaling.py --output out/paper/scaling.pdf   # 12-28 qubits; add --sizes 12 16 20 24 28 30 to include 30
```

**Outcome (exact TVD, mean over seeds; Baseline / Ensemble / FCFW).**

| n | 2D grid | Heavy-hex | Fully connected |
|---|---|---|---|
| 12 | 0.693 / 0.249 / 0.196 | 0.739 / 0.227 / 0.169 | 0.480 / 0.481 / 0.441 |
| 16 | 0.741 / 0.258 / 0.212 | 0.713 / 0.262 / 0.206 | 0.503 / 0.530 / 0.540 |
| 20 | 0.850 / 0.280 / 0.217 | 0.822 / 0.278 / 0.211 | 0.574 / 0.578 / 0.577 |
| 24 | 0.861 / 0.290 / 0.234 | 0.833 / 0.289 / 0.226 | 0.636 / 0.654 / 0.653 |
| 28 | 0.872 / 0.301 / 0.246 | 0.846 / 0.392 / 0.310 | 0.624 / 0.638 / 0.637 |
| 30 | 0.877 / 0.315 / 0.248 | 0.846 / 0.569 / 0.500 | not run |

- 2D grid: the Baseline degrades with size, while FCFW stays between 0.20 and 0.25 up to 28 qubits (0.248 at 30, three seeds).
- Heavy-hex: matches the 2D grid up to 24 qubits, then degrades at 28. At 30 qubits the three FCFW seeds give 0.741, 0.460 and 0.300, so that point carries a large spread.
- Fully connected: boosting does not improve on the single circuit at any size.
- The graphs change with n (the heavy-hex graph gains cycles, the grid changes aspect ratio), so each size is a different circuit family, not a single family scaled up.
