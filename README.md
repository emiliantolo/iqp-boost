# iqp-boost

Code and results for the paper *Exact Quadratic Functional Boosting for Shallow IQP Circuit Born Machines* (preprint link to be added on release).

Shallow IQP circuit Born machines can be trained classically, but a single shallow circuit often fails to model multimodal distributions. This repository builds ensembles of shallow IQP circuits by boosting. Because squared MMD is quadratic in distribution space, each new component is trained on an exact residual objective (the dual-MMD loss: attraction to the data, repulsion from the current ensemble and a self-energy term). Every term reduces to Pauli-Z moments that are estimated classically with [iqpopt](https://github.com/XanaduAI/iqpopt), so training never samples a quantum circuit. An optional fully corrective step (FCFW) refits the mixture weights with a quadratic program.

The paper evaluates this on 20-qubit Bernoulli-mixture and Hopfield Boltzmann targets with three circuit topologies (heavy-hex, 2D grid, fully connected), and runs the trained ensembles on the 54-qubit IQM Emerald processor.

## Repository map

```text
main.py                     entry point for single experiment runs (wraps src/experiments/suite.py)
run.sh                      runs all 24 HPO studies of the paper
src/
  core/                     IQP circuits, dual-MMD loss, importance sampling, ensemble, metrics, weights
  datasets/                 Bernoulli mixture (hamming_balls.py), Hopfield Boltzmann (hopfield.py), dataset catalog
  run/                      one experiment run: baseline, boosting steps, final evaluation (incl. FCFW)
  hpo/                      Optuna studies, trials, best-configuration retraining over 5 seeds
  experiments/, io/         config-driven suite runner and reporting
  circuit_artifacts.py      save/restore trained circuits for hardware execution
configs/
  hpo/                      the 24 HPO studies: {hamming_balls, hopfield} x {heavy_hex, grid_2d, local}
  datasets/hamming_balls/   the two hardware runs (20-qubit 2D grid, 54-qubit IQM Emerald lattice)
scripts/
  hpo_metrics_table.py      Tables III-IV and Figs. 2-3 from results/hpo
  compute_distance_metrics.py   Table I from the hardware shots
  plot_qpu_distance.py      Figs. 4-5 from the hardware shots
  run_backend_inference.py  executes saved circuits on the Qiskit Aer simulator or IQM hardware
  fetch_iqm_connectivity.py prints an IQM backend's coupling map
results/
  hpo/<study>/              HPO record and the selected configuration's 5-seed retrains
  hardware/<run>/           trained hardware ensembles and their raw QPU / simulator shots
tests/
```

`local` in config and study names is the fully connected topology (all pairs, `max_weight` 2). `hamming_balls` is the Bernoulli-mixture target; `K` in its names is the number of centres, written $R$ in the paper.

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/). iqpopt is installed from GitHub at a pinned commit.

```bash
uv sync                      # training, HPO and analysis
uv sync --extra hardware     # adds Qiskit, Qiskit Aer and the IQM client for scripts/run_backend_inference.py
uv run --group dev pytest tests
```

## Reproducing the paper

All commands run from the repository root.

### From the included results (minutes, CPU)

| Paper item | Command |
|---|---|
| Tables III-IV, Figs. 2-3 | `uv run python scripts/hpo_metrics_table.py --hpo-dir results/hpo --output-dir out/paper` |
| Table I | `uv run python scripts/compute_distance_metrics.py results/hardware/*/circuit_artifact.json` |
| Figs. 4-5 | `uv run python scripts/plot_qpu_distance.py results/hardware/*/circuit_artifact.json --output-dir out/paper` |

`hpo_metrics_table.py` recomputes the exact $2^{20}$-state distributions of every retrained model, so it takes a while; per-study results are cached in `out/paper/_cache`. The Ensemble and FCFW rows of Table I draw samples from the component shots in proportion to the weights; `--seed` (default 0) fixes that draw and is shared with `plot_qpu_distance.py`.

### Retraining (hours, CPU)

HPO, one study (160 Gaussian-process trials, then 5-seed retraining of the selected configuration):

```bash
uv run python -m src.hpo --config configs/hpo/hopfield/grid_2d/hopfield_20q_p1_b15_grid_2d.json
```

`./run.sh` runs all 24 studies. Output goes to `out/hpo/<study>/` with the layout of `results/hpo/`. Each config sets the search space, objective (exact TVD of the sequentially weighted ensemble), budget, sampler seed and retraining seeds.

Hardware ensembles (the 20-qubit config was reconstructed from the saved run config of the selected 2D-grid configuration):

```bash
uv run main.py --config configs/datasets/hamming_balls/hamming_balls_20q_k4_p008_grid_2d_hardware.json
uv run main.py --config configs/datasets/hamming_balls/hamming_balls_54q_k4_p008_hardware.json
```

Executing a saved ensemble (1024 shots per component, written to `inference_results/` next to the artifact):

```bash
uv run python scripts/run_backend_inference.py <run>/circuit_artifact.json --backend qiskit-simulator
uv run python scripts/run_backend_inference.py <run>/circuit_artifact.json --backend qiskit-iqm --iqm-target emerald
```

The IQM backend needs IQM Resonance credentials.

## Included results

`results/hpo/<study>/` holds, for each of the 24 studies:

- `hpo_config.json`, `journal.log` (the Optuna journal: every trial and its objective), `study_summary.json`;
- `best_config.json` and `best_model.npz`, the selected trial;
- `best_retrains/summary.json` and `best_retrains/seed_00k/`: config, final metrics, per-step history (`results.csv`) and the trained parameters of the baseline (`baseline_artifacts.npz`) and the ensemble (`ensemble.npz`) for each retraining seed.

`results/hardware/<run>/` holds the run config, the training samples, `circuit_artifact.json` (trained parameters, mixture and FCFW weights, circuit and dataset specification) and `inference_results/` with the raw shots as `.npy` arrays (one per component, shape shots x qubits). The 20-qubit run has both QPU and Qiskit Aer shots; the 54-qubit run has QPU shots only.

Saved models reload with `src.circuit_artifacts.restore_circuit_artifact` (hardware runs) or are rebuilt by `scripts/hpo_metrics_table.py` from `ensemble.npz` and the study config (HPO retrains).
