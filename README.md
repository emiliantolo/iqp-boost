# iqp-boost

Code and results for the paper *Exact Quadratic Functional Boosting for IQP Circuit Born Machines* ([arXiv:2612.17060](https://arxiv.org/abs/2612.17060)).

Shallow IQP circuit Born machines can be trained classically, but a single shallow circuit often fails to model multimodal distributions. This repository builds ensembles of shallow IQP circuits by boosting. Squared MMD is quadratic in distribution space, so each new component is trained on an exact residual objective: the dual-MMD loss, made of attraction to the data, repulsion from the current ensemble and a self-energy term. Every term reduces to Pauli-Z moments that are estimated classically with [iqpopt](https://github.com/XanaduAI/iqpopt), so training never samples a quantum circuit. An optional fully corrective step (FCFW) refits the mixture weights with a quadratic program.

The paper evaluates this on 20-qubit Bernoulli-mixture and Hopfield Boltzmann targets with three circuit topologies (heavy-hex, 2D grid, fully connected). It ablates the residual objective, analyses the fully corrective step and the finite-sample noise floor, and runs the trained ensembles on the 54-qubit IQM Emerald processor.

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
figure_sources/
  boosting_overview.tex     Fig. 1: standalone TikZ source for the boosting overview schematic
scripts/
  hpo_metrics_table.py      Tables IV-V and Figs. 3-4 from results/hpo
  run_ablation.py           residual-objective ablation: retrains the selected configurations with a fixed lambda
  analyse_ablation.py       Table I from results/ablation
  run_scaling.py            Fig. 5: retrains the R=4, p=0.08 Bernoulli target at 12-30 qubits with the 20-qubit hyperparameters
  plot_scaling.py           Fig. 5 from results/scaling
  fcfw_conditioning.py      Appendix F: conditioning and stability of the FCFW quadratic program
  noise_floor.py            Sec. IV D and Appendix F: residual signal against finite-sample noise
  anticoncentration.py      Sec. V E: collision probabilities of the trained circuits
  compute_distance_metrics.py   Table II from the hardware shots
  plot_qpu_distance.py      Figs. 6-7 from the hardware shots
  run_backend_inference.py  executes saved circuits on the Qiskit Aer simulator or IQM hardware
  fetch_iqm_connectivity.py prints an IQM backend's coupling map
results/
  hpo/<study>/              HPO record and the selected configuration's 5-seed retrains
  ablation/<study>/<variant>/   ablation retrains (same layout as hpo/<study>/best_retrains)
  scaling/<topology>/nNN/   scaling retrains (same layout)
  diagnostics/              outputs of the three analyses of the retrains
  hardware/<run>/           trained hardware ensembles and their raw QPU / simulator shots
tests/
```

`local` in config and study names is the fully connected topology (all pairs, `max_weight` 2). `hamming_balls` is the Bernoulli-mixture target; `K` in its names is the number of centres, written $R$ in the paper. In the ablation, `lambda_scheduled`, `lambda_0` and `lambda_1` are the loss weights $\lambda_t = 1-\alpha_t$, $0$ and $1$.

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/). iqpopt is installed from GitHub at a pinned commit.

```bash
uv sync                      # training, HPO and analysis
uv sync --extra hardware     # adds Qiskit, Qiskit Aer and the IQM client for scripts/run_backend_inference.py
uv run --group dev pytest tests
```

## Reproducing the paper

All commands run from the repository root.

### From the included results (minutes to an hour, CPU)

| Paper item | Command |
|---|---|
| Fig. 1 (overview schematic) | `mkdir -p out/paper && pdflatex -output-directory=out/paper figure_sources/boosting_overview.tex` |
| Tables IV-V, Figs. 3-4 | `uv run python scripts/hpo_metrics_table.py --hpo-dir results/hpo --output-dir out/paper` |
| Table I (ablation) | `uv run python scripts/analyse_ablation.py` |
| Fig. 5 (scaling) | `uv run python scripts/plot_scaling.py --output out/paper/scaling.pdf` |
| Appendix F, Sec. IV D (FCFW conditioning, noise floor) | `uv run python scripts/fcfw_conditioning.py` and `uv run python scripts/noise_floor.py` |
| Sec. V D (anticoncentration) | `uv run python scripts/anticoncentration.py` |
| Table II | `uv run python scripts/compute_distance_metrics.py results/hardware/*/circuit_artifact.json --n-seeds 50` |
| Figs. 6-7 | `uv run python scripts/plot_qpu_distance.py results/hardware/*/circuit_artifact.json --output-dir out/paper` |

The analysis scripts recompute the exact $2^{20}$-state distributions of every retrained model, which takes a while.
- `hpo_metrics_table.py` caches per-study results in `out/paper/_cache`.
- The diagnostics scripts resume from their JSON files in `results/diagnostics/`; delete a file to recompute it.
- The Ensemble and FCFW rows of Table II draw samples from the component shots in proportion to the weights. `--n-seeds 50` reports mean and standard deviation over resampling seeds 0-49. Figs. 6-7 use seed 0 (`--seed`).

### Retraining (hours, CPU)

HPO, one study (160 Gaussian-process trials, then 5-seed retraining of the selected configuration):

```bash
uv run python -m src.hpo --config configs/hpo/hopfield/grid_2d/hopfield_20q_p1_b15_grid_2d.json
```

`./run.sh` runs all 24 studies. Output goes to `out/hpo/<study>/` with the layout of `results/hpo/`. Each config sets the search space, objective (exact TVD of the sequentially weighted ensemble), budget, sampler seed and retraining seeds.

Ablation (240 runs from the saved retrain configs; skips runs already in `results/ablation/`):

```bash
uv run python scripts/run_ablation.py --all-sparse --fp32
```

`--fp32` trains in float32 (iqpopt otherwise enables float64); see `results/ablation/README.md` for which studies used which precision.

Scaling (81 runs, of which Fig. 5 uses the 75 at 12-28 qubits; 28 and 30 qubits need about 70 min and 2.9 h per run, and 30 qubits peaks at 87 GB; see `results/scaling/README.md`):

```bash
uv run python scripts/run_scaling.py --sizes 12 16 20 24 28 30 --fp32
```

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
- `hpo_config.json`, `journal.log` (the Optuna journal: every trial and its objective) and `study_summary.json`;
- `best_config.json` and `best_model.npz`, the selected trial;
- `best_retrains/summary.json` and `best_retrains/seed_00k/`. Each seed folder holds the config, final metrics, per-step history (`results.csv`) and the trained parameters of the baseline (`baseline_artifacts.npz`) and the ensemble (`ensemble.npz`).

`results/ablation/<study>/<variant>/seed_00k/` holds the same files for the 240 ablation runs. `summary.json` and `table_rows.tex` are the analysed results behind Table I. `results/ablation/README.md` describes the setup.

`results/scaling/<topology>/nNN/seed_00k/` holds the same files for the scaling runs.

`results/diagnostics/` holds `fcfw_conditioning.json`, `noise_floor.json` and `anticoncentration.json`, with a README describing each analysis and its outcome.

`results/hardware/<run>/` holds:
- the run config and the training samples;
- `circuit_artifact.json`: trained parameters, mixture and FCFW weights, circuit and dataset specification;
- `inference_results/`: the raw shots as `.npy` arrays, one per component, of shape shots x qubits.

The 20-qubit run has both QPU and Qiskit Aer shots; the 54-qubit run has QPU shots only.

Saved models reload with `src.circuit_artifacts.restore_circuit_artifact` (hardware runs) or with `BoostedEnsemble.load` from `ensemble.npz` and the run's `config.json` (HPO, ablation and scaling retrains, see `results/ablation/README.md`).
