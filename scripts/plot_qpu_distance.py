"""Plot metric distribution (e.g. Hamming distance to nearest center) from QPU shots.

Usage:
  # Single artifact (one figure)
  python scripts/plot_qpu_distance.py path/to/artifact.json --output figure.pdf

  # Two artifacts (two figures)
  python scripts/plot_qpu_distance.py path/to/20q.json path/to/54q.json --output-dir figures/

  # Explicit trace selection
  python scripts/plot_qpu_distance.py path/to/20q.json \\
    --traces gt_samples model0_samples ensemble_fcfw_samples random_uniform_samples \\
    --output figure.pdf

  # Different dataset metric
  python scripts/plot_qpu_distance.py path/to/hopfield.json \\
    --metric-label "Energy distance" --output hopfield.pdf
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

import os
os.environ["PATH"] = os.environ.get("PATH", "") + ":/home/emiliano/.local/texlive/2026/bin/x86_64-linux"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plot_style import set_size
from src.circuit_artifacts import restore_circuit_artifact, execute_circuit_native
from src.core.metrics import compute_hamming_matrix

try:
    import subprocess
    subprocess.run(["latex", "--version"], capture_output=True, check=True, timeout=5)
    _HAS_LATEX = True
except (FileNotFoundError, subprocess.CalledProcessError, OSError):
    _HAS_LATEX = False

if not _HAS_LATEX:
    plt.rcParams.update({"text.usetex": False})

_PCT_LABEL = "Probability"

# Fixed seed for the ensemble/FCFW resampling. Keep this in sync with
# scripts/compute_distance_metrics.py so the figures and the table agree.
DEFAULT_SEED = 0


# ── Trace definitions ──────────────────────────────────────────────────────

TRACES: dict[str, dict] = {
    "gt_samples": {
        "label": "Ground truth",
        "color": "black", "marker": "", "linestyle": "-",
        "alpha": 1.0, "requires_sim": False,
    },
    "random_uniform_samples": {
        "label": "Random uniform",
        "color": "grey", "marker": "", "linestyle": ":",
        "alpha": 1.0, "requires_sim": False,
    },
    "model0_sim": {
        "label": "Model 0 SIM",
        "color": "tab:blue", "marker": "", "linestyle": "-",
        "alpha": 0.4, "requires_sim": False,
    },
    "model0_samples": {
        "label": "Model 0 QPU",
        "color": "tab:blue", "marker": "", "linestyle": "-",
        "alpha": 1.0, "requires_sim": False,
    },
    "ensemble_fcfw_sim": {
        "label": "FCFW SIM",
        "color": "tab:green", "marker": "", "linestyle": "-",
        "alpha": 0.4, "requires_sim": False,
    },
    "ensemble_fcfw_samples": {
        "label": "FCFW QPU",
        "color": "tab:green", "marker": "", "linestyle": "-",
        "alpha": 1.0, "requires_sim": False,
    },
}

MAX_EXACT_QUBITS = 20

# ── Dataset metric registry ────────────────────────────────────────────────


def _get_centers(spec: dict) -> np.ndarray:
    params = spec["params"]
    rng = np.random.default_rng(params["pattern_seed"])
    return rng.integers(0, 2, size=(params["K"], params["n_qubits"]), dtype=np.int8)


def _hamming_metric(data: np.ndarray, spec: dict) -> np.ndarray:
    centers = _get_centers(spec)
    return compute_hamming_matrix(data, centers).min(axis=1)


METRIC_REGISTRY: dict[str, callable] = {
    "hamming_balls": _hamming_metric,
}


# ── Exact probability utilities ────────────────────────────────────────────


def _all_bitstrings(n_qubits: int) -> np.ndarray:
    indices = np.arange(2 ** n_qubits, dtype=np.int64)
    shifts = np.arange(n_qubits, dtype=np.int64)
    return ((indices[:, None] >> shifts) & 1).astype(np.int8)


def _gt_exact_probs(spec: dict) -> np.ndarray:
    params = spec["params"]
    n_qubits, K, p = params["n_qubits"], params["K"], params["p"]
    centers = _get_centers(spec)
    n_states = 2 ** n_qubits
    indices = np.arange(n_states, dtype=np.int64)[:, None]
    shifts = np.arange(n_qubits, dtype=np.int64)
    bits = ((indices >> shifts) & 1).astype(np.int8)
    d = np.min(
        np.sum(bits[:, None, :] != centers[None, :, :], axis=2), axis=1
    )
    probs = (p ** d) * ((1.0 - p) ** (n_qubits - d))
    return probs / probs.sum()


def _model_exact_probs(circuit, params: np.ndarray, wires=None) -> np.ndarray:
    p = circuit.probs(params, wires=wires)
    p = np.asarray(p, dtype=np.float64)
    nq = circuit.n_qubits if wires is None else len(wires)
    p = p.reshape([2] * nq).transpose(range(nq - 1, -1, -1)).ravel()
    return p


def _ensemble_exact_probs(circuit, models, weights, wires=None) -> np.ndarray:
    total = np.zeros(2 ** circuit.n_qubits, dtype=np.float64)
    weight_sum = 0.0
    for w, params in zip(weights, models):
        if w <= 0:
            continue
        total += w * _model_exact_probs(circuit, params, wires=wires)
        weight_sum += w
    return total / weight_sum if weight_sum > 0 else total


# ── Distribution computation ──────────────────────────────────────────────


def _exact_distance_distribution(
    probs: np.ndarray, metric_fn: callable, spec: dict
) -> tuple[np.ndarray, np.ndarray]:
    n_qubits = spec["params"]["n_qubits"]
    bits = _all_bitstrings(n_qubits)
    x_vals = metric_fn(bits, spec)
    unique_x = np.arange(0, n_qubits + 1)
    probs_by_x = np.array([probs[x_vals == d].sum() for d in unique_x])
    nonzero = probs_by_x > 0
    return unique_x[nonzero], probs_by_x[nonzero]


def _sample_distance_distribution(
    samples: np.ndarray, metric_fn: callable, spec: dict
) -> tuple[np.ndarray, np.ndarray]:
    x_vals = metric_fn(samples, spec)
    if x_vals.max() == x_vals.min():
        centers = np.array([float(x_vals.min())])
        return centers, np.array([100.0])
    bins = np.arange(0, x_vals.max() + 2) - 0.5
    counts, edges = np.histogram(x_vals, bins=bins, density=True)
    bin_widths = np.diff(edges)
    probs = counts * bin_widths
    centers = (edges[:-1] + edges[1:]) / 2
    nonz = probs > 0
    return centers[nonz], probs[nonz]


# ── Combine samples by weights ────────────────────────────────────────────


def _combine_by_weights(
    pools: list[np.ndarray], weights: np.ndarray, total: int, seed: int | None = None
) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    counts = np.floor(weights * total).astype(int)
    remainder = total - counts.sum()
    if remainder > 0:
        idxs = np.argsort(-weights)
        for i in range(remainder):
            counts[idxs[i % len(idxs)]] += 1
    rng = np.random.default_rng(seed)
    selected = []
    for pool, c in zip(pools, counts):
        if c <= 0 or len(pool) == 0:
            continue
        idx = rng.choice(len(pool), size=c, replace=c > len(pool))
        selected.append(pool[idx])
    return np.vstack(selected) if selected else np.empty((0, 0), dtype=np.int8)


# ── Data loading ──────────────────────────────────────────────────────────


def _load_shots(inference_dir: Path) -> list[np.ndarray]:
    paths = sorted(inference_dir.glob("ensemble_model_*_shots_*.npy"))
    if not paths:
        return []
    return [np.load(p) for p in paths]


def _discover_inference_dir(artifact_path: Path, backend_suffix: str = "") -> Path | None:
    """Find the latest inference dir, optionally filtered by suffix."""
    parent = artifact_path.parent
    inf_root = parent / "inference_results"
    if not inf_root.exists():
        return None
    dirs = [d for d in inf_root.iterdir() if d.is_dir()]
    if backend_suffix:
        dirs = [d for d in dirs if d.name.endswith(backend_suffix)]
    if not dirs:
        return None
    subdirs = sorted(dirs, key=lambda p: p.stat().st_mtime)
    return subdirs[-1]


def _peek_artifact(artifact_path: Path) -> tuple[str, int]:
    with open(artifact_path) as f:
        art = json.load(f)
    spec = art.get("dataset", {}).get("spec", {})
    return spec["name"], spec["params"]["n_qubits"]


# ── Compute traces for a single artifact ──────────────────────────────────


def compute_traces(
    artifact_path: Path, trace_keys: list[str], seed: int | None = None
) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], dict]:
    restored = restore_circuit_artifact(artifact_path)
    art = restored["artifact"]
    circuit = restored["circuit"]
    wires = restored["wires"]
    n_qubits = circuit.n_qubits
    spec = art.get("dataset", {}).get("spec", {})
    dataset_name = spec["name"]

    metric_fn = METRIC_REGISTRY.get(dataset_name)
    if metric_fn is None:
        raise ValueError(
            f"No metric function registered for dataset '{dataset_name}'. "
            f"Available: {list(METRIC_REGISTRY)}"
        )

    ensembles = restored["ensemble"]
    models = ensembles["models"]
    std_weights = ensembles["weights"]
    fcfw_weights = ensembles["fcfw_weights"]
    train_samples = restored["dataset_train_samples"]

    qpu_inference_dir = (
        _discover_inference_dir(artifact_path, "_qiskit-iqm_ensemble")
        or _discover_inference_dir(artifact_path, "_iqm_ensemble")
        or _discover_inference_dir(artifact_path, "_qiskit-simulator_ensemble")
    )
    qpu_pools = _load_shots(qpu_inference_dir) if qpu_inference_dir else []
    # Prefer the Qiskit simulator: same transpilation and shot count as the
    # IQM run, so the SIM/QPU comparison isolates hardware noise.
    sim_inference_dir = (
        _discover_inference_dir(artifact_path, "_qiskit-simulator_ensemble")
        or _discover_inference_dir(artifact_path, "_simulator_ensemble")
    )
    sim_pools = _load_shots(sim_inference_dir) if sim_inference_dir else []

    can_sim = len(sim_pools) > 0

    results: list[tuple[str, np.ndarray, np.ndarray]] = []

    for key in trace_keys:
        cfg = TRACES.get(key)
        if cfg is None:
            warnings.warn(f"Unknown trace key '{key}', skipping")
            continue

        x = y = None

        # ── GT samples ──
        if key == "gt_samples":
            if train_samples is None:
                warnings.warn("Skipping 'gt_samples' (no training data)")
                continue
            x, y = _sample_distance_distribution(train_samples, metric_fn, spec)

        # ── Model 0 SIM ──
        elif key == "model0_sim":
            if not sim_pools:
                warnings.warn("Skipping 'model0_sim' (no SIM shots)")
                continue
            n_train = len(train_samples) if train_samples is not None else 1000
            n_draw = min(n_train, len(sim_pools[0]))
            idx = np.random.default_rng(42).choice(len(sim_pools[0]), size=n_draw, replace=False)
            x, y = _sample_distance_distribution(sim_pools[0][idx], metric_fn, spec)

        # ── Model 0 QPU ──
        elif key == "model0_samples":
            if not qpu_pools:
                warnings.warn("Skipping 'model0_samples' (no QPU shots)")
                continue
            n_train = len(train_samples) if train_samples is not None else 1000
            n_draw = min(n_train, len(qpu_pools[0]))
            idx = np.random.default_rng(42).choice(len(qpu_pools[0]), size=n_draw, replace=False)
            x, y = _sample_distance_distribution(qpu_pools[0][idx], metric_fn, spec)

        # ── FCFW SIM ──
        elif key == "ensemble_fcfw_sim":
            if not sim_pools:
                warnings.warn("Skipping 'ensemble_fcfw_sim' (no SIM shots)")
                continue
            w = fcfw_weights if (fcfw_weights is not None and len(fcfw_weights) > 0) else std_weights
            n_train = len(train_samples) if train_samples is not None else 1000
            combined = _combine_by_weights(sim_pools, w, n_train, seed=seed)
            if combined.size == 0:
                warnings.warn("Skipping 'ensemble_fcfw_sim' (empty combination)")
                continue
            x, y = _sample_distance_distribution(combined, metric_fn, spec)

        # ── FCFW QPU ──
        elif key == "ensemble_fcfw_samples":
            if not qpu_pools:
                warnings.warn("Skipping 'ensemble_fcfw_samples' (no QPU shots)")
                continue
            w = fcfw_weights if (fcfw_weights is not None and len(fcfw_weights) > 0) else std_weights
            n_train = len(train_samples) if train_samples is not None else 1000
            combined = _combine_by_weights(qpu_pools, w, n_train, seed=seed)
            if combined.size == 0:
                warnings.warn("Skipping 'ensemble_fcfw_samples' (empty combination)")
                continue
            x, y = _sample_distance_distribution(combined, metric_fn, spec)

        # ── Random uniform samples ──
        elif key == "random_uniform_samples":
            rng = np.random.default_rng(0)
            n_train = len(train_samples) if train_samples is not None else n_qubits * 40
            rand = rng.integers(0, 2, size=(n_train, n_qubits), dtype=np.int8)
            x, y = _sample_distance_distribution(rand, metric_fn, spec)

        else:
            warnings.warn(f"Unhandled trace key '{key}'")
            continue

        if x is not None and y is not None:
            results.append((key, x, y))

    metadata = {
        "n_qubits": n_qubits,
        "dataset": dataset_name,
        "K": spec.get("params", {}).get("K"),
        "p": spec.get("params", {}).get("p"),
        "n_train": len(train_samples) if train_samples is not None else 0,
        "n_models": len(models),
        "has_qpu_shots": len(qpu_pools) > 0,
        "has_sim_shots": can_sim,
        "n_shots_per_model": len(qpu_pools[0]) if qpu_pools else 0,
    }
    return results, metadata


# ── Plotting ──────────────────────────────────────────────────────────────


def plot_traces(
    trace_results: list[tuple[str, np.ndarray, np.ndarray]],
    metadata: dict,
    output_path: Path,
    metric_label: str,
) -> None:
    fig_w = 246 / 72.27
    fig_h = set_size(width=246, subplots=(1, 1))[1] + 0.50
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), layout="constrained")

    n_qubits = metadata["n_qubits"]
    ds_name = metadata["dataset"]
    R = metadata.get("K")
    p = metadata.get("p")
    title = f"Bernoulli mixture ($n={n_qubits}$, $R={R}$, $p={p}$)"

    for key, x, y in trace_results:
        cfg = TRACES[key]
        ax.plot(x, y, color=cfg["color"], linestyle=cfg["linestyle"],
                alpha=cfg["alpha"], label=cfg["label"], linewidth=1.5)

    ax.set_xlabel(metric_label, fontsize=9)
    ax.set_ylabel(_PCT_LABEL, fontsize=9)
    ax.set_title(title, fontsize=10)

    n_legend = len(trace_results)
    ncol = min(n_legend, 3)
    fig.legend(loc="outside lower center", ncol=ncol, frameon=False, fontsize=7)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ── CLI ───────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot metric distribution from QPU shots vs exact / ground truth.",
    )
    parser.add_argument(
        "artifact_paths", type=str, nargs="+",
        help="Path(s) to circuit_artifact.json (one or more)",
    )
    parser.add_argument(
        "--traces", type=str, nargs="+", default=None,
        help="Traces to plot (default: all feasible ones)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for the first artifact; others auto-named",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Directory for auto-named outputs",
    )
    parser.add_argument(
        "--metric-label", type=str,
        default="Hamming distance to nearest center",
        help="X-axis label (dataset-specific)",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help=f"Random seed for ensemble/FCFW resampling (default: {DEFAULT_SEED}). "
             "Keep the same seed as scripts/compute_distance_metrics.py.",
    )
    args = parser.parse_args()

    paths = [Path(p) for p in args.artifact_paths]
    for p in paths:
        if not p.exists():
            print(f"Error: {p} not found", file=sys.stderr)
            sys.exit(1)

    for i, artifact_path in enumerate(paths):
        ds_name, nq = _peek_artifact(artifact_path)
        can_exact = nq <= MAX_EXACT_QUBITS

        if args.traces:
            trace_keys = args.traces
        elif nq <= MAX_EXACT_QUBITS:
            trace_keys = [
                "gt_samples",
                "random_uniform_samples",
                "model0_sim", "model0_samples",
                "ensemble_fcfw_sim", "ensemble_fcfw_samples",
            ]
        else:
            trace_keys = [
                "gt_samples",
                "random_uniform_samples",
                "model0_samples",
                "ensemble_fcfw_samples",
            ]

        print(f"\n[{i + 1}/{len(paths)}] {artifact_path} ({ds_name}, n={nq})")
        print(f"  Traces: {trace_keys}")

        results, meta = compute_traces(artifact_path, trace_keys, seed=args.seed)

        if args.output and i == 0:
            output = Path(args.output)
        elif args.output_dir:
            out_dir = Path(args.output_dir)
            stem = f"{meta['dataset']}_{meta['n_qubits']}q_distance.pdf"
            output = out_dir / stem
        else:
            stem = f"{meta['dataset']}_{meta['n_qubits']}q_distance.pdf"
            output = artifact_path.parent / stem

        plot_traces(results, meta, output, args.metric_label)

        print(f"  Plotted: {[k for k, _, _ in results]}")
        print(f"  QPU shots: {meta['has_qpu_shots']}, SIM shots: {meta['has_sim_shots']}, models: {meta['n_models']}")


if __name__ == "__main__":
    main()
