"""Compute performance metrics for hamming balls distance plots.

Metrics per (dataset, model, backend):
  - tvd_bitstring:      TVD between model and GT bitstring distributions
  - mean_dist:          Mean Hamming distance to nearest center
  - frac_at_center:     Fraction of samples at distance 0 (exactly on a center)
  - center_min_frac:    Min fraction of samples assigned to any single center
  - center_max_frac:    Max fraction of samples assigned to any single center
  - tvd_distance_dist:  TVD between distance distributions

Usage:
  python scripts/compute_distance_metrics.py path/to/artifact.json [path2 ...]
  python scripts/compute_distance_metrics.py path/to/artifact.json --output metrics.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.circuit_artifacts import restore_circuit_artifact
from src.core.metrics import compute_hamming_matrix

# Fixed seed for the ensemble/FCFW resampling. Keep this in sync with
# scripts/plot_qpu_distance.py so the table and the figures agree.
DEFAULT_SEED = 0


# ── Helpers ────────────────────────────────────────────────────────────────


def _get_centers(spec: dict) -> np.ndarray:
    params = spec["params"]
    rng = np.random.default_rng(params["pattern_seed"])
    return rng.integers(0, 2, size=(params["K"], params["n_qubits"]), dtype=np.int8)


def _all_bitstrings(n_qubits: int) -> np.ndarray:
    indices = np.arange(2**n_qubits, dtype=np.int64)
    shifts = np.arange(n_qubits, dtype=np.int64)
    return ((indices[:, None] >> shifts) & 1).astype(np.int8)


def _model_exact_probs(circuit, params: np.ndarray) -> np.ndarray:
    p = circuit.probs(params)
    p = np.asarray(p, dtype=np.float64)
    nq = circuit.n_qubits
    p = p.reshape([2] * nq).transpose(range(nq - 1, -1, -1)).ravel()
    return p


def _ensemble_exact_probs(circuit, models, weights) -> np.ndarray:
    total = np.zeros(2 ** circuit.n_qubits, dtype=np.float64)
    weight_sum = 0.0
    for w, params in zip(weights, models):
        if w <= 0:
            continue
        total += w * _model_exact_probs(circuit, params)
        weight_sum += w
    return total / weight_sum if weight_sum > 0 else total


def _tvd(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * np.sum(np.abs(p - q))


def _distance_distribution_from_samples(
    samples: np.ndarray, n_qubits: int, centers: np.ndarray
) -> np.ndarray:
    dists = compute_hamming_matrix(samples, centers).min(axis=1)
    dist_hist = np.zeros(n_qubits + 1)
    for d_val in range(n_qubits + 1):
        dist_hist[d_val] = (dists == d_val).sum()
    return dist_hist / dists.shape[0]


def _center_assignment_fracs(samples: np.ndarray, centers: np.ndarray) -> np.ndarray:
    dists = compute_hamming_matrix(samples, centers)  # (n_samples, K)
    nearest = dists.argmin(axis=1)  # (n_samples,)
    K = centers.shape[0]
    fracs = np.array([(nearest == k).sum() for k in range(K)], dtype=float) / len(nearest)
    return fracs


def _combine_by_weights(pools, weights, total, seed=None):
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


# ── Metric computation ────────────────────────────────────────────────────


def compute_metrics(
    circuit, ensembles, train_samples, spec, n_qubits, sim_pools, qpu_pools, can_exact,
    seed: int = DEFAULT_SEED,
    baseline_seed: int = 42,
):
    centers = _get_centers(spec)
    std_weights = ensembles["weights"]
    fcfw_weights = ensembles["fcfw_weights"]
    n_train = len(train_samples) if train_samples is not None else 1000

    gt_sample_hist = _distance_distribution_from_samples(
        train_samples, n_qubits, centers
    )

    rows = []

    # Ground truth row
    gt_mean = compute_hamming_matrix(train_samples, centers).min(axis=1).mean()
    gt_frac0 = (compute_hamming_matrix(train_samples, centers).min(axis=1) == 0).mean()
    gt_center_fracs = _center_assignment_fracs(train_samples, centers)
    rows.append({
        "dataset": f"{n_qubits}q",
        "K": spec["params"]["K"],
        "p": spec["params"]["p"],
        "model": "GT",
        "backend": "-",
        "tvd_bitstring": "-",
        "mean_dist": f"{gt_mean:.4f}",
        "frac_at_center": f"{gt_frac0:.4f}",
        "center_min_frac": f"{gt_center_fracs.min():.4f}",
        "center_max_frac": f"{gt_center_fracs.max():.4f}",
        "tvd_distance_dist": "-",
    })

    # Per-model entries
    model_specs = [
        ("model0", 0, std_weights),
        ("ensemble", slice(None), std_weights),
        ("fcfw", slice(None), fcfw_weights if fcfw_weights is not None and len(fcfw_weights) > 0 else std_weights),
    ]

    for model_name, model_idx, weights in model_specs:
        for backend, pools in [("SIM", sim_pools), ("QPU", qpu_pools)]:
            if not pools:
                continue

            if model_name == "model0":
                n_draw = min(n_train, len(pools[model_idx]))
                idx = np.random.default_rng(baseline_seed).choice(len(pools[model_idx]), size=n_draw, replace=False)
                samples = pools[model_idx][idx]
            else:
                samples = _combine_by_weights(pools, weights, n_train, seed=seed)

            dists = compute_hamming_matrix(samples, centers).min(axis=1)
            mean_d = dists.mean()
            cfracs = _center_assignment_fracs(samples, centers)

            model_sample_hist = _distance_distribution_from_samples(
                samples, n_qubits, centers
            )
            tvd_dist = _tvd(gt_sample_hist, model_sample_hist)

            rows.append({
                "dataset": f"{n_qubits}q",
                "K": spec["params"]["K"],
                "p": spec["params"]["p"],
                "model": model_name,
                "backend": backend,
                "mean_dist": f"{mean_d:.4f}",
                "center_min_frac": f"{cfracs.min():.4f}",
                "center_max_frac": f"{cfracs.max():.4f}",
                "tvd_distance_dist": f"{tvd_dist:.4f}",
            })

    return rows


# ── Main ──────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Compute performance metrics for distance plots.",
    )
    parser.add_argument("artifact_paths", type=str, nargs="+")
    parser.add_argument("--output", type=str, default=None, help="CSV output path")
    parser.add_argument("--latex", type=str, default=None, help="LaTeX output path")
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help=f"Random seed for ensemble/FCFW resampling (default: {DEFAULT_SEED}). "
             "Keep the same seed as scripts/plot_qpu_distance.py.",
    )
    parser.add_argument(
        "--n-seeds", type=int, default=1,
        help="Repeat the resampling with seeds seed..seed+n-1 (also for the Baseline subsample) "
             "and report mean and standard deviation.",
    )
    args = parser.parse_args()

    all_rows = []
    for artifact_path in [Path(p) for p in args.artifact_paths]:
        if not artifact_path.exists():
            print(f"Error: {artifact_path} not found", file=sys.stderr)
            sys.exit(1)

        restored = restore_circuit_artifact(artifact_path)
        art = restored["artifact"]
        circuit = restored["circuit"]
        spec = art.get("dataset", {}).get("spec", {})
        n_qubits = circuit.n_qubits
        ensembles = restored["ensemble"]
        train_samples = restored["dataset_train_samples"]
        can_exact = n_qubits <= 20

        # Find inference dirs
        parent = artifact_path.parent
        inf_root = parent / "inference_results"

        def _find(suffix):
            if not inf_root.exists():
                return []
            dirs = [d for d in inf_root.iterdir() if d.is_dir() and d.name.endswith(suffix)]
            if not dirs:
                return []
            latest = sorted(dirs, key=lambda p: p.stat().st_mtime)[-1]
            paths = sorted(latest.glob("ensemble_model_*_shots_*.npy"))
            return [np.load(p) for p in paths] if paths else []

        # Prefer the Qiskit simulator (same transpilation/shot count as QPU).
        sim_pools = _find("_qiskit-simulator_ensemble") or _find("_simulator_ensemble")
        qpu_pools = (
            _find("_qiskit-iqm_ensemble")
            or _find("_iqm_ensemble")
            or _find("_qiskit-simulator_ensemble")
        )

        print(f"{artifact_path.name} ({n_qubits}q, sim={len(sim_pools)}, qpu={len(qpu_pools)})")
        if args.n_seeds == 1:
            rows = compute_metrics(
                circuit, ensembles, train_samples, spec, n_qubits,
                sim_pools, qpu_pools, can_exact, seed=args.seed,
            )
        else:
            rows = _mean_sd_rows([
                compute_metrics(
                    circuit, ensembles, train_samples, spec, n_qubits,
                    sim_pools, qpu_pools, can_exact, seed=s, baseline_seed=s,
                )
                for s in range(args.seed, args.seed + args.n_seeds)
            ])
        all_rows.extend(rows)

    # Output CSV
    fields = [
        "dataset", "K", "p", "model", "backend",
        "mean_dist",
        "center_min_frac", "center_max_frac", "tvd_distance_dist",
    ]
    header = ",".join(fields)
    csv_lines = [header]
    for r in all_rows:
        csv_lines.append(",".join(str(r[f]) for f in fields))

    csv_text = "\n".join(csv_lines)
    if args.output:
        Path(args.output).write_text(csv_text)
        print(f"Saved: {args.output}")
    else:
        print("\n" + csv_text)

    # LaTeX table
    if args.latex:
        latex = _to_latex(all_rows)
        Path(args.latex).write_text(latex)
        print(f"Saved: {args.latex}")


def _mean_sd_rows(runs: list[list[dict]]) -> list[dict]:
    """Combine per-seed rows into 'mean ± sd' strings; values identical across seeds stay as they are."""
    out = []
    for rows in zip(*runs):
        row = dict(rows[0])
        for key, value in row.items():
            if key in ("dataset", "K", "p", "model", "backend") or value == "-":
                continue
            vals = np.array([float(r[key]) for r in rows])
            sd = vals.std(ddof=1)
            row[key] = f"{vals.mean():.3f}" if round(sd, 3) == 0 else f"{vals.mean():.3f} ± {sd:.3f}"
        out.append(row)
    return out


def _to_latex(rows):
    lines = [
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Dataset & Model & Backend & Mean dist & $f_{\min}$ & $f_{\max}$ & TVD$_{\mathrm{dist}}$ \\",
        r"\midrule",
    ]
    prev_ds = None
    for r in rows:
        ds = r["dataset"]
        if prev_ds is not None and ds != prev_ds:
            lines.append(r"\midrule")
        prev_ds = ds
        model = r["model"]
        backend = r["backend"]
        mean = r["mean_dist"]
        fmin = r["center_min_frac"]
        fmax = r["center_max_frac"]
        tvd = r["tvd_distance_dist"]
        cells = " & ".join(c.replace(" ± ", " $\\pm$ ") for c in (mean, fmin, fmax, tvd))
        lines.append(f"{ds} & {model} & {backend} & {cells} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
