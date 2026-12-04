"""Generate paper-ready HPO metrics table and plots.

Reads 24 HPO studies (12 hamming_balls + 12 hopfield, 20q each),
recomputes exact statevector probs per seed, computes TVD_dh / mean_d_h /
TVD_energy, verifies against stored TVD_exact, and outputs:
  - LaTeX tables (hamming + hopfield)
  - Bar chart (TVD_exact model0 vs ensemble vs FCFW)
  - Progression plot (MMD per step + hlines)

Usage:
  uv run python -m scripts.hpo_metrics_table --hpo-dir out/hpo-... --output-dir out/hpo_metrics_table
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ["PATH"] = os.environ.get("PATH", "") + ":/home/emiliano/.local/texlive/2026/bin/x86_64-linux"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.lines import Line2D

from plot_style import set_size

from src.core import setup_iqp_circuit
from src.datasets.hamming_balls import HammingBallsDataset
from src.datasets.hopfield import HopfieldDataset

_HAS_LATEX = False
try:
    import subprocess
    subprocess.run(["latex", "--version"], capture_output=True, check=True, timeout=5)
    _HAS_LATEX = True
except (FileNotFoundError, subprocess.CalledProcessError, OSError):
    pass

if _HAS_LATEX:
    rcParams.update({"text.usetex": True})
    rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
else:
    rcParams.update({"text.usetex": False})

HPO_DIR: Path | None = None

# ── Constants ────────────────────────────────────────────────────────────────

MAX_EXACT_QUBITS = 20

HPO_CONFIG_DIR = Path("configs/hpo")

# Variation labels (ordered, matches study name convention)
HAMMING_VARIATIONS = ["k4_p008", "k4_p012", "k8_p008", "k8_p012"]
HOPFIELD_VARIATIONS = ["p1_b15", "p1_b20", "p2_b15", "p2_b20"]

TOPOLOGIES = ["heavy_hex", "grid_2d", "local"]
TOPOLOGY_LABELS = ["Heavy Hex", "Grid 2D", "2-Local"]
TOPO_COLORS = {"heavy_hex": "tab:blue", "grid_2d": "tab:orange", "local": "tab:green"}

_MMD_EPS = 1e-6  # clamp threshold for MMD normalization (avoid div-by-zero / negatives)

MODEL_TYPES = ["standalone", "ensemble", "fcfw"]
MODEL_LABELS = ["Baseline", "Ensemble", "FCFW"]
MODEL_LABELS_DISPLAY = ["Baseline", "Ensemble", "FCFW"]
MODEL_COLORS = ["tab:gray", "tab:blue", "tab:orange"]

# ── Helpers ──────────────────────────────────────────────────────────────────


def _parse_study_name(name: str) -> dict:
    """Parse a study name like hamming_balls_20q_k4_p008_grid_2d."""
    parts = name.split("_")
    if parts[0] == "hamming":
        ds = "hamming_balls"
        # find the topology at the end
        tail = parts[-2] + "_" + parts[-1] if parts[-1] in ("2d", "hex") else parts[-1]
        # Actually just reconstruct
        return {"dataset": ds, "name": name}
    if parts[0] == "hopfield":
        ds = "hopfield"
        return {"dataset": ds, "name": name}
    if parts[0] == "mnist":
        return {"dataset": "mnist", "name": name}
    return {"dataset": parts[0], "name": name}


def _is_20q_study(name: str) -> bool:
    """Check if a study name is a 20-qubit study."""
    return "_20q_" in name or name.startswith("hamming_balls_20q") or name.startswith("hopfield_20q")


def discover_studies(hpo_dir: Path) -> list[Path]:
    studies = []
    for d in sorted(hpo_dir.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        if _is_20q_study(d.name):
            studies.append(d)
    return studies


def read_study_config(study_dir: Path) -> dict:
    """Read the HPO config for a study from configs/hpo/."""
    # Derive config path from study name
    # e.g. hamming_balls_20q_k4_p008_grid_2d -> configs/hpo/hamming_balls/grid_2d/hamming_balls_20q_k4_p008_grid_2d.json
    name = study_dir.name
    parts = name.split("_")
    if name.startswith("hamming"):
        ds_key = "hamming_balls"
        # topology is the last part: grid_2d, heavy_hex, or local
        topo = parts[-2] + "_" + parts[-1] if parts[-1] in ("2d", "hex") else parts[-1]
        # variation part: k4_p008, k4_p012, k8_p008, k8_p012
        k_idx = next(i for i, p in enumerate(parts) if p.startswith("k"))
        var = "_".join(parts[k_idx:k_idx + 2])
        config_path = HPO_CONFIG_DIR / ds_key / topo / f"{name}.json"
    elif name.startswith("hopfield"):
        ds_key = "hopfield"
        topo = parts[-2] + "_" + parts[-1] if parts[-1] in ("2d", "hex") else parts[-1]
        p_idx = next(i for i, p in enumerate(parts) if p.startswith("p"))
        var = "_".join(parts[p_idx:p_idx + 2])
        config_path = HPO_CONFIG_DIR / ds_key / topo / f"{name}.json"
    else:
        return {}

    if not config_path.exists():
        print(f"  WARNING: Config not found: {config_path}")
        return {}

    with open(config_path) as f:
        return json.load(f)


def read_study_summary(study_dir: Path) -> dict | None:
    summary_path = study_dir / "study_summary.json"
    if not summary_path.exists():
        return None
    with open(summary_path) as f:
        return json.load(f)


def read_seed_config(seed_dir: Path) -> dict:
    with open(seed_dir / "config.json") as f:
        return json.load(f)


def _get_centers(params: dict) -> np.ndarray:
    rng = np.random.default_rng(params.get("pattern_seed", 0))
    return rng.integers(0, 2, size=(params["K"], params["n_qubits"]), dtype=np.int8)


def _all_bitstrings(n_qubits: int) -> np.ndarray:
    indices = np.arange(2 ** n_qubits, dtype=np.int64)
    shifts = np.arange(n_qubits, dtype=np.int64)
    return ((indices[:, None] >> shifts) & 1).astype(np.int8)


# ── Statevector probs ────────────────────────────────────────────────────────


def _model_exact_probs(circuit, params: np.ndarray, wires=None) -> np.ndarray:
    p = circuit.probs(params, wires=wires)
    p = np.asarray(p, dtype=np.float64)
    nq = circuit.n_qubits if wires is None else len(wires)
    p = p.reshape([2] * nq).transpose(range(nq - 1, -1, -1)).ravel()
    return p


def _ensemble_exact_probs(circuit, models: list[np.ndarray],
                          weights: np.ndarray, wires=None) -> np.ndarray:
    total = np.zeros(2 ** circuit.n_qubits, dtype=np.float64)
    ws = np.asarray(weights, dtype=float)
    ws = ws / ws.sum()
    for w, params in zip(ws, models):
        if w <= 0:
            continue
        total += w * _model_exact_probs(circuit, params, wires=wires)
    return total


def compute_dataset_exact_probs(config: dict) -> np.ndarray | None:
    """Reconstruct dataset from HPO config and return exact probs."""
    ds_info = config.get("dataset", {})
    name = ds_info.get("name", "")
    params = dict(ds_info.get("params", {}))

    if name == "hamming_balls":
        ds = HammingBallsDataset(
            n_qubits=params["n_qubits"],
            K=params["K"],
            p=params["p"],
            pattern_seed=params.get("pattern_seed", 0),
            max_exact_states=2 ** MAX_EXACT_QUBITS,
        )
        return ds.probs  # may be None if 2^n > max_exact_states

    if name == "hopfield":
        ds = HopfieldDataset(
            n_qubits=params["n_qubits"],
            n_patterns=params.get("n_patterns", params.get("p_patterns", 5)),
            beta=params.get("beta", params.get("b", 2.0)),
            pattern_seed=params.get("pattern_seed", 0),
            max_exact_states=2 ** MAX_EXACT_QUBITS,
        )
        return ds.probs, getattr(ds, "J", None)

    return None


# ── Distance / energy distributions ──────────────────────────────────────────


def _hamming_distance_distribution(probs: np.ndarray, centers: np.ndarray,
                                   n_qubits: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (distance_values, probabilities) for the exact prob vector."""
    bits = _all_bitstrings(n_qubits)
    H = (bits[:, None, :] != centers[None, :, :]).sum(axis=2)
    min_d = H.min(axis=1)
    unique_d = np.arange(0, n_qubits + 1)
    probs_by_d = np.array([probs[min_d == d].sum() for d in unique_d])
    nonzero = probs_by_d > 0
    return unique_d[nonzero], probs_by_d[nonzero]


def _energy_distribution(probs: np.ndarray, J: np.ndarray,
                         n_qubits: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (energy_values, probabilities) for the exact prob vector."""
    bits = _all_bitstrings(n_qubits)
    spins = 1.0 - 2.0 * bits.astype(np.float64)
    E = -0.5 * np.einsum("ni,ij,nj->n", spins, J, spins)
    unique_e = np.unique(E)
    probs_by_e = np.array([probs[E == e].sum() for e in unique_e])
    nonzero = probs_by_e > 0
    return unique_e[nonzero], probs_by_e[nonzero]


def tvd_between_distributions(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.sum(np.abs(p - q)))


def mean_of_distribution(values: np.ndarray, probs: np.ndarray) -> float:
    return float(np.sum(values * probs))


# ── Per-seed metric computation ──────────────────────────────────────────────


def compute_seed_metrics(seed_dir: Path, circuit, gt_exact_probs: np.ndarray,
                         dataset_name: str, dataset_params: dict,
                         J: np.ndarray | None = None,
                         verify: bool = True) -> dict:
    """Compute exact metrics for a single seed.

    Returns dict with keys:
      standalone_tvd_exact, standalone_jsd_exact, standalone_kl_exact
      ensemble_tvd_exact, ensemble_jsd_exact, ensemble_kl_exact
      fcfw_tvd_exact, fcfw_jsd_exact, fcfw_kl_exact
      *_tvd_dh, *_mean_dh    (hamming only)
      *_tvd_energy            (hopfield only)
      verification: {standalone_match, ensemble_match, fcfw_match}  (if verify=True)
      step_mmd: list of per-step MMD values from results.csv
    """
    # Load baseline_artifacts for the standalone (single model)
    ba_path = seed_dir / "baseline_artifacts.npz"
    if not ba_path.exists():
        return {"error": "baseline_artifacts.npz not found"}
    ba = np.load(ba_path)
    standalone_params = ba["standalone_params"]

    # Load ensemble
    ensemble_path = seed_dir / "ensemble.npz"
    if not ensemble_path.exists():
        return {"error": "ensemble.npz not found"}
    ens = np.load(ensemble_path)
    models = [ens[f"model_{i}"] for i in range(10)]
    std_weights = ens["weights"]

    # Load final stats
    stats_path = seed_dir / "final_stats.json"
    if not stats_path.exists():
        return {"error": "final_stats.json not found"}
    with open(stats_path) as f:
        stats = json.load(f)
    fcfw_weights = np.array(stats.get("ensemble_fcfw_weights", std_weights))
    fcfw_mmd = stats.get("ensemble_fcfw_stats", {}).get("mmd", None)

    # Load results.csv for step MMD
    step_mmd = []
    csv_path = seed_dir / "results.csv"
    if csv_path.exists():
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                step = int(row.get("step", -99))
                if 0 <= step <= 9:
                    mmd_str = row.get("mmd", "")
                    if mmd_str and mmd_str.strip():
                        step_mmd.append(float(mmd_str))

    result: dict = {}
    result["step_mmd"] = step_mmd
    result["standalone_mmd"] = stats.get("baseline_stats", {}).get("mmd", float("nan"))
    result["ensemble_mmd"] = stats.get("final_stats", {}).get("mmd", float("nan"))
    result["fcfw_mmd"] = fcfw_mmd if fcfw_mmd is not None else float("nan")

    # --- Compute standalone exact probs ---
    standalone_probs = _model_exact_probs(circuit, standalone_params)

    # --- Compute ensemble exact probs ---
    ensemble_probs = _ensemble_exact_probs(circuit, models, std_weights)

    # --- Compute FCFW exact probs ---
    fcfw_probs = _ensemble_exact_probs(circuit, models, fcfw_weights)

    # --- Per-step ensemble TVD ---
    step_tvd_exact = []
    for k in range(10):
        sub_models = models[:k + 1]
        sub_weights = np.asarray(std_weights[:k + 1], dtype=float)
        sub_weights = sub_weights / sub_weights.sum()
        sub_probs = _ensemble_exact_probs(circuit, sub_models, sub_weights)
        step_tvd_exact.append(float(0.5 * np.sum(np.abs(gt_exact_probs - sub_probs))))
    result["step_tvd_exact"] = step_tvd_exact

    # --- Exact metrics ---
    nq = dataset_params.get("n_qubits", 20)

    def _kl(p, q):
        eps = 1e-30
        p_safe = np.maximum(p, eps)
        q_safe = np.maximum(q, eps)
        return float(np.sum(p_safe * np.log(p_safe / q_safe)))

    def _jsd(p, q):
        m = 0.5 * (p + q)
        return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)

    probs_list = [standalone_probs, ensemble_probs, fcfw_probs]
    keys = ["standalone", "ensemble", "fcfw"]

    for k, probs in zip(keys, probs_list):
        result[f"{k}_tvd_exact"] = float(0.5 * np.sum(np.abs(gt_exact_probs - probs)))
        result[f"{k}_jsd_exact"] = _jsd(gt_exact_probs, probs)
        result[f"{k}_kl_exact"] = _kl(gt_exact_probs, probs)

    # --- Verification against stored TVD_exact ---
    if verify:
        store_map = {
            "standalone": stats.get("baseline_stats", {}),
            "ensemble": stats.get("final_stats", {}),
            "fcfw": stats.get("ensemble_fcfw_stats", {}),
        }
        v = {}
        for k in keys:
            stored = store_map[k].get("tvd_exact")
            if stored is not None:
                computed = result[f"{k}_tvd_exact"]
                v[f"{k}_match"] = abs(computed - stored) < 1e-8
                v[f"{k}_stored"] = stored
                v[f"{k}_computed"] = computed
            else:
                v[f"{k}_match"] = None
        result["verification"] = v

    # --- Hamming distance metrics ---
    if dataset_name == "hamming_balls":
        centers = _get_centers(dataset_params)
        gt_d_vals, gt_d_probs = _hamming_distance_distribution(gt_exact_probs, centers, nq)
        for k, probs in zip(keys, probs_list):
            d_vals, d_probs = _hamming_distance_distribution(probs, centers, nq)
            aligned_gt = np.array([gt_d_probs[gt_d_vals == d].sum() if d in gt_d_vals else 0.0
                                   for d in d_vals])
            result[f"{k}_tvd_dh"] = tvd_between_distributions(aligned_gt, d_probs)
            result[f"{k}_mean_dh"] = mean_of_distribution(d_vals, d_probs)

    # --- Energy-based TVD (hopfield) ---
    if dataset_name == "hopfield" and J is not None:
        gt_e_vals, gt_e_probs = _energy_distribution(gt_exact_probs, J, nq)
        for k, probs in zip(keys, probs_list):
            e_vals, e_probs = _energy_distribution(probs, J, nq)
            all_e = np.union1d(gt_e_vals, e_vals)
            p_gt_aligned = np.array([gt_e_probs[gt_e_vals == e].sum() if e in gt_e_vals else 0.0
                                     for e in all_e])
            p_model_aligned = np.array([e_probs[e_vals == e].sum() if e in e_vals else 0.0
                                        for e in all_e])
            result[f"{k}_tvd_energy"] = tvd_between_distributions(p_gt_aligned, p_model_aligned)

    return result


# ── Study-level processing ───────────────────────────────────────────────────


def process_study(study_dir: Path, hpo_config: dict,
                  cache_file: Path | None = None) -> dict | None:
    """Process one HPO study, returning aggregated metrics.

    If cache_file exists and is valid, load from cache instead of recomputing.
    """
    if cache_file and cache_file.exists():
        with open(cache_file) as f:
            cached = json.load(f)
        if cached.get("study_name") == study_dir.name:
            print(f"  Loaded from cache: {cache_file}")
            return cached

    print(f"\n{'='*60}")
    print(f"Study: {study_dir.name}")
    print(f"{'='*60}")

    dataset_name = hpo_config.get("dataset", {}).get("name", "")
    dataset_params = hpo_config.get("dataset", {}).get("params", {})
    fixed_config = hpo_config.get("fixed_config", {})
    circuit_config = fixed_config.get("circuit_config", {})
    n_qubits = dataset_params.get("n_qubits", 0)

    if n_qubits > MAX_EXACT_QUBITS:
        print(f"  Skipping: n_qubits={n_qubits} > {MAX_EXACT_QUBITS}")
        return None

    # Reconstruct circuit (once per study)
    print(f"  Reconstructing circuit (topology={circuit_config.get('topology')})...")
    t0 = time.time()
    circuit, gates, desc, wires = setup_iqp_circuit(n_qubits, **circuit_config)
    print(f"  Circuit: {desc} ({time.time() - t0:.1f}s)")

    # Reconstruct dataset GT probs
    print(f"  Computing GT exact probs...")
    t0 = time.time()
    J = None
    if dataset_name == "hamming_balls":
        gt_probs = compute_dataset_exact_probs(hpo_config)
        if gt_probs is None:
            print(f"  ERROR: Cannot compute GT probs")
            return None
    elif dataset_name == "hopfield":
        ds_result = compute_dataset_exact_probs(hpo_config)
        if ds_result is None or ds_result[0] is None:
            print(f"  ERROR: Cannot compute GT probs")
            return None
        gt_probs, J = ds_result
    else:
        print(f"  Unknown dataset: {dataset_name}")
        return None
    print(f"  GT probs shape: {gt_probs.shape} ({time.time() - t0:.1f}s)")

    # Process each seed
    seeds_dir = study_dir / "best_retrains"
    if not seeds_dir.exists():
        print(f"  No best_retrains dir, skipping")
        return None

    seed_dirs = sorted(seeds_dir.iterdir())
    seed_metrics = []

    for seed_dir in seed_dirs:
        if not seed_dir.is_dir() or not seed_dir.name.startswith("seed_"):
            continue
        print(f"  Processing {seed_dir.name}...")
        t0 = time.time()
        result = compute_seed_metrics(seed_dir, circuit, gt_probs,
                                      dataset_name, dataset_params, J=J,
                                      verify=True)
        if "error" in result:
            print(f"    ERROR: {result['error']}")
            continue

        # Print verification
        v = result.get("verification", {})
        for k in ["standalone", "ensemble", "fcfw"]:
            match = v.get(f"{k}_match")
            stored = v.get(f"{k}_stored")
            computed = v.get(f"{k}_computed")
            if match is not None:
                status = "✓" if match else f"✗ (diff={abs(computed - stored):.2e})"
                print(f"    {k}: stored={stored:.6f} computed={computed:.6f} {status}")

        seed_metrics.append(result)
        print(f"    Time: {time.time() - t0:.1f}s")

    if not seed_metrics:
        print(f"  No seeds processed")
        return None

    # Aggregate
    agg = aggregate_seed_metrics(seed_metrics)
    agg["study_name"] = study_dir.name
    agg["dataset_name"] = dataset_name
    agg["n_seeds"] = len(seed_metrics)

    # Cache
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w") as f:
            json.dump(agg, f, indent=2, cls=_NumpyEncoder)
        print(f"  Cached to: {cache_file}")

    return agg


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def aggregate_seed_metrics(seed_metrics: list[dict]) -> dict:
    """Aggregate per-seed metrics: mean ± std per metric."""
    # Collect all metric keys (excluding verification and step_mmd)
    scalar_keys = set()
    for sm in seed_metrics:
        for k, v in sm.items():
            if k not in ("verification", "step_mmd", "error") and isinstance(v, (int, float, np.floating)):
                scalar_keys.add(k)

    agg = {}
    for key in sorted(scalar_keys):
        vals = [sm.get(key) for sm in seed_metrics if sm.get(key) is not None and np.isfinite(sm.get(key, np.nan))]
        if vals:
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            agg[key] = {"mean": mean, "std": std}

    # Step MMD: align by step index (pad with NaN if missing)
    max_steps = max(len(sm.get("step_mmd", [])) for sm in seed_metrics)
    if max_steps > 0:
        mmd_by_step = []
        for step_idx in range(max_steps):
            vals = [sm["step_mmd"][step_idx] for sm in seed_metrics
                    if step_idx < len(sm.get("step_mmd", []))]
            if vals:
                mmd_by_step.append({
                    "step": step_idx,
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                })
        agg["step_mmd"] = mmd_by_step

    # Step TVD_exact (always 10 per seed)
    n_steps = 10
    tvd_by_step = []
    for step_idx in range(n_steps):
        vals = [sm["step_tvd_exact"][step_idx] for sm in seed_metrics
                if step_idx < len(sm.get("step_tvd_exact", []))]
        if vals:
            tvd_by_step.append({
                "step": step_idx,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            })
    agg["step_tvd_exact"] = tvd_by_step

    # FCFW MMD (single value per seed)
    fcfw_mmd_vals = [sm["fcfw_mmd"] for sm in seed_metrics
                     if not np.isnan(sm.get("fcfw_mmd", float("nan")))]
    if fcfw_mmd_vals:
        agg["fcfw_mmd"] = {
            "mean": float(np.mean(fcfw_mmd_vals)),
            "std": float(np.std(fcfw_mmd_vals, ddof=1)) if len(fcfw_mmd_vals) > 1 else 0.0,
        }

    return agg


# ── Table generation ─────────────────────────────────────────────────────────


def format_mean_std(mean: float, std: float, decimals: int = 4, bold: bool = False) -> str:
    mean_abs = abs(mean)
    sign = "-" if mean < 0 else "\\phantom{-}"
    if bold:
        if std < 1e-8:
            return f"$\\mathbf{{{sign}{mean_abs:.{decimals}f}}}$"
        return f"$\\mathbf{{{sign}{mean_abs:.{decimals}f}}}\\pm\\mathbf{{{std:.{decimals}f}}}$"
    if std < 1e-8:
        return f"${sign}{mean_abs:.{decimals}f}$"
    return f"${sign}{mean_abs:.{decimals}f}\\pm{std:.{decimals}f}$"


def _generate_metric_block(
    data: dict, variations: list, topologies: list,
    metric_key: str, display_fn, block_title: str,
    bold: bool = True,
) -> list[str]:
    """Generate LaTeX rows for one metric block, optionally bolding the single best value per variation."""
    lines = [
        "\\midrule",
        f"\\multicolumn{{5}}{{c}}{{\\textbf{{{block_title}}}}} \\\\",
        "\\midrule",
    ]
    for var in variations:
        # Find the single best (lowest mean) across all model_types × topologies
        best_pos = None
        best_mean = float("inf")
        for mi, mt in enumerate(MODEL_TYPES):
            for ti, topo in enumerate(topologies):
                key = (var, topo)
                if key in data:
                    agg = data[key]
                    m = agg.get(f"{mt}_{metric_key}")
                    if m is not None:
                        mean_val = m.get("mean", float("inf"))
                        if np.isfinite(mean_val) and mean_val < best_mean:
                            best_mean = mean_val
                            best_pos = (mi, ti)

        for mi, mt in enumerate(MODEL_TYPES):
            cells = [display_fn(var), MODEL_LABELS[mi]]
            for ti, topo in enumerate(topologies):
                key = (var, topo)
                if key in data:
                    agg = data[key]
                    m = agg.get(f"{mt}_{metric_key}")
                    if m is not None:
                        is_best = bold and best_pos is not None and (mi, ti) == best_pos
                        fmt = format_mean_std(m["mean"], m["std"], bold=is_best)
                        cells.append(fmt)
                    else:
                        cells.append("---")
                else:
                    cells.append("---")
            lines.append(" & ".join(cells) + " \\\\")
        if var != variations[-1]:
            lines.append("\\cmidrule{2-5}")
    return lines


def generate_hamming_table(studies: list[dict]) -> str:
    """Generate LaTeX table for hamming balls."""
    # Collect: for each (variation, model_type, topology), get mean±std of metrics
    data = {}
    for s in studies:
        name = s["study_name"]
        # Parse topology and variation from study name
        parts = name.split("_")
        if parts[-2] + "_" + parts[-1] in ("grid_2d", "heavy_hex", "local"):
            topo = parts[-2] + "_" + parts[-1]
        else:
            topo = parts[-1]
        # find variation
        topo_idx = name.find(topo)
        var_part = name[len("hamming_balls_20q_"):topo_idx - 1]
        data[(var_part, topo)] = s

    topo_labels_tex = " & ".join(TOPOLOGY_LABELS)
    lines = [
        "\\begin{figure*}[t]",
        "\\centering",
        "\\caption{Bernoulli Mixture HPO results ($n=20$, 5 seeds per study).}",
        "\\label{fig:hpo_hamming}",
        "\\small",
        "\\setlength{\\tabcolsep}{8pt}",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Variation & Model & \\multicolumn{3}{c}{Topology} \\\\",
        "\\cmidrule{3-5}",
        f" & & {topo_labels_tex} \\\\",
    ]

    _display_h = lambda v: f"$R={v[1]}$, $p={int(v.split('_')[1][1:])/100:.2f}$"

    lines += _generate_metric_block(
        data, HAMMING_VARIATIONS, TOPOLOGIES,
        "tvd_exact", _display_h, "TVD$_{\\text{exact}}$",
    )
    lines += _generate_metric_block(
        data, HAMMING_VARIATIONS, TOPOLOGIES,
        "tvd_dh", _display_h, "TVD$_{\\text{dh}}$",
    )
    lines += _generate_metric_block(
        data, HAMMING_VARIATIONS, TOPOLOGIES,
        "mmd", _display_h, "MMD",
        bold=False,
    )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{figure*}",
    ])
    return "\n".join(lines)


def generate_hopfield_table(studies: list[dict]) -> str:
    """Generate LaTeX table for hopfield."""
    data = {}
    for s in studies:
        name = s["study_name"]
        parts = name.split("_")
        if parts[-2] + "_" + parts[-1] in ("grid_2d", "heavy_hex", "local"):
            topo = parts[-2] + "_" + parts[-1]
        else:
            topo = parts[-1]
        topo_idx = name.find(topo)
        var_part = name[len("hopfield_20q_"):topo_idx - 1]
        data[(var_part, topo)] = s

    topo_labels_tex = " & ".join(TOPOLOGY_LABELS)
    lines = [
        "\\begin{figure*}[t]",
        "\\centering",
        "\\caption{Hopfield Boltzmann HPO results ($n=20$, 5 seeds per study).}",
        "\\label{fig:hpo_hopfield}",
        "\\small",
        "\\setlength{\\tabcolsep}{8pt}",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Variation & Model & \\multicolumn{3}{c}{Topology} \\\\",
        "\\cmidrule{3-5}",
        f" & & {topo_labels_tex} \\\\",
    ]

    _display_hop = lambda v: f"$P={int(v.split('_')[0][1:])}$, $\\beta={int(v.split('_')[1][1:]) / 10:.1f}$"

    lines += _generate_metric_block(
        data, HOPFIELD_VARIATIONS, TOPOLOGIES,
        "tvd_exact", _display_hop, "TVD$_{\\text{exact}}$",
    )
    lines += _generate_metric_block(
        data, HOPFIELD_VARIATIONS, TOPOLOGIES,
        "tvd_energy", _display_hop, "TVD$_{\\text{energy}}$",
    )
    lines += _generate_metric_block(
        data, HOPFIELD_VARIATIONS, TOPOLOGIES,
        "mmd", _display_hop, "MMD",
        bold=False,
    )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{figure*}",
    ])
    return "\n".join(lines)


# ── Figure 1: Bar chart ──────────────────────────────────────────────────────


def _build_lookup(studies: list[dict]) -> dict:
    lookup = {}
    for s in studies:
        name = s["study_name"]
        parts = name.split("_")
        if parts[-2] + "_" + parts[-1] in ("grid_2d", "heavy_hex", "local"):
            topo = parts[-2] + "_" + parts[-1]
        else:
            topo = parts[-1]
        var_part = name.split("_20q_")[1].rsplit("_" + topo, 1)[0] if "_20q_" in name else ""
        lookup[(var_part, topo)] = s
    return lookup


def generate_bar_chart(all_studies: list[dict], output_path: Path) -> None:
    """Bar chart: TVD_exact for baseline / ensemble / FCFW.

    2 side-by-side panels (Bernoulli Mixture, Hopfield Boltzmann), shared y-axis.
    Outer grouping by config (variation), inner grouping by topology.
    """
    hamming_studies = [s for s in all_studies if s["dataset_name"] == "hamming_balls"]
    hopfield_studies = [s for s in all_studies if s["dataset_name"] == "hopfield"]

    _w, _h = set_size(width=510, subplots=(1, 2))
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(_w, _h * 1.45), sharey=True,
    )

    panel_data = [
        (ax1, hamming_studies, HAMMING_VARIATIONS, "Bernoulli Mixture"),
        (ax2, hopfield_studies, HOPFIELD_VARIATIONS, "Hopfield Boltzmann"),
    ]

    bar_width = 0.22
    n_models = 3
    n_topos = len(TOPOLOGIES)
    cluster_width = n_models * bar_width
    topo_pad = 0.15
    group_pad = 0.6

    for ax, studies, variations, title in panel_data:
        lookup = _build_lookup(studies)

        n_vars = len(variations)
        topo_width = cluster_width + topo_pad
        group_width = n_topos * topo_width
        config_tick_positions = []
        for vi, var in enumerate(variations):
            group_origin = vi * (group_width + group_pad)
            group_center = group_origin + group_width / 2
            config_tick_positions.append(group_center)
            for ti, topo in enumerate(TOPOLOGIES):
                for mi, mt in enumerate(MODEL_TYPES):
                    x = group_origin + ti * topo_width + mi * bar_width
                    key = (var, topo)
                    if key in lookup:
                        agg = lookup[key]
                        metric = agg.get(f"{mt}_tvd_exact", {})
                        mean_v = metric.get("mean", 0)
                        std_v = metric.get("std", 0)
                        ax.bar(x, mean_v, bar_width,
                               color=MODEL_COLORS[mi],
                               alpha=0.85 if mi > 0 else 0.5,
                               edgecolor="white", linewidth=0.3)
                        if std_v > 0:
                            ax.errorbar(x, mean_v, yerr=std_v,
                                        fmt="none", color="black",
                                        capsize=2, capthick=0.6, linewidth=0.6)

        # Primary x-axis: no ticks
        ax.tick_params(axis="x", labelsize=6)
        ax.set_xticks([])

        # Secondary x-axis at top: config labels (LaTeX, stacked)
        if variations is HAMMING_VARIATIONS:
            config_labels = [
                f"\\shortstack{{$R={v[1]}$ \\\\ $p={int(v.split('_')[1][1:])/100:.2f}$}}"
                for v in variations
            ]
        else:
            config_labels = [
                f"\\shortstack{{$P={int(v.split('_')[0][1:])}$ \\\\ $\\beta={int(v.split('_')[1][1:]) / 10:.1f}$}}"
                for v in variations
            ]
        top_ax = ax.secondary_xaxis("top")
        top_ax.set_xticks(config_tick_positions)
        top_ax.set_xticklabels(config_labels, fontsize=6)
        top_ax.tick_params(length=0)

        # Topology labels below each cluster
        for vi, var in enumerate(variations):
            for ti, topo in enumerate(TOPOLOGIES):
                cx = vi * (group_width + group_pad) + ti * topo_width + cluster_width / 2
                ax.text(cx, -0.06, TOPOLOGY_LABELS[ti], ha="center", va="top",
                        fontsize=7, rotation=45, transform=ax.get_xaxis_transform())

        ax.set_ylabel("TVD$_{\\text{exact}}$", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.2, axis="y")

    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.85 if i > 0 else 0.5)
         for i, c in enumerate(MODEL_COLORS)],
        MODEL_LABELS,
        loc="lower center", bbox_to_anchor=(0.5, 0.03),
        fontsize=7, frameon=False, ncol=3,
        handletextpad=0.4, borderpad=0.2, columnspacing=0.6,
    )
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved: {output_path}")


# ── Figure 2: Progression plot ──────────────────────────────────────────────


def generate_progression_plot(all_studies: list[dict], output_path: Path,
                               show_tvd: bool = True) -> None:
    """Progression: MMD (top) + optional TVD_exact (bottom).

    2x2 panels: Hamming MMD | Hopfield MMD
               Hamming TVD | Hopfield TVD
    When show_tvd=False, 1x2 panels (MMD only).
    3 colors for 3 topologies.
    """
    hamming_studies = [s for s in all_studies if s["dataset_name"] == "hamming_balls"]
    hopfield_studies = [s for s in all_studies if s["dataset_name"] == "hopfield"]

    _w, _h = set_size(width=510, subplots=(1, 2))

    if show_tvd:
        fig, ((ax_ml, ax_mr), (ax_tl, ax_tr)) = plt.subplots(
            2, 2, figsize=(_w, _h * 2.0), sharex="col")
        mmd_axes = [(ax_ml, "Bernoulli Mixture"), (ax_mr, "Hopfield Boltzmann")]
        tvd_axes = [(ax_tl, hamming_studies), (ax_tr, hopfield_studies)]
    else:
        fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(_w, _h * 1.45))
        mmd_axes = [(ax_left, "Bernoulli Mixture"), (ax_right, "Hopfield Boltzmann")]
        tvd_axes = []

    # --- MMD panels (top row or only row) ---
    for ax, title in mmd_axes:
        studies = hamming_studies if title == "Bernoulli Mixture" else hopfield_studies

        by_topo: dict[str, list[dict]] = {t: [] for t in TOPOLOGIES}
        for s in studies:
            name = s["study_name"]
            parts = name.split("_")
            if parts[-2] + "_" + parts[-1] in ("grid_2d", "heavy_hex", "local"):
                topo = parts[-2] + "_" + parts[-1]
            else:
                topo = parts[-1]
            if topo in by_topo:
                by_topo[topo].append(s)

        for ti, topo in enumerate(TOPOLOGIES):
            group = by_topo.get(topo, [])
            if not group:
                continue
            color = TOPO_COLORS.get(topo, f"C{ti}")
            label = TOPOLOGY_LABELS[ti]

            all_mmd = []
            max_step = 0
            for s in group:
                steps = s.get("step_mmd", [])
                if steps:
                    max_step = max(max_step, max(st["step"] for st in steps))
                    all_mmd.append(steps)

            if all_mmd:
                step_arr = np.arange(max_step + 1, dtype=float)
                mmd_vals = np.full((len(all_mmd), max_step + 1), np.nan)
                for si, steps in enumerate(all_mmd):
                    for st in steps:
                        if st["step"] <= max_step:
                            mmd_vals[si, st["step"]] = st["mean"]
                step0 = mmd_vals[:, 0]
                step0_safe = np.maximum(step0, _MMD_EPS)
                mmd_vals = np.maximum(mmd_vals, _MMD_EPS) / step0_safe[:, np.newaxis]
                for si in range(len(all_mmd)):
                    if np.isnan(step0_safe[si]):
                        mmd_vals[si, :] = np.nan
                mean_mmd = np.nanmean(mmd_vals, axis=0)

                fcfw_mmd_normed = []
                for si, s in enumerate(group):
                    if not s.get("step_mmd"):
                        continue
                    v = s.get("fcfw_mmd", {}).get("mean")
                    if v is not None and not np.isnan(step0_safe[si]):
                        fcfw_mmd_normed.append(max(v, _MMD_EPS) / step0_safe[si])
                if fcfw_mmd_normed:
                    fcfw_mmd_mean = np.mean(fcfw_mmd_normed)
                    step_arr = np.append(step_arr, [9.5])
                    mean_mmd = np.append(mean_mmd, [fcfw_mmd_mean])

                ax.plot(step_arr, mean_mmd, color=color, linestyle="-",
                        linewidth=1.5, label=label)
                if fcfw_mmd_normed:
                    ax.plot(9.5, fcfw_mmd_mean, "D", color=color,
                            markersize=4, zorder=5)

        ax.set_ylabel("MMD$_t$ / MMD$_0$", fontsize=9)
        ax.set_title(title, fontsize=10)
        if not show_tvd:
            ax.set_xlabel("Boosting step $t$", fontsize=9)
        ax.set_xticks(np.arange(0, 11, 2))
        ax.grid(True, alpha=0.2, axis="both")
        ax.set_xlim(-0.5, 10.5)

    # --- TVD panels (bottom row) ---
    if show_tvd:
        for ax, studies in tvd_axes:
            by_topo = {t: [] for t in TOPOLOGIES}
            for s in studies:
                name = s["study_name"]
                parts = name.split("_")
                if parts[-2] + "_" + parts[-1] in ("grid_2d", "heavy_hex", "local"):
                    topo = parts[-2] + "_" + parts[-1]
                else:
                    topo = parts[-1]
                if topo in by_topo:
                    by_topo[topo].append(s)

            for ti, topo in enumerate(TOPOLOGIES):
                group = by_topo.get(topo, [])
                if not group:
                    continue
                color = TOPO_COLORS.get(topo, f"C{ti}")

                all_tvd = []
                for s in group:
                    steps = s.get("step_tvd_exact", [])
                    if steps:
                        all_tvd.append(steps)

                if all_tvd:
                    tvd_step_arr = np.arange(len(all_tvd[0]), dtype=float)
                    tvd_vals = np.full((len(all_tvd), len(tvd_step_arr)), np.nan)
                    for si, steps in enumerate(all_tvd):
                        for st in steps:
                            if st["step"] < len(tvd_step_arr):
                                tvd_vals[si, st["step"]] = st["mean"]
                    mean_tvd = np.nanmean(tvd_vals, axis=0)

                    fcfw_tvd_vals = []
                    for s in group:
                        if not s.get("step_tvd_exact"):
                            continue
                        v = s.get("fcfw_tvd_exact", {}).get("mean")
                        if v is not None:
                            fcfw_tvd_vals.append(v)
                    if fcfw_tvd_vals:
                        fcfw_tvd_mean = np.mean(fcfw_tvd_vals)
                        tvd_step_arr = np.append(tvd_step_arr, [9.5])
                        mean_tvd = np.append(mean_tvd, [fcfw_tvd_mean])

                    ax.plot(tvd_step_arr, mean_tvd, color=color, linestyle="--",
                            linewidth=1.2)
                    if fcfw_tvd_vals:
                        ax.plot(9.5, fcfw_tvd_mean, "s", color=color,
                                markersize=4, zorder=5)

            ax.set_xlabel("Boosting step $t$", fontsize=9)
            ax.set_ylabel("TVD$_{\\text{exact}}$", fontsize=9)
            ax.set_xticks(np.arange(0, 11, 2))
            ax.grid(True, alpha=0.2, axis="both")
            ax.set_xlim(-0.5, 10.5)

    # Match y-axis limits between MMD panels, and TVD panels
    if show_tvd:
        ymin = min(ax_ml.get_ylim()[0], ax_mr.get_ylim()[0])
        ymax = max(ax_ml.get_ylim()[1], ax_mr.get_ylim()[1])
        ax_ml.set_ylim(ymin, ymax)
        ax_mr.set_ylim(ymin, ymax)

        ymin = min(ax_tl.get_ylim()[0], ax_tr.get_ylim()[0])
        ymax = max(ax_tl.get_ylim()[1], ax_tr.get_ylim()[1])
        ax_tl.set_ylim(ymin, ymax)
        ax_tr.set_ylim(ymin, ymax)
    else:
        ymin = min(ax_left.get_ylim()[0], ax_right.get_ylim()[0])
        ymax = max(ax_left.get_ylim()[1], ax_right.get_ylim()[1])
        ax_left.set_ylim(ymin, ymax)
        ax_right.set_ylim(ymin, ymax)

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    h_top, l_top = mmd_axes[0][0].get_legend_handles_labels()
    fig.legend(h_top, l_top, loc="lower center",
               bbox_to_anchor=(0.27, 0.01), fontsize=7, frameon=False, ncol=3,
               handletextpad=0.4, borderpad=0.2, columnspacing=0.6)

    h_styles = [
        Line2D([], [], color="black", linestyle="-", linewidth=1.5),
        Line2D([], [], color="black", linestyle="", marker="D",
               markersize=3, linewidth=0),
    ]
    l_styles = ["MMD$_t$/MMD$_0$ (per step)", "MMD$_t$/MMD$_0$ (FCFW)"]
    if show_tvd:
        h_styles = [
            Line2D([], [], color="black", linestyle="-", linewidth=1.5),
            Line2D([], [], color="black", linestyle="--", linewidth=1.2),
            Line2D([], [], color="black", linestyle="", marker="D",
                   markersize=3, linewidth=0),
            Line2D([], [], color="black", linestyle="", marker="s",
                   markersize=3, linewidth=0),
        ]
        l_styles = [
            "MMD$_t$/MMD$_0$ (per step)",
            "TVD$_{\\text{exact}}$ (per step)",
            "MMD$_t$/MMD$_0$ (FCFW)",
            "TVD$_{\\text{exact}}$ (FCFW)",
        ]
    fig.legend(h_styles, l_styles, loc="lower center",
               bbox_to_anchor=(0.73, 0.01), fontsize=7, frameon=False,
               ncol=2,
               handletextpad=0.4, borderpad=0.2, columnspacing=0.6)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved: {output_path}")


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate HPO metrics table and plots."
    )
    parser.add_argument(
        "--hpo-dir", type=str, required=True,
        help="Path to HPO output directory",
    )
    parser.add_argument(
        "--output-dir", type=str, default="out/hpo_metrics_table",
        help="Output directory for tables and plots",
    )
    parser.add_argument(
        "--cache-dir", type=str, default=None,
        help="Cache directory for per-study computed metrics",
    )
    parser.add_argument(
        "--skip-verification", action="store_true",
        help="Skip TVD_exact verification against stored values",
    )
    parser.add_argument(
        "--force-recompute", action="store_true",
        help="Force recompute even if cache exists",
    )
    parser.add_argument(
        "--hide-tvd", action="store_true",
        help="Hide TVD curves in progression plot",
    )
    args = parser.parse_args()

    hpo_dir = Path(args.hpo_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Discover studies
    studies = discover_studies(hpo_dir)
    print(f"Found {len(studies)} 20q studies")

    # Process each study
    all_aggregates = []
    for study_dir in studies:
        cache_file = cache_dir / f"{study_dir.name}.json"
        if args.force_recompute and cache_file.exists():
            cache_file.unlink()
            cache_file = None  # force recompute by removing cache

        hpo_config = read_study_config(study_dir)
        if not hpo_config:
            print(f"  Cannot read config for {study_dir.name}, skipping")
            continue

        agg = process_study(study_dir, hpo_config, cache_file=cache_file)
        if agg is not None:
            all_aggregates.append(agg)

    # Generate tables
    hamming_aggs = [a for a in all_aggregates if a["dataset_name"] == "hamming_balls"]
    hopfield_aggs = [a for a in all_aggregates if a["dataset_name"] == "hopfield"]

    if hamming_aggs:
        tex = generate_hamming_table(hamming_aggs)
        tex_path = output_dir / "hpo_hamming_table.tex"
        tex_path.write_text(tex)
        print(f"Saved: {tex_path}")

    if hopfield_aggs:
        tex = generate_hopfield_table(hopfield_aggs)
        tex_path = output_dir / "hpo_hopfield_table.tex"
        tex_path.write_text(tex)
        print(f"Saved: {tex_path}")

    # Generate figures
    generate_bar_chart(all_aggregates, output_dir / "hpo_tvd_bar.pdf")
    generate_progression_plot(all_aggregates, output_dir / "hpo_progression.pdf",
                               show_tvd=not args.hide_tvd)

    print(f"\nDone. Output in: {output_dir}")


if __name__ == "__main__":
    main()
