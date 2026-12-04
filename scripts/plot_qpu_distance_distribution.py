"""Plot distance-to-nearest-center distribution for QPU shots (54-qubit hamming balls).

Two-panel plot matching the hamming_distance_distribution.png format:
  Left  — Single model (model 0) vs ground truth vs random
  Right — Ensemble (FCFW-weighted) vs ground truth vs random
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.core.metrics import compute_hamming_matrix


def load_centers(artifact_path: Path) -> np.ndarray:
    """Load dataset centers from the artifact + dataset.json sidecar."""
    with open(artifact_path) as f:
        art = json.load(f)
    spec = art["dataset"]["spec"]
    params = spec["params"]
    rng = np.random.default_rng(params["pattern_seed"])
    centers = rng.integers(0, 2, size=(params["K"], params["n_qubits"]), dtype=np.int8)
    return centers


def load_shots(inference_dir: Path) -> list[np.ndarray]:
    """Load per-model shot files from an inference run directory."""
    shots = []
    for i in range(100):
        candidates = list(inference_dir.glob(f"ensemble_model_{i}_shots_*.npy"))
        if not candidates:
            break
        shots.append(np.load(candidates[0]))
    return shots


def combine_by_weights(pools: list[np.ndarray], weights: np.ndarray, total: int) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    counts = np.floor(w * total).astype(int)
    remainder = total - counts.sum()
    if remainder > 0:
        idxs = np.argsort(-w)
        for i in range(remainder):
            counts[idxs[i % len(idxs)]] += 1
    selected = []
    for pool, c in zip(pools, counts):
        if c <= 0 or len(pool) == 0:
            continue
        if c <= len(pool):
            idxs = np.random.choice(len(pool), size=c, replace=False)
        else:
            idxs = np.random.choice(len(pool), size=c, replace=True)
        selected.append(pool[idxs])
    return np.vstack(selected) if selected else np.empty((0, pools[0].shape[1]), dtype=np.int8)


def distance_to_nearest_center(samples: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return compute_hamming_matrix(samples, centers).min(axis=1)


def random_uniform_distances(n_qubits: int, centers: np.ndarray, n_samples: int = 10000,
                             seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, 2, size=(n_samples, n_qubits), dtype=np.int8)
    return distance_to_nearest_center(samples, centers)


def distance_distribution(distances: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (bin_centers, probabilities) from distance array."""
    counts, edges = np.histogram(distances, bins=bins, density=True)
    # convert density to percentage
    bin_width = np.diff(edges)
    probs = counts * bin_width * 100
    centers = (edges[:-1] + edges[1:]) / 2
    return centers, probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact_path", type=str)
    parser.add_argument("--inference-dir", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    artifact_path = Path(args.artifact_path)
    artifact_dir = artifact_path.parent

    # Resolve inference dir
    if args.inference_dir:
        inference_dir = Path(args.inference_dir)
    else:
        inf_root = artifact_dir / "inference_results"
        subdirs = sorted(inf_root.iterdir(), key=lambda p: p.stat().st_mtime)
        inference_dir = subdirs[-1]

    output_dir = Path(args.output) if args.output else inference_dir / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    centers = load_centers(artifact_path)
    n_qubits = centers.shape[1]
    K = centers.shape[0]

    with open(artifact_path) as f:
        art = json.load(f)
    std_weights = np.array(art["weights"]["final_mixture_weights"])
    fcfw_weights = np.array(art["weights"]["fcfw"]["final_mixture_weights"])

    # Load training data
    train_path = artifact_dir / "dataset_train_samples.npz"
    with np.load(train_path) as d:
        x_train = np.asarray(d["x_train"], dtype=np.int8)

    # Load QPU shots
    shot_pools = load_shots(inference_dir)
    print(f"Loaded {len(shot_pools)} model shot pools ({len(shot_pools[0])} shots each)")

    model0_shots = shot_pools[0]
    ensemble_std_shots = combine_by_weights(shot_pools, std_weights, len(x_train))
    ensemble_fcfw_shots = combine_by_weights(shot_pools, fcfw_weights, len(x_train))

    # Compute distances
    gt_dists = distance_to_nearest_center(x_train, centers)
    model0_dists = distance_to_nearest_center(model0_shots, centers)
    ensemble_std_dists = distance_to_nearest_center(ensemble_std_shots, centers)
    ensemble_fcfw_dists = distance_to_nearest_center(ensemble_fcfw_shots, centers)
    random_dists = random_uniform_distances(n_qubits, centers)

    # Shared bins
    max_d = int(max(gt_dists.max(), model0_dists.max(), ensemble_std_dists.max(), ensemble_fcfw_dists.max(), random_dists.max()))
    bins = np.arange(0, max_d + 2) - 0.5

    gt_bc, gt_probs = distance_distribution(gt_dists, bins)
    m0_bc, m0_probs = distance_distribution(model0_dists, bins)
    ens_std_bc, ens_std_probs = distance_distribution(ensemble_std_dists, bins)
    ens_fcfw_bc, ens_fcfw_probs = distance_distribution(ensemble_fcfw_dists, bins)
    rnd_bc, rnd_probs = distance_distribution(random_dists, bins)

    # --- Plot ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    # Left: single model
    ax1.plot(gt_bc, gt_probs, "o-", color="black", linewidth=2, markersize=5, label="Ground truth (train)")
    ax1.plot(m0_bc, m0_probs, "s-", color="tab:blue", linewidth=2, markersize=5, label="Model 0 QPU")
    ax1.plot(rnd_bc, rnd_probs, "x--", color="red", linewidth=1.5, markersize=5, alpha=0.7, label="Random uniform")
    ax1.set_xlabel("Hamming distance to nearest center")
    ax1.set_ylabel("Probability (%)")
    ax1.set_title("Single model (model 0)")
    ax1.legend(fontsize=9)

    # Right: ensemble FCFW
    ax2.plot(gt_bc, gt_probs, "o-", color="black", linewidth=2, markersize=5, label="Ground truth (train)")
    ax2.plot(ens_std_bc, ens_std_probs, "s--", color="tab:blue", linewidth=2, markersize=5, label="Ensemble std QPU")
    ax2.plot(ens_fcfw_bc, ens_fcfw_probs, "^-", color="tab:orange", linewidth=2, markersize=5, label="Ensemble FCFW QPU")
    ax2.plot(rnd_bc, rnd_probs, "x--", color="red", linewidth=1.5, markersize=5, alpha=0.7, label="Random uniform")
    ax2.set_xlabel("Hamming distance to nearest center")
    ax2.set_ylabel("Probability (%)")
    ax2.set_title("Ensemble (FCFW-weighted)")
    ax2.legend(fontsize=9)

    fig.suptitle(f"Hamming Balls {n_qubits}q K={K} — QPU distance to nearest center", fontsize=13, y=1.02)

    png_path = output_dir / "hamming_distance_distribution_qpu.png"
    pdf_path = output_dir / "hamming_distance_distribution_qpu.pdf"
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path}")

    # Print summary
    print(f"\nGround truth mean distance:      {gt_dists.mean():.3f}")
    print(f"Model 0 QPU mean distance:       {model0_dists.mean():.3f}")
    print(f"Ensemble std QPU mean distance:  {ensemble_std_dists.mean():.3f}")
    print(f"Ensemble FCFW QPU mean distance: {ensemble_fcfw_dists.mean():.3f}")
    print(f"Random uniform mean distance:    {random_dists.mean():.3f}")


if __name__ == "__main__":
    main()
