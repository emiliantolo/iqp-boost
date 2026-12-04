"""Sample and evaluation metrics for IQP boosting."""

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy


def compute_hamming_matrix(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Computes the exact Hamming distance matrix using BLAS."""
    X_f = X.astype(np.float32)
    Y_f = Y.astype(np.float32)
    X_sum = np.sum(X_f, axis=1, keepdims=True)
    Y_sum = np.sum(Y_f, axis=1)
    return X_sum + Y_sum - 2 * (X_f @ Y_f.T)


def compute_distributions(
    model_samples: np.ndarray,
    exact_probs: np.ndarray,
    smoothing: float = 1e-10,
    model_probs: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the exact data distribution and the model distribution.

    ``exact_probs`` (a 2^n probability vector) is the ground-truth
    distribution. When ``model_probs`` is provided, it is used directly as the
    model distribution instead of building a histogram from ``model_samples``.
    """
    if model_probs is not None:
        p_model = np.asarray(model_probs, dtype=np.float64)
        p_model = p_model / p_model.sum()
        p_data = np.asarray(exact_probs, dtype=np.float64)
        p_data = p_data / p_data.sum()
        return p_data, p_model

    model_samples = np.asarray(model_samples, dtype=int)

    def binary_to_int(samples):
        return np.sum(samples * (2 ** np.arange(samples.shape[1])), axis=1)

    p_data = np.asarray(exact_probs, dtype=np.float64)
    n_bins_exact = len(p_data)
    model_ints = binary_to_int(model_samples)
    model_counts = np.bincount(model_ints, minlength=n_bins_exact).astype(np.float64)
    if smoothing > 0:
        model_counts += smoothing
    total = model_counts.sum()
    p_model = model_counts / total if total > 0 else model_counts
    return p_data, p_model


def compute_kl_divergence(
    model_samples: np.ndarray,
    exact_probs: np.ndarray,
    model_probs: np.ndarray = None,
) -> float:
    """Compute KL divergence between discrete sample distributions using Scipy."""
    p_data, p_model = compute_distributions(model_samples, exact_probs, model_probs=model_probs)
    return float(entropy(p_data, p_model))


def compute_jsd(
    model_samples: np.ndarray,
    exact_probs: np.ndarray,
    model_probs: np.ndarray = None,
) -> float:
    """Compute Jensen-Shannon Distance (metric) using Scipy."""
    p_data, p_model = compute_distributions(model_samples, exact_probs, model_probs=model_probs)
    return float(jensenshannon(p_data, p_model))


def compute_tvd(
    model_samples: np.ndarray,
    exact_probs: np.ndarray,
    model_probs: np.ndarray = None,
) -> float:
    """Compute Total Variation Distance (TVD)."""
    p_data, p_model = compute_distributions(model_samples, exact_probs, smoothing=0.0, model_probs=model_probs)
    return 0.5 * np.sum(np.abs(p_data - p_model))


def compute_mmd(ground_truth: np.ndarray, samples: np.ndarray, sigma: float | list) -> float:
    """Compute UNBIASED MMD^2 for Gaussian kernel, averaged over sigmas."""
    sigmas = [sigma] if isinstance(sigma, (int, float)) else sigma

    H_gt_gt = compute_hamming_matrix(ground_truth, ground_truth)
    H_s_s = compute_hamming_matrix(samples, samples)
    H_gt_s = compute_hamming_matrix(ground_truth, samples)
    m = len(ground_truth)
    n = len(samples)

    def unbiased_self(H, n_points, k_fn):
        if n_points <= 1:
            return 0.0
        k_mat = k_fn(H)
        return (np.sum(k_mat) - n_points) / (n_points * (n_points - 1))

    mmd_components = []
    for s in sigmas:
        k_fn = lambda h, s=s: np.exp(-h / (2 * s**2))
        mmd_sq = (
            unbiased_self(H_gt_gt, m, k_fn)
            + unbiased_self(H_s_s, n, k_fn)
            - 2 * np.mean(k_fn(H_gt_s))
        )
        mmd_components.append(float(mmd_sq))

    return sum(mmd_components) / len(mmd_components)
