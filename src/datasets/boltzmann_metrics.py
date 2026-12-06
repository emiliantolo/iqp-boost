"""Metrics for Boltzmann-style dataset integrations."""

from __future__ import annotations

import numpy as np


def _ensure_2d_samples(samples: np.ndarray) -> np.ndarray:
    values = np.asarray(samples, dtype=np.int8)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2:
        raise ValueError("samples must be a 2D array of binary strings")
    return (values > 0).astype(np.int8)


def spin_covariance_from_samples(samples: np.ndarray) -> np.ndarray:
    """Estimate the spin covariance matrix from binary samples in {0, 1}."""
    values = _ensure_2d_samples(samples)
    if len(values) == 0:
        return np.zeros((values.shape[1], values.shape[1]), dtype=np.float64)

    spins = 1.0 - 2.0 * values.astype(np.float64)
    mean = spins.mean(axis=0, keepdims=True)
    centered = spins - mean
    return (centered.T @ centered) / len(spins)


def spin_covariance_from_probs(exact_probs: np.ndarray) -> np.ndarray:
    """Compute the exact spin covariance matrix from a full probability tensor."""
    p = np.asarray(exact_probs, dtype=np.float64)
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("exact_probs must be a non-empty 1D probability vector")

    n_qubits = int(round(np.log2(len(p))))
    if 2 ** n_qubits != len(p):
        raise ValueError("exact_probs length must be a power of 2")

    mean = np.zeros(n_qubits)
    second_moment = np.zeros((n_qubits, n_qubits))
    chunk = 2**20  # bounds the (states x qubits) spin matrix, which needs hundreds of GB beyond ~26 qubits
    for start in range(0, len(p), chunk):
        indices = np.arange(start, min(start + chunk, len(p)), dtype=np.int64)
        spins = 1.0 - 2.0 * ((indices[:, None] >> np.arange(n_qubits)) & 1)
        weights = p[start:start + chunk]
        mean += weights @ spins
        second_moment += (spins.T * weights) @ spins
    return second_moment - np.outer(mean, mean)


def covariance_matrices(
    data_samples: np.ndarray | None,
    model_samples: np.ndarray,
    exact_probs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return data/model spin covariance matrices for scoring."""
    sigma_model = spin_covariance_from_samples(model_samples)
    if exact_probs is not None:
        sigma_data = spin_covariance_from_probs(exact_probs)
    elif data_samples is not None:
        sigma_data = spin_covariance_from_samples(data_samples)
    else:
        raise ValueError("either data_samples or exact_probs must be provided")
    return sigma_data, sigma_model


def pairwise_correlation_frobenius_error(
    data_samples: np.ndarray | None,
    model_samples: np.ndarray,
    exact_probs: np.ndarray | None = None,
) -> float:
    """Return ||Sigma_data - Sigma_model||_F using spins in {-1, +1}."""
    sigma_data, sigma_model = covariance_matrices(data_samples, model_samples, exact_probs=exact_probs)
    return float(np.linalg.norm(sigma_data - sigma_model, ord='fro'))
