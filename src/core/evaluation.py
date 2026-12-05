"""Sampling and evaluation policy for IQP boosting experiments."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np

from src.datasets.boltzmann_metrics import pairwise_correlation_frobenius_error
from src.core.metrics import (
    compute_jsd,
    compute_kl_divergence,
    compute_mmd,
    compute_tvd,
)


def evaluate_samples(
    ground_truth: np.ndarray,
    samples: np.ndarray,
    sigma: float | list,
    exact_probs: np.ndarray | None = None,
    model_probs: np.ndarray | None = None,
) -> dict:
    """Evaluate all sample-based metrics used by experiment runners."""
    mmd = compute_mmd(ground_truth, samples, sigma)

    kl = compute_kl_divergence(samples, exact_probs)
    jsd = compute_jsd(samples, exact_probs)
    tvd = compute_tvd(samples, exact_probs)
    corr_fro = pairwise_correlation_frobenius_error(ground_truth, samples, exact_probs=exact_probs)

    stats = {
        "mmd": mmd,
        "kl": kl,
        "jsd": jsd,
        "tvd": tvd,
        "validity": float("nan"),
        "coverage": float("nan"),
        "precision": float("nan"),
        "recall": float("nan"),
        "support_match": float("nan"),
        "f_score": float("nan"),
        "corr_fro": corr_fro,
    }
    if model_probs is not None:
        stats.update(compute_exact_distribution_metrics(exact_probs, model_probs))
    return stats


def compute_exact_distribution_metrics(
    exact_probs: np.ndarray,
    model_probs: np.ndarray,
) -> dict:
    """Compute exact model-distribution metrics with suffixed keys."""
    if len(exact_probs) != len(model_probs):
        _warn_exact(
            f"exact reference length {len(exact_probs)} does not match model probability length {len(model_probs)}"
        )
        return _nan_exact_metrics()
    if not np.all(np.isfinite(model_probs)) or float(np.asarray(model_probs).sum()) <= 0:
        _warn_exact("model probabilities are non-finite or sum to a non-positive value")
        return _nan_exact_metrics()
    return {
        "kl_exact": compute_kl_divergence(None, exact_probs, model_probs=model_probs),
        "jsd_exact": compute_jsd(None, exact_probs, model_probs=model_probs),
        "tvd_exact": compute_tvd(None, exact_probs, model_probs=model_probs),
    }


def _nan_exact_metrics() -> dict:
    return {"kl_exact": float("nan"), "jsd_exact": float("nan"), "tvd_exact": float("nan")}


def _default_exact_metrics_config() -> dict:
    return {
        "enabled": False,
        "max_qubits": 20,
        "phases": {
            "baseline": True,
            "steps": False,
            "final": True,
            "per_model": True,
            "fcfw": True,
        },
    }


def resolve_exact_metrics_config(config: dict) -> dict:
    """Normalize the exact_metrics section of a run config."""
    resolved = _default_exact_metrics_config()
    raw = config.get("exact_metrics", {})
    for key, value in raw.items():
        if key == "phases":
            phases = dict(resolved["phases"])
            phases.update(value or {})
            resolved["phases"] = phases
        else:
            resolved[key] = value
    resolved["enabled"] = bool(resolved.get("enabled", False))
    resolved["max_qubits"] = int(resolved.get("max_qubits", 20))
    return resolved


def marginalize_probs_to_wires(probs: np.ndarray, n_qubits: int, wires: list[int] | None) -> np.ndarray:
    """Marginalize a full probability vector onto visible wires."""
    p = np.asarray(probs, dtype=np.float64)
    if wires is None:
        return p
    wires = [int(w) for w in wires]
    out = np.zeros(2 ** len(wires), dtype=np.float64)
    indices = np.arange(len(p), dtype=np.int64)
    bits = ((indices[:, None] >> np.arange(n_qubits, dtype=np.int64)) & 1).astype(np.int8)
    visible = bits[:, wires]
    visible_idx = np.sum(visible * (2 ** np.arange(len(wires), dtype=np.int64)), axis=1)
    np.add.at(out, visible_idx, p)
    return out


def reorder_probs_to_sample_indexing(probs: np.ndarray, n_qubits: int) -> np.ndarray:
    """Convert lexicographic circuit probabilities to little-endian sample indices."""
    p = np.asarray(probs, dtype=np.float64)
    return p.reshape([2] * n_qubits).transpose(range(n_qubits - 1, -1, -1)).ravel()


def iqp_exact_probs(circuit, params) -> np.ndarray:
    """Exact output distribution of an IQP circuit in little-endian sample indexing.

    The circuit is H^n exp(-i sum_j theta_j Z_{g_j}) H^n, so the amplitude of x is the Walsh-Hadamard
    transform of exp(i phi(z)) / 2^n with phi(z) = -sum_j theta_j (-1)^{g_j . z}. Bit i of an index is
    qubit i. Memory and time are O(2^n) and O(n 2^n), against a gate-by-gate statevector simulation.
    """
    n = circuit.n_qubits
    idx = np.arange(2**n, dtype=np.uint32 if n <= 32 else np.uint64)
    phase = np.zeros(2**n, dtype=np.float64)
    for theta, gate in zip(np.asarray(params, dtype=np.float64), circuit.gates):
        for gen in gate:
            mask = idx.dtype.type(sum(1 << int(q) for q in gen))
            phase -= theta
            phase[(np.bitwise_count(idx & mask) & 1).astype(bool)] += 2.0 * theta
    del idx
    amp = np.exp(1j * phase)
    del phase
    for k in range(n):
        view = amp.reshape(-1, 2, 2**k)
        upper = view[:, 0, :].copy()
        view[:, 0, :] += view[:, 1, :]
        view[:, 1, :] = upper - view[:, 1, :]
    probs = np.abs(amp) ** 2
    return probs / probs.sum()


def compute_ensemble_training_mmd(ensemble, ground_truth: np.ndarray) -> float:
    """Compute analytical ensemble MMD^2 wrt data using cached trace estimates."""
    if not ensemble.models or not ensemble.weights:
        return float("nan")

    n_samples = ensemble.n_samples
    m = len(ground_truth)
    n_sigmas = len(ensemble.terms.ops)
    if n_sigmas == 0:
        return float("nan")

    weights = np.asarray(ensemble.weights, dtype=float)
    mmd_vals = []

    for sigma_idx, (_, visible_ops) in ensemble.terms.ops.items():
        tr_data = np.mean(1 - 2 * ((ground_truth @ np.asarray(visible_ops).T) % 2), axis=0)

        tr_enss = np.asarray([np.asarray(t[sigma_idx]) for t in ensemble.terms.trs])
        corr_enss = np.asarray([np.asarray(c[sigma_idx]) for c in ensemble.terms.corrs])

        tr_mix = np.sum(weights[:, None] * tr_enss, axis=0)
        tr_mix_sq = np.einsum("i,ik,jk,j->k", weights, tr_enss, tr_enss, weights)
        corr_mix = np.sum((weights**2)[:, None] * corr_enss, axis=0)

        term_mix_mix = np.mean((tr_mix_sq - corr_mix) * n_samples / (n_samples - 1))
        term_mix_data = np.mean(tr_mix * tr_data)
        term_data_data = np.mean((tr_data * tr_data * m - 1) / (m - 1))

        mmd_vals.append(term_mix_mix - 2.0 * term_mix_data + term_data_data)

    return float(np.mean(mmd_vals))


@dataclass(frozen=True)
class EvaluationPolicy:
    """Owns sampling flags, seeds, and metric context for an experiment run."""

    x_train: np.ndarray
    sigma: float | list
    shots: int
    skip_sampling: bool = False
    final_eval_sampling: bool = False
    exact_probs: np.ndarray | None = None
    exact_metrics: dict | None = None

    @property
    def final_sampling_enabled(self) -> bool:
        return (not self.skip_sampling) or self.final_eval_sampling

    def exact_metrics_enabled(self, phase: str) -> bool:
        cfg = resolve_exact_metrics_config(self.exact_metrics)
        return bool(cfg["enabled"] and cfg["phases"].get(phase, False))

    def evaluate_samples(self, samples: np.ndarray, model_probs: np.ndarray | None = None) -> dict:
        return evaluate_samples(
            self.x_train,
            samples,
            self.sigma,
            exact_probs=self.exact_probs,
            model_probs=model_probs,
        )

    def evaluate_exact_probs(self, model_probs: np.ndarray) -> dict:
        return compute_exact_distribution_metrics(self.exact_probs, model_probs)

    def exact_model_probs(self, circuit, params, wires: list | None = None) -> np.ndarray | None:
        cfg = resolve_exact_metrics_config(self.exact_metrics)
        return _safe_model_probs(circuit, params, wires, cfg)

    def exact_ensemble_probs(self, ensemble, weights_override: np.ndarray | None = None) -> np.ndarray | None:
        cfg = resolve_exact_metrics_config(self.exact_metrics)
        if not _can_compute_exact_probs(ensemble.iqp_circuit, cfg):
            return None
        weights_input = ensemble.weights if weights_override is None else weights_override
        weights = np.asarray(weights_input, dtype=np.float64)
        if weights.size == 0 or len(weights) != len(ensemble.models):
            _warn_exact("ensemble weights do not match model count")
            return None
        total = float(weights.sum())
        if total <= 0:
            _warn_exact("ensemble weights sum to a non-positive value")
            return None
        weights = weights / total
        combined = None
        for weight, params in zip(weights, ensemble.models):
            probs = _safe_model_probs(ensemble.iqp_circuit, params, ensemble.wires, cfg, prechecked=True)
            if probs is None:
                return None
            combined = weight * probs if combined is None else combined + weight * probs
        if combined is None:
            return None
        return combined / combined.sum()

    def evaluate_ensemble_training_mmd(self, ensemble, ground_truth: np.ndarray | None = None) -> float:
        return compute_ensemble_training_mmd(
            ensemble,
            self.x_train if ground_truth is None else ground_truth,
        )

    def sample_and_evaluate_circuit(self, circuit, params, wires: list | None = None) -> tuple[np.ndarray, dict]:
        try:
            samples = circuit.sample(params, shots=self.shots, wires=wires)
        except TypeError:
            samples = circuit.sample(params, shots=self.shots)
        if wires is not None and samples.shape[1] != len(wires):
            samples = samples[:, wires]
        model_probs = self.exact_model_probs(circuit, params, wires) if self.exact_metrics_enabled("baseline") else None
        return samples, self.evaluate_samples(samples, model_probs=model_probs)

    def analytical_mmd_stats(self, value: float, model_probs: np.ndarray | None = None) -> dict:
        stats = {"mmd": value}
        if model_probs is not None:
            stats.update(self.evaluate_exact_probs(model_probs))
        return stats


def _can_compute_exact_probs(circuit, cfg: dict) -> bool:
    if not cfg.get("enabled", False):
        return False
    n_qubits = int(circuit.n_qubits)
    if n_qubits > int(cfg.get("max_qubits", 20)):
        _warn_exact(f"circuit has {n_qubits} qubits, above exact_metrics.max_qubits={cfg.get('max_qubits')}")
        return False
    return True


def _safe_model_probs(circuit, params, wires: list | None, cfg: dict, prechecked: bool = False) -> np.ndarray | None:
    if not prechecked and not _can_compute_exact_probs(circuit, cfg):
        return None
    try:
        probs = iqp_exact_probs(circuit, params)
    except Exception as exc:
        _warn_exact(f"failed to compute circuit probabilities: {exc}")
        return None
    if probs.ndim != 1 or probs.size == 0 or not np.all(np.isfinite(probs)):
        _warn_exact("circuit probabilities are empty, non-1D, or non-finite")
        return None
    total = float(probs.sum())
    if total <= 0:
        _warn_exact("circuit probabilities sum to a non-positive value")
        return None
    probs = probs / total
    n_qubits = int(getattr(circuit, "n_qubits", round(np.log2(len(probs)))))
    if len(probs) != 2 ** n_qubits:
        _warn_exact("circuit probability vector length is not 2**n_qubits")
        return None
    probs = marginalize_probs_to_wires(probs, n_qubits, wires)
    probs = probs / probs.sum()
    return probs


def _warn_exact(reason: str) -> None:
    warnings.warn(f"Skipping exact distribution metrics: {reason}", RuntimeWarning, stacklevel=2)
