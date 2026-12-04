"""Catalog of supported config-driven datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.datasets.hamming_balls import HammingBallsDataset
from src.datasets.hopfield import HopfieldDataset
from src.core import EvaluationPolicy


@dataclass(frozen=True)
class DatasetBundle:
    """Catalog-owned dataset integration consumed by experiment runners."""

    dataset_name: str
    x_train: np.ndarray
    exact_probs: np.ndarray | None = None

    @property
    def n_qubits(self) -> int:
        return int(self.x_train.shape[1])

    def build_evaluation_policy(
        self,
        sigma: float | list,
        shots: int,
        skip_sampling: bool = False,
        final_eval_sampling: bool = False,
        exact_metrics: dict | None = None,
    ) -> EvaluationPolicy:
        return EvaluationPolicy(
            x_train=self.x_train,
            sigma=sigma,
            shots=shots,
            skip_sampling=skip_sampling,
            final_eval_sampling=final_eval_sampling,
            exact_probs=self.exact_probs,
            exact_metrics=exact_metrics,
        )


def _unsupported_dataset_error(dataset_key: str) -> ValueError:
    supported = ", ".join(SUPPORTED_DATASETS)
    return ValueError(f"Unsupported dataset '{dataset_key}'. Supported datasets: {supported}.")


def _build_hamming_balls_bundle(params: dict[str, Any], config: dict[str, Any]) -> DatasetBundle:
    train_samples = int(config.get("train_samples", 1000))
    data_seed = int(config.get("data_seed", 0))
    n_qubits = int(params.get("n_qubits", 16))
    K = int(params.get("K", 8))
    p = float(params.get("p", 0.1))
    pattern_seed = int(params.get("pattern_seed", 0))
    max_exact_states = int(params.get("max_exact_states", 2**20))

    ds = HammingBallsDataset(
        n_qubits=n_qubits,
        K=K,
        p=p,
        pattern_seed=pattern_seed,
        max_exact_states=max_exact_states,
    )

    return DatasetBundle(
        dataset_name=f"Hamming Balls (n={n_qubits}, K={K}, p={p})",
        x_train=ds.generate(n_samples=train_samples, seed=data_seed),
        exact_probs=ds.probs,
    )


def _build_hopfield_bundle(params: dict[str, Any], config: dict[str, Any]) -> DatasetBundle:
    train_samples = int(config.get("train_samples", 1000))
    data_seed = int(config.get("data_seed", 0))
    n_qubits = int(params.get("n_qubits", 16))
    n_patterns = int(params.get("n_patterns", 5))
    beta = float(params.get("beta", 2.0))
    pattern_seed = int(params.get("pattern_seed", 0))
    max_exact_states = int(params.get("max_exact_states", 2**20))

    ds = HopfieldDataset(
        n_qubits=n_qubits,
        n_patterns=n_patterns,
        beta=beta,
        pattern_seed=pattern_seed,
        max_exact_states=max_exact_states,
    )

    return DatasetBundle(
        dataset_name=f"Hopfield ({n_qubits}q, {n_patterns}p)",
        x_train=ds.generate(n_samples=train_samples, seed=data_seed),
        exact_probs=ds.probs,
    )


_CATALOG = {
    "hopfield": _build_hopfield_bundle,
    "hamming_balls": _build_hamming_balls_bundle,
}

SUPPORTED_DATASETS = tuple(_CATALOG)


def build_dataset_bundle(dataset_spec: dict[str, Any], config: dict[str, Any]) -> DatasetBundle:
    """Create dataset artifacts for a config-driven experiment."""
    if not isinstance(dataset_spec, dict):
        raise ValueError("Each run requires a 'dataset' object with at least a 'name'.")

    dataset_key = str(dataset_spec.get("name", "")).strip().lower()
    params = dataset_spec.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("Dataset 'params' must be an object when provided.")

    builder = _CATALOG.get(dataset_key)
    if builder is None:
        raise _unsupported_dataset_error(dataset_key)

    return builder(params, config)
