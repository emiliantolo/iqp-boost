import numpy as np

from .base import BinaryDataset
from .boltzmann_utils import sample_from_probs


class HammingBallsDataset(BinaryDataset):
    """Mixture of Hamming Balls: K planted binary centers with bit-flip noise."""

    def __init__(
        self,
        n_qubits: int = 16,
        K: int = 8,
        p: float = 0.1,
        pattern_seed: int = 0,
        max_exact_states: int = 2**20,
    ):
        super().__init__()
        if n_qubits <= 0:
            raise ValueError("n_qubits must be positive")
        if K <= 0:
            raise ValueError("K must be positive")
        if not 0 < p < 1:
            raise ValueError("p must be in (0, 1)")

        self.n_qubits = int(n_qubits)
        self.K = int(K)
        self.p = float(p)
        self.pattern_seed = int(pattern_seed)
        self.max_exact_states = int(max_exact_states)

        rng = np.random.default_rng(self.pattern_seed)
        self.centers = rng.integers(0, 2, size=(self.K, self.n_qubits), dtype=np.int8)

        self._exact_mode = 2**self.n_qubits <= self.max_exact_states
        self.probs = self._compute_exact_probs() if self._exact_mode else None

    def _compute_exact_probs(self) -> np.ndarray:
        n = self.n_qubits
        indices = np.arange(2**n, dtype=np.uint32 if n <= 32 else np.uint64)
        by_distance = self.p ** np.arange(n + 1) * (1.0 - self.p) ** (n - np.arange(n + 1))
        probs = np.zeros(2**n, dtype=np.float64)
        for center in self.centers:
            center_index = indices.dtype.type(int(center @ (1 << np.arange(n, dtype=np.int64))))
            probs += by_distance[np.bitwise_count(indices ^ center_index)]
        return probs / probs.sum()

    def _generate_samples(self, n_samples: int, seed: int = 0) -> np.ndarray:
        if self.probs is not None:
            return sample_from_probs(self.probs, self.n_qubits, n_samples, seed=seed)
        rng = np.random.default_rng(seed)
        k_indices = rng.integers(0, self.K, size=n_samples)
        samples = self.centers[k_indices].copy()
        flip_mask = rng.random((n_samples, self.n_qubits)) < self.p
        samples ^= flip_mask.astype(np.int8)
        return samples
