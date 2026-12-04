import numpy as np

from .base import BinaryDataset
from .boltzmann_utils import dense_boltzmann_probs, sample_from_probs

class HopfieldDataset(BinaryDataset):
    """Dataset based on the Boltzmann distribution of a Hopfield network."""
    
    def __init__(
        self,
        n_qubits: int = 16,
        n_patterns: int = 5,
        beta: float = 2.0,
        pattern_seed: int = 0,
        batch_size: int = 2**20,
        max_exact_states: int = 2**20,
    ):
        super().__init__()
        if n_qubits <= 0: raise ValueError("n_qubits must be positive")
        if n_patterns <= 0: raise ValueError("n_patterns must be positive")
        if beta <= 0: raise ValueError("beta must be positive")

        self.n_qubits = n_qubits
        self.n_patterns = n_patterns
        self.beta = beta
        self.pattern_seed = pattern_seed
        self.batch_size = batch_size
        self.max_exact_states = int(max_exact_states)
        rng = np.random.default_rng(pattern_seed)
        self.patterns = rng.choice([-1.0, 1.0], size=(n_patterns, n_qubits))

        self.J = sum(np.outer(p, p) for p in self.patterns) / n_qubits
        np.fill_diagonal(self.J, 0)

        self._exact_mode = 2 ** self.n_qubits <= self.max_exact_states
        self.probs = self._compute_boltzmann() if self._exact_mode else None

    def _compute_boltzmann(self):
        return dense_boltzmann_probs(self.J, self.beta, self.batch_size)

    def _generate_samples(self, n_samples: int, seed: int = 0) -> np.ndarray:
        return sample_from_probs(self.probs, self.n_qubits, n_samples, seed=seed)
