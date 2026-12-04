from abc import ABC, abstractmethod
import numpy as np


class BinaryDataset(ABC):
    """
    Abstract base class for all binary dataset generators.
    Ensures that generated data is represented as binary strings (numpy arrays of 0s and 1s).
    """

    def __init__(self):
        self.data = None

    @abstractmethod
    def _generate_samples(self, n_samples: int, seed: int = 0) -> np.ndarray:
        """
        Generate n_samples from the dataset-specific distribution.
        """
        pass

    def generate(self, n_samples: int, seed: int = 0) -> np.ndarray:
        """Generate binary data."""
        self.data = np.asarray(self._generate_samples(n_samples, seed=seed), dtype=np.int8)
        return self.data
