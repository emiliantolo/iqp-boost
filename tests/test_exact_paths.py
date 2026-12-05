import numpy as np
import pytest

from src.core.circuits import setup_iqp_circuit
from src.core.evaluation import iqp_exact_probs, reorder_probs_to_sample_indexing
from src.datasets.hamming_balls import HammingBallsDataset


@pytest.mark.parametrize("n_qubits, circuit_config", [
    (9, {"topology": "grid2d", "distance": 1, "max_weight": 2, "height": 3, "width": 3, "n_ancilla": 0}),
    (8, {"topology": "aachen_heavy_hex"}),
    (6, {"topology": "local", "distance": 6, "max_weight": 2}),
])
def test_iqp_exact_probs_matches_statevector(n_qubits, circuit_config):
    circuit = setup_iqp_circuit(n_qubits, **circuit_config)[0]
    params = np.random.default_rng(0).normal(size=len(circuit.gates))

    reference = reorder_probs_to_sample_indexing(np.asarray(circuit.probs(params)), n_qubits)

    np.testing.assert_allclose(iqp_exact_probs(circuit, params), reference, atol=1e-12)


def test_reorder_reverses_bit_order():
    n = 5
    probs = np.random.default_rng(1).random(2**n)
    out = reorder_probs_to_sample_indexing(probs, n)
    for idx in range(2**n):
        reversed_idx = int(format(idx, f"0{n}b")[::-1], 2)
        assert out[reversed_idx] == probs[idx]


def test_bernoulli_mixture_probs_match_closed_form():
    ds = HammingBallsDataset(n_qubits=10, K=3, p=0.1, pattern_seed=4, max_exact_states=2**10)
    bits = (np.arange(2**10)[:, None] >> np.arange(10)) & 1
    d = (bits[:, None, :] != ds.centers[None]).sum(axis=2)
    expected = (0.1**d * 0.9 ** (10 - d)).mean(axis=1)

    np.testing.assert_allclose(ds.probs, expected / expected.sum(), rtol=1e-12)
