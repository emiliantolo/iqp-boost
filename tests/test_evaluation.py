import math

import iqpopt as iqp
import numpy as np
import pytest

from src.core.evaluation import (
    EvaluationPolicy,
    compute_ensemble_training_mmd,
    evaluate_samples,
    marginalize_probs_to_wires,
    reorder_probs_to_sample_indexing,
)
from src.core.metrics import compute_tvd


def test_sampled_evaluation_keeps_metric_keys_and_exact_probability_tvd():
    x_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int8)
    samples = np.array([[0, 0], [0, 0], [1, 0], [1, 1]], dtype=np.int8)
    exact_probs = np.full(4, 0.25)

    stats = evaluate_samples(x_train, samples, sigma=1.0, exact_probs=exact_probs)

    assert set(stats) == {
        "mmd",
        "kl",
        "jsd",
        "tvd",
        "validity",
        "coverage",
        "precision",
        "recall",
        "support_match",
        "f_score",
        "corr_fro",
    }
    assert np.isclose(stats["tvd"], 0.25)
    assert math.isfinite(stats["kl"])
    assert math.isfinite(stats["jsd"])


def test_compute_tvd_accepts_exact_model_probs_without_replacing_sampled_path():
    samples = np.array([[0, 0], [0, 0]], dtype=np.int8)
    exact_probs = np.array([0.5, 0.0, 0.0, 0.5])
    model_probs = np.array([0.25, 0.25, 0.25, 0.25])

    assert np.isclose(compute_tvd(samples, exact_probs), 0.5)
    assert np.isclose(compute_tvd(samples, exact_probs, model_probs=model_probs), 0.5)


def test_visible_wire_marginalization_preserves_bit_order():
    full_probs = np.zeros(8)
    full_probs[0b000] = 0.25
    full_probs[0b101] = 0.75

    visible = marginalize_probs_to_wires(full_probs, n_qubits=3, wires=[0, 2])

    assert np.array_equal(visible, np.array([0.25, 0.0, 0.0, 0.75]))


def test_reorder_probs_to_sample_indexing_bit_reverses_circuit_order():
    circuit_order = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])

    sample_order = reorder_probs_to_sample_indexing(circuit_order, n_qubits=3)

    assert np.array_equal(sample_order, np.array([0.0, 0.4, 0.2, 0.6, 0.1, 0.5, 0.3, 0.7]))


def test_evaluation_policy_returns_exact_probs_in_sample_indexing():
    # exp(-i pi/2 Z_0) between Hadamards flips qubit 0, i.e. sample [1, 0, 0] = index 0b001
    circuit = iqp.IqpSimulator(3, [[[0]]])

    policy = EvaluationPolicy(
        x_train=np.array([[1, 0, 0]], dtype=np.int8),
        sigma=1.0,
        shots=2,
        exact_probs=np.eye(1, 8, 0b001, dtype=np.float64)[0],
        exact_metrics={"exact_metrics": {"enabled": True}},
    )

    model_probs = policy.exact_model_probs(circuit, np.array([np.pi / 2]))
    stats = policy.evaluate_exact_probs(model_probs)

    np.testing.assert_allclose(model_probs, policy.exact_probs, atol=1e-12)
    assert np.isclose(stats["tvd_exact"], 0.0)


def test_missing_validity_and_coverage_metrics_are_nan():
    x_train = np.array([[0, 0], [1, 1]], dtype=np.int8)
    samples = np.array([[0, 0], [1, 0]], dtype=np.int8)

    stats = evaluate_samples(x_train, samples, sigma=1.0, exact_probs=np.full(4, 0.25))

    for key in ("validity", "coverage", "precision", "recall", "support_match", "f_score"):
        assert math.isnan(stats[key])


def test_analytical_mmd_returns_nan_for_empty_ensemble():
    class EmptyEnsemble:
        models = []
        weights = []

    x_train = np.array([[0, 0], [1, 1]], dtype=np.int8)

    assert math.isnan(compute_ensemble_training_mmd(EmptyEnsemble(), x_train))


def test_evaluation_policy_final_sampling_flag_matches_config_semantics():
    x_train = np.array([[0, 0]], dtype=np.int8)

    skipped_policy = EvaluationPolicy(x_train=x_train, sigma=1.0, shots=4, skip_sampling=True)
    final_policy = EvaluationPolicy(
        x_train=x_train,
        sigma=1.0,
        shots=4,
        skip_sampling=True,
        final_eval_sampling=True,
    )

    assert skipped_policy.final_sampling_enabled is False
    assert final_policy.final_sampling_enabled is True


def test_evaluation_policy_adds_exact_suffix_metrics_when_enabled():
    circuit = iqp.IqpSimulator(2, [[[0]], [[1]]])  # angle pi/4 on each qubit gives the uniform distribution
    x_train = np.array([[0, 0], [1, 1]], dtype=np.int8)
    samples = np.array([[0, 0], [0, 0]], dtype=np.int8)
    policy = EvaluationPolicy(
        x_train=x_train,
        sigma=1.0,
        shots=2,
        exact_probs=np.array([0.5, 0.0, 0.0, 0.5]),
        exact_metrics={"exact_metrics": {"enabled": True}},
    )

    model_probs = policy.exact_model_probs(circuit, np.full(2, np.pi / 4))
    stats = policy.evaluate_samples(samples, model_probs=model_probs)

    assert "tvd" in stats
    assert "tvd_exact" in stats
    assert np.isclose(stats["tvd"], 0.5)
    assert np.isclose(stats["tvd_exact"], 0.5)


def test_evaluation_policy_warns_and_skips_exact_metrics_above_max_qubits():
    class Circuit:
        n_qubits = 3

        def probs(self, params):
            return np.full(8, 0.125)

    policy = EvaluationPolicy(
        x_train=np.array([[0, 0, 0]], dtype=np.int8),
        sigma=1.0,
        shots=2,
        exact_metrics={"exact_metrics": {"enabled": True, "max_qubits": 2}},
    )

    with pytest.warns(RuntimeWarning, match="max_qubits"):
        assert policy.exact_model_probs(Circuit(), np.array([1.0])) is None
