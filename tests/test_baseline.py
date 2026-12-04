import jax
import numpy as np

import src.run.baseline as baseline
from src.run import BaselineContext, BaselineResult, run_baselines


class FakeEvaluation:
    def __init__(self):
        self.sampled_circuits = []

    def sample_and_evaluate_circuit(self, circuit, params, wires=None):
        self.sampled_circuits.append((circuit, params, wires))
        return np.ones((2, 2), dtype=np.int8), {"mmd": 0.25}


class FakeTrainer:
    losses = [0.9, 0.7]
    final_params = np.array([1.0])


def test_baseline_none_trains_nothing(monkeypatch):
    monkeypatch.setattr(baseline, "train_standalone_model", lambda *args: (_ for _ in ()).throw(AssertionError))

    result = run_baselines(_context(config={"baseline": "none"}))

    assert result.standalone_stats is None
    assert result.standalone_params is None


def test_standalone_sampled_path_returns_samples_and_preserves_training_loss(monkeypatch):
    monkeypatch.setattr(baseline, "train_standalone_model", lambda context, key, epochs: (key, FakeTrainer(), "params"))
    monkeypatch.setattr(baseline, "report_baseline", lambda *args, **kwargs: None)
    evaluation = FakeEvaluation()

    result = run_baselines(_context(config={"baseline": "standalone"}, evaluation=evaluation))

    assert np.array_equal(result.standalone_samples, np.ones((2, 2), dtype=np.int8))
    assert result.standalone_stats == {"mmd": 0.25, "training_loss": 0.7}
    assert result.standalone_params == "params"
    assert result.standalone_train_losses == [0.9, 0.7]
    assert evaluation.sampled_circuits == [("circuit", "params", None)]


def test_reference_prefers_standalone_and_falls_back_to_synthetic():
    standalone = BaselineResult(key=jax.random.PRNGKey(0), standalone_stats={"mmd": 0.1})
    assert standalone.reference_or_synthetic(0.9) == {"mmd": 0.1}

    none = BaselineResult(key=jax.random.PRNGKey(0))
    assert none.reference_or_synthetic(0.9) == {"mmd": 0.9}


def _context(*, config=None, evaluation=None):
    cfg = {
        "baseline": "none",
        "n_models": 1,
        "epochs_per_step": 2,
        "learning_rate": 0.01,
        **(config or {}),
    }
    return BaselineContext(
        config=cfg,
        circuit="circuit",
        x_train=np.array([[0, 0]], dtype=np.int8),
        key=jax.random.PRNGKey(0),
        sigma=1.0,
        n_ops=4,
        n_samples=8,
        wires=None,
        monitor_interval=None,
        turbo_opt=None,
        evaluation=evaluation or FakeEvaluation(),
    )
