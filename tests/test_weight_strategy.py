import numpy as np
import pytest

import src.core.weight_strategy as weight_strategy
from src.core import WeightStrategyContext, apply_weight_strategy


class FakeTerms:
    def __init__(self):
        self.trs = [["m0"], ["m1"]]
        self.corrs = [["c0"], ["c1"]]


class FakeEnsemble:
    def __init__(self, weights=None):
        self.weights = list(weights or [0.6, 0.4])
        self.sigma = 1.5
        self.n_samples = 11
        self.terms = FakeTerms()

    def normalize_weights(self):
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]


def test_frank_wolfe_returns_newest_weight_without_mutation():
    ensemble = FakeEnsemble([0.7, 0.3])

    frank_wolfe = apply_weight_strategy(WeightStrategyContext(ensemble=ensemble, strategy="frank_wolfe"))

    assert frank_wolfe.alpha == 0.3
    assert ensemble.weights == [0.7, 0.3]
    assert np.array_equal(frank_wolfe.weights, np.array([0.7, 0.3]))


def test_fully_corrective_replaces_weights_with_qp_result(monkeypatch):
    calls = []

    def fake_qp(**kwargs):
        calls.append(kwargs)
        return np.array([0.1, 0.9])

    monkeypatch.setattr(weight_strategy, "compute_optimal_weights_qp", fake_qp)
    ensemble = FakeEnsemble([0.5, 0.5])

    result = apply_weight_strategy(WeightStrategyContext(
        ensemble=ensemble,
        strategy="fully_corrective",
        trs_data=["data"],
    ))

    assert result.alpha == 0.9
    assert np.allclose(ensemble.weights, [0.1, 0.9])
    assert np.allclose(result.weights, [0.1, 0.9])
    assert calls == [{
        "all_trs": ensemble.terms.trs,
        "trs_data": ["data"],
        "all_corrs": ensemble.terms.corrs,
        "n_samples": ensemble.n_samples,
    }]


def test_unknown_strategy_raises_value_error():
    with pytest.raises(ValueError, match="Unknown weight_strategy"):
        apply_weight_strategy(WeightStrategyContext(ensemble=FakeEnsemble(), strategy="mystery"))
