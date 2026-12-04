import numpy as np

from src.datasets import DatasetBundle
from src.run.final_evaluation import FcfwEvaluationResult
from src.run import FinalEvaluationContext, run_final_evaluation


class RecordingOutput:
    def __init__(self):
        self.saved = None

    def save_results_csv(self, metrics_history, baseline_stats=None, summary_rows=None):
        self.saved = {
            "metrics_history": metrics_history,
            "baseline_stats": baseline_stats,
            "summary_rows": summary_rows,
        }


class FakeEvaluation:
    def __init__(self, final_sampling_enabled=False, sampling_enabled=False):
        self.final_sampling_enabled = final_sampling_enabled
        self.sampling_enabled = sampling_enabled
        self.sample_evaluations = []
        self.training_evaluations = []
        self.exact_phases = set()

    def evaluate_samples(self, samples, model_probs=None):
        self.sample_evaluations.append(np.asarray(samples))
        stats = {"mmd": float(np.asarray(samples).sum())}
        if model_probs is not None:
            stats["tvd_exact"] = float(np.asarray(model_probs).sum())
        return stats

    def evaluate_ensemble_training_mmd(self, ensemble, ground_truth=None):
        self.training_evaluations.append(ground_truth)
        if ground_truth is None:
            return 0.5
        return float(np.asarray(ground_truth).sum())

    def exact_metrics_enabled(self, phase):
        return phase in self.exact_phases

    def exact_ensemble_probs(self, ensemble):
        return np.array([0.25, 0.75])

    def exact_model_probs(self, circuit, params, wires=None):
        return np.array([0.4, 0.6])

    def evaluate_exact_probs(self, model_probs):
        return {"tvd_exact": float(np.asarray(model_probs).sum())}


class FakeEnsemble:
    def __init__(self):
        self.models = [np.array([0]), np.array([1])]
        self.weights = [0.5, 0.5]
        self.sample_calls = []
        self.iqp_circuit = object()
        self.wires = None
        self.n_models = 2
        self.sigma = 1.0
        self.n_ops = 4
        self.n_samples = 8
        self.lambda_dual = 1.0
        self.max_batch_ops = None
        self.max_batch_samples = None

    def sample(self, shots, rng, return_details=False):
        self.sample_calls.append({"shots": shots, "return_details": return_details})
        final_samples = np.ones((shots, 2), dtype=np.int8)
        if not return_details:
            return final_samples
        per_model = [
            np.zeros((1, 2), dtype=np.int8),
            np.ones((1, 2), dtype=np.int8),
        ]
        return final_samples, np.array([1, 1]), per_model

    def snapshot_state(self):
        return {"models": self.models, "weights": self.weights}

    def restore_state(self, snapshot):
        self.models = snapshot["models"]
        self.weights = snapshot["weights"]


def test_analytical_final_evaluation_writes_final_stats_and_no_samples(monkeypatch):
    _disable_plotting(monkeypatch)
    ensemble = FakeEnsemble()
    context = _context(
        ensemble=ensemble,
        standalone_stats={"mmd": 1.0},
        ensemble_metrics_history={"mmd": [0.8], "training_loss": [0.7, 0.6], "step": [0], "alpha": [1.0]},
    )

    result = run_final_evaluation(context)

    assert result.final_stats == {"mmd": 0.6}
    assert result.final_ensemble_samples is None
    assert result.per_model_samples == []
    assert ensemble.sample_calls == []
    assert context.output.saved["summary_rows"][0] == {
        "step": -4,
        "label": "ensemble_final",
        "metrics": result.final_stats,
    }


def test_sampled_final_evaluation_reuses_final_sample_for_per_model_rows(monkeypatch):
    _disable_plotting(monkeypatch)
    ensemble = FakeEnsemble()
    evaluation = FakeEvaluation(final_sampling_enabled=True, sampling_enabled=True)
    context = _context(
        ensemble=ensemble,
        evaluation=evaluation,
        shots=3,
    )

    result = run_final_evaluation(context)

    assert len(ensemble.sample_calls) == 1
    assert ensemble.sample_calls[0] == {"shots": 3, "return_details": True}
    assert np.array_equal(result.final_ensemble_samples, np.ones((3, 2), dtype=np.int8))
    assert len(result.per_model_samples) == 2
    assert len(evaluation.sample_evaluations) == 3


def test_fcfw_enabled_adds_summary_rows_and_weights(monkeypatch):
    _disable_plotting(monkeypatch)
    calls = []

    def fake_fcfw(*args, **kwargs):
        calls.append((args, kwargs))
        return FcfwEvaluationResult(
            metrics={"mmd": 0.123, "tvd": float("nan")},
            weights=np.array([1.0]),
        )

    monkeypatch.setattr("src.run.final_evaluation.compute_fcfw_stats", fake_fcfw)
    context = _context()

    result = run_final_evaluation(context)

    labels = [row["label"] for row in context.output.saved["summary_rows"]]
    assert labels == ["ensemble_final", "ensemble_fcfw"]
    assert np.array_equal(result.ensemble_fcfw_weights, np.array([1.0]))
    assert len(calls) == 1


def test_final_evaluation_context_does_not_require_baseline_samples(monkeypatch):
    _disable_plotting(monkeypatch)
    context = _context()

    result = run_final_evaluation(context)

    assert result.final_stats["mmd"] == 0.7


def test_sampled_final_evaluation_adds_exact_final_and_per_model_rows(monkeypatch):
    _disable_plotting(monkeypatch)
    evaluation = FakeEvaluation(final_sampling_enabled=True, sampling_enabled=True)
    evaluation.exact_phases = {"final", "per_model"}
    context = _context(evaluation=evaluation, shots=3)

    result = run_final_evaluation(context)

    assert result.final_stats["tvd_exact"] == 1.0
    model_rows = context.output.saved["summary_rows"]
    assert model_rows[0]["metrics"]["tvd_exact"] == 1.0
    assert len(evaluation.sample_evaluations) == 3


def test_fcfw_exact_metrics_are_added_when_phase_enabled(monkeypatch):
    _disable_plotting(monkeypatch)

    def fake_fcfw_stats(*args, **kwargs):
        from src.run.final_evaluation import FcfwEvaluationResult

        evaluation = args[4]
        metrics = {"mmd": 0.123}
        if evaluation.exact_metrics_enabled("fcfw"):
            metrics.update(evaluation.evaluate_exact_probs(np.array([0.5, 0.5])))
        return FcfwEvaluationResult(metrics=metrics, weights=np.array([1.0]))

    monkeypatch.setattr("src.run.final_evaluation.compute_fcfw_stats", fake_fcfw_stats)
    evaluation = FakeEvaluation(final_sampling_enabled=True, sampling_enabled=True)
    evaluation.exact_phases = {"fcfw"}
    context = _context(evaluation=evaluation)

    run_final_evaluation(context)

    summary = context.output.saved["summary_rows"]
    assert summary[-1]["label"] == "ensemble_fcfw"
    assert summary[-1]["metrics"]["tvd_exact"] == 1.0


def _context(
    *,
    config=None,
    dataset=None,
    output=None,
    ensemble=None,
    standalone_stats=None,
    ensemble_metrics_history=None,
    evaluation=None,
    shots=4,
    rng_seed=11,
    reference_stats=None,
) -> FinalEvaluationContext:
    config = {"n_models": 1, **(config or {})}
    return FinalEvaluationContext(
        config=config,
        dataset=dataset or DatasetBundle("Synthetic", np.array([[0, 0]], dtype=np.int8)),
        output=output or RecordingOutput(),
        ensemble=ensemble or FakeEnsemble(),
        standalone_stats=standalone_stats,
        ensemble_metrics_history=ensemble_metrics_history or {
            "mmd": [0.8],
            "training_loss": [0.7],
            "step": [0],
            "alpha": [1.0],
        },
        evaluation=evaluation or FakeEvaluation(final_sampling_enabled=False),
        shots=shots,
        rng_seed=rng_seed,
        reference_stats=reference_stats or {"mmd": 1.0},
    )


def _disable_plotting(monkeypatch):
    monkeypatch.setattr(
        "src.run.final_evaluation.compute_fcfw_stats",
        lambda *args, **kwargs: FcfwEvaluationResult(metrics={"mmd": 0.123}, weights=np.array([1.0])),
    )
    monkeypatch.setattr("src.run.final_evaluation.report_final", lambda *args, **kwargs: None)
    monkeypatch.setattr("src.run.final_evaluation.report_metrics_table", lambda *args, **kwargs: None)
