import json
from pathlib import Path

import numpy as np
import pytest

from src.hpo.objective import resolve_objective_spec, validate_objective_before_training
from src.hpo.study import run_hpo


class FakeEnsemble:
    def save(self, path):
        Path(path).write_text(json.dumps({"models": [], "weights": []}))


def _config(tmp_path, **overrides):
    config = {
        "study_name": "objective_hpo",
        "n_trials": 1,
        "sampler_seed": 123,
        "output_dir": str(tmp_path / "hpo"),
        "dataset": {"name": "hamming_balls", "params": {"n_qubits": 4, "K": 2, "p": 0.1}},
        "plot": {"kind": "none"},
        "fixed_config": {
            "rng_seed": 7,
            "shots": 8,
            "n_samples": 4,
            "circuit_config": {"topology": "neighbour", "distance": 1, "max_weight": 1},
        },
        "search_space": {},
        "objective_metric": "mmd",
    }
    config.update(overrides)
    return config


def test_tvd_exact_objective_uses_tvd_exact(monkeypatch, tmp_path):
    def fake_bundle(dataset_spec, config, plot_spec):
        return {
            "dataset_name": "Hamming Balls",
            "x_train": np.zeros((4, 4), dtype=np.int8),
            "validity_fn": None,
            "coverage_fn": None,
            "custom_viz_fn": None,
        }

    def fake_run_boosting_experiment(**kwargs):
        assert kwargs["config"]["require_exact_sampling"] is True
        output_dir = Path(kwargs["output_base_dir"]) / kwargs["run_name"]
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "config.json").write_text(json.dumps(kwargs["config"]))
        return {
            "final_stats": {"tvd": 0.9, "tvd_exact": 0.125},
            "ensemble": FakeEnsemble(),
            "n_models_accepted": 1,
            "weights": np.array([1.0]),
            "output_dir": str(output_dir),
        }

    monkeypatch.setattr("src.hpo.trial.build_dataset_bundle", fake_bundle)
    monkeypatch.setattr("src.hpo.trial.run_boosting_experiment", fake_run_boosting_experiment)
    monkeypatch.setattr("src.hpo.finalization.evaluate_best_model", lambda *a, **k: None)

    config = _config(tmp_path, objective_metric="tvd_exact")
    config["fixed_config"]["exact_sampling"] = True
    config["fixed_config"]["skip_sampling"] = True
    config["fixed_config"]["final_eval_sampling"] = True
    config["fixed_config"]["exact_metrics"] = {"enabled": False}
    config_path = tmp_path / "hpo.json"
    config_path.write_text(json.dumps(config))

    study = run_hpo(config_path)
    hpo_dir = next((tmp_path / "hpo").glob("objective_hpo_*"))
    summary = json.loads((hpo_dir / "study_summary.json").read_text())
    assert study.best_value == 0.125
    assert summary["objective_metric"] == "tvd_exact"
    assert summary["best_value"] == 0.125


def test_tvd_exact_requires_exact_and_final_sampling_flags():
    objective = resolve_objective_spec({"objective_metric": "tvd_exact"})
    with pytest.raises(ValueError, match="exact_sampling=true"):
        validate_objective_before_training(objective, {"exact_sampling": False})

    with pytest.raises(ValueError, match="requires final sampling"):
        validate_objective_before_training(
            objective,
            {"exact_sampling": True, "skip_sampling": True, "final_eval_sampling": False},
        )

    run_config = {
        "exact_sampling": True,
        "skip_sampling": True,
        "final_eval_sampling": True,
        "exact_metrics": {"enabled": False},
    }
    validate_objective_before_training(objective, run_config)
    assert run_config["exact_metrics"]["enabled"] is True
    assert run_config["require_exact_sampling"] is True
