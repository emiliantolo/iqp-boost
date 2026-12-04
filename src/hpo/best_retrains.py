"""Best-config retraining for completed HPO studies."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np

from src.datasets import build_dataset_bundle
from src.hpo.trial_config import deep_merge
from src.run import run_boosting_experiment


@dataclass(frozen=True)
class BestRetrainSpec:
    dataset_spec: dict
    n_seeds: int = 5
    seed_start: int = 0
    baseline: str = "standalone"
    report_fcfw: bool = True
    skip_sampling: bool = True
    final_eval_sampling: bool = True
    config_overrides: dict[str, Any] | None = None


def json_default(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def resolve_best_retrain_spec(hpo_spec: dict) -> BestRetrainSpec | None:
    """Resolve Best retrain settings from a raw HPO spec."""
    retrain_spec = hpo_spec.get("best_retrains")
    if retrain_spec is None:
        return None
    return BestRetrainSpec(
        dataset_spec=hpo_spec["dataset"],
        n_seeds=int(retrain_spec.get("n_seeds", 5)),
        seed_start=int(retrain_spec.get("seed_start", 0)),
        baseline=retrain_spec.get("baseline", "standalone"),
        report_fcfw=bool(retrain_spec.get("report_fcfw", True)),
        skip_sampling=bool(retrain_spec.get("skip_sampling", True)),
        final_eval_sampling=bool(retrain_spec.get("final_eval_sampling", True)),
        config_overrides=copy.deepcopy(retrain_spec.get("config_overrides", {})),
    )


def _run_single_retrain(
    run_config: dict,
    seed_idx: int,
    seed: int,
    dataset_spec: dict,
    output_dir: str,
    hpo_dir: str,
    baseline: str,
    report_fcfw: bool,
    skip_sampling: bool,
    final_eval_sampling: bool,
) -> dict:
    """Run a single seed end-to-end, save the model, and return a JSON-serializable payload."""
    run_config["rng_seed"] = seed
    run_config["data_seed"] = seed
    run_config["baseline"] = baseline
    run_config["report_fcfw"] = report_fcfw
    run_config["skip_sampling"] = skip_sampling
    run_config["final_eval_sampling"] = final_eval_sampling

    bundle = build_dataset_bundle(
        dataset_spec=dataset_spec,
        config=run_config,
    )
    run_name = f"seed_{seed_idx:03d}"
    result = run_boosting_experiment(
        config=run_config,
        dataset=bundle,
        dataset_spec=dataset_spec,
        output_base_dir=output_dir,
        run_name=run_name,
        log_dir=hpo_dir,
        log_filename="best_retrains.log",
        append_log=True,
    )
    run_dir = Path(result["output_dir"])
    model_path = run_dir / "ensemble.npz"
    result["ensemble"].save(str(model_path))
    final_stats = result["final_stats"]
    fcfw_stats = result.get("ensemble_fcfw_stats")
    payload = {
        "seed_index": seed_idx,
        "seed": seed,
        "run_dir": str(run_dir),
        "model_path": str(model_path),
        "final_stats": final_stats,
        "baseline_stats": result.get("baseline_stats"),
        "ensemble_fcfw_stats": fcfw_stats,
        "n_models_accepted": int(result["n_models_accepted"]),
        "weights": np.asarray(result["weights"], dtype=np.float64).tolist(),
    }
    fcfw_weights = result.get("ensemble_fcfw_weights")
    if fcfw_weights is not None:
        payload["ensemble_fcfw_weights"] = np.asarray(fcfw_weights, dtype=np.float64).tolist()

    # Artifact paths for post-hoc analysis
    payload["artifacts"] = {
        "ensemble": str(model_path),
        "baseline_artifacts": str(run_dir / "baseline_artifacts.npz") if (run_dir / "baseline_artifacts.npz").exists() else None,
        "data_only_ensemble": str(run_dir / "data_only_ensemble.npz") if (run_dir / "data_only_ensemble.npz").exists() else None,
        "samples": str(run_dir / "samples.npz") if (run_dir / "samples.npz").exists() else None,
        "results_csv": str(run_dir / "results.csv") if (run_dir / "results.csv").exists() else None,
        "config": str(run_dir / "config.json") if (run_dir / "config.json").exists() else None,
    }

    (run_dir / "final_stats.json").write_text(
        json.dumps(payload, indent=2, default=json_default)
    )
    return payload


def run_best_retrains(
    spec: BestRetrainSpec,
    best_config_path: Path | None,
    hpo_dir: Path,
) -> dict | None:
    """Retrain the winning HPO config for multiple seeds and aggregate metrics."""
    if best_config_path is None or not best_config_path.exists():
        print("[Best retrains] best_config.json missing, skipping retrains")
        return None

    output_dir = hpo_dir / "best_retrains"
    output_dir.mkdir(parents=True, exist_ok=True)

    best_config = json.loads(best_config_path.read_text())
    per_seed = []
    for seed_idx in range(spec.n_seeds):
        seed = spec.seed_start + seed_idx
        run_config = deep_merge(best_config, spec.config_overrides or {})
        payload = _run_single_retrain(
            run_config,
            seed_idx,
            seed,
            spec.dataset_spec,
            str(output_dir),
            str(hpo_dir),
            spec.baseline,
            spec.report_fcfw,
            spec.skip_sampling,
            spec.final_eval_sampling,
        )
        per_seed.append(payload)

    summary = {
        "n_seeds": spec.n_seeds,
        "baseline": spec.baseline,
        "report_fcfw": spec.report_fcfw,
        "seeds": per_seed,
        "aggregates": _aggregate_seed_metrics(per_seed),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=json_default))
    return summary


def _aggregate_seed_metrics(per_seed: list[dict]) -> dict:
    groups = {
        "final_stats": [item.get("final_stats") for item in per_seed],
        "baseline_stats": [item.get("baseline_stats") for item in per_seed],
        "ensemble_fcfw_stats": [item.get("ensemble_fcfw_stats") for item in per_seed],
    }
    return {name: _aggregate_dicts(values) for name, values in groups.items()}


def _aggregate_dicts(values: list[dict | None]) -> dict:
    keys = set()
    for value in values:
        if isinstance(value, dict):
            keys.update(value.keys())

    aggregate = {}
    for key in sorted(keys):
        numeric = []
        for value in values:
            if not isinstance(value, dict):
                continue
            item = value.get(key)
            if isinstance(item, (int, float)) and math.isfinite(float(item)):
                numeric.append(float(item))
        if numeric:
            aggregate[key] = {
                "mean": float(mean(numeric)),
                "std": float(pstdev(numeric)) if len(numeric) > 1 else 0.0,
            }
    return aggregate
