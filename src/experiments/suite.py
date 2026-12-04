"""Config-driven CLI for running multiple IQP boosting experiments."""

from __future__ import annotations

import argparse
import copy
import json
import re
from datetime import datetime
from pathlib import Path

from src.datasets import build_dataset_bundle
from src.run import run_boosting_experiment


DEFAULT_RUN_CONFIG = {
    'train_samples': 1000,
    'data_seed': 42,
    'n_samples': 1000,
    'n_models': 8,
    'learning_rate': 0.01,
    'epochs_per_step': 200,
    'caching_level': 'none',
    'ensemble_samples_coeff': 1.0,
    'init_baseline': 'covariance',
    'init_later': 'random',
    'lambda_dual': 1.0,
    'lambda_schedule': None,
    'sigma_factor': [0.5],
    'n_ops': 1000,
    'weight_strategy': 'frank_wolfe',
    'alpha_n_grid': 11,
    'alpha_objective_weight': 0.5,
    'baseline': 'standalone',
    'shots': 1000,
    'final_eval_sampling': False,
    'dataset_metrics': True,
    'exact_metrics': {
        'enabled': False,
        'max_qubits': 20,
        'phases': {
            'baseline': True,
            'steps': False,
            'final': True,
            'per_model': True,
            'fcfw': True,
        },
    },
    'keep_models_for_diagnosis': False,
    'stop_on_reject': False,
    'save_circuit_artifacts': False,
    'rng_seed': 42,
    'circuit_config': {'topology': 'neighbour', 'distance': 2, 'max_weight': 2},
    'turbo': 10,
}


def _load_experiment_file(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    if path.suffix.lower() != '.json':
        raise ValueError("Unsupported config format. Use .json")
    return json.loads(path.read_text())


def _sanitize_name(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r'[^a-zA-Z0-9_.-]+', '_', value)
    value = value.strip('._-')
    return value or 'run'


def _deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _compute_suite_dir(config_path: Path, root_spec: dict) -> Path:
    output_spec = root_spec.get('output', {})
    base_dir = Path(output_spec.get('base_dir', 'out'))

    suite_name = output_spec.get('suite_name') or config_path.stem
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return base_dir / f"{_sanitize_name(suite_name)}_{timestamp}"


def run_suite(config_path: Path, dry_run: bool = False) -> None:
    root = _load_experiment_file(config_path)
    runs = root.get('runs', [])
    if not runs:
        raise ValueError("Config file must contain a non-empty 'runs' list.")

    suite_dir = _compute_suite_dir(config_path, root)

    print(f"Suite output directory: {suite_dir}")
    if dry_run:
        print("Dry run mode enabled; no experiments will be executed.")

    suite_dir.mkdir(parents=True, exist_ok=True)

    for idx, run_spec in enumerate(runs):
        run_name = _sanitize_name(str(run_spec.get('name', f'run_{idx:02d}')))
        run_cfg = _deep_merge(DEFAULT_RUN_CONFIG, run_spec.get('config', {}))
        dataset_spec = run_spec.get('dataset', {})
        bundle = build_dataset_bundle(dataset_spec=dataset_spec, config=run_cfg)

        print(f"\n[{idx + 1}/{len(runs)}] {run_name}: {bundle.dataset_name}")
        if dry_run:
            continue

        run_boosting_experiment(
            config=run_cfg,
            dataset=bundle,
            dataset_spec=dataset_spec,
            output_base_dir=str(suite_dir),
            run_name=run_name,
            log_dir=str(suite_dir),
            log_filename='suite.log',
            append_log=True,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one or more IQP boosting experiments from a JSON config file."
    )
    parser.add_argument(
        '--config',
        required=True,
        help='Path to experiment config (.json).',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate and print runs without executing training.',
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_suite(config_path=Path(args.config), dry_run=args.dry_run)


if __name__ == '__main__':
    main()
