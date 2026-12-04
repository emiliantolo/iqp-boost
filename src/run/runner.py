"""Common runner for ensemble boosting experiments."""

from src.core import BoostedEnsemble, setup_iqp_circuit
from src.circuit_artifacts import save_circuit_artifact
from src.io.reporting import OutputManager, report_config, report_circuit, report_kernel
from src.datasets import DatasetBundle
from src.run.baseline import BaselineContext, run_baselines, save_baseline_artifacts
from src.run.boosting_step import (
    BoostingStepContext,
    initialize_boosting_ensemble,
    run_boosting_step,
)
from src.run.final_evaluation import FinalEvaluationContext, run_final_evaluation
import jax
import numpy as np


def run_boosting_experiment(
    config: dict,
    dataset: DatasetBundle,
    dataset_spec: dict | None,
    output_base_dir: str = 'out',
    run_name: str | None = None,
    log_dir: str | None = None,
    log_filename: str = 'log.txt',
    append_log: bool = False,
    save_detailed_artifacts: bool = True,
):
    """Run a complete ensemble boosting experiment."""
    np.random.seed(config['rng_seed'])
    x_train = dataset.x_train

    output = OutputManager(
        base_dir=output_base_dir,
        run_name=run_name,
        log_dir=log_dir,
        log_filename=log_filename,
        append_log=append_log,
    )

    with output:
        report_config(config, dataset.dataset_name)
        output.save_config(config)

        n_qubits = dataset.n_qubits

        # Circuit setup
        circuit_config = config['circuit_config']
        circuit, gates, gate_desc, wires = setup_iqp_circuit(n_qubits, **circuit_config)
        report_circuit(gate_desc)

        sigma = config['sigma']

        n_ops = config.get('n_ops', 1000)
        n_samples = int(config.get('n_samples', 1000))
        shots = int(config.get('shots', 1000))

        report_kernel(sigma, n_ops, n_qubits)

        key = jax.random.PRNGKey(config['rng_seed'])
        rng_seed = int(config['rng_seed'])

        monitor_interval = 10
        turbo_opt = config.get('turbo', None)
        evaluation = dataset.build_evaluation_policy(
            sigma=sigma,
            shots=shots,
            skip_sampling=config.get('skip_sampling', False),
            final_eval_sampling=bool(config.get('final_eval_sampling', False)),
            exact_metrics=config,
        )

        min_alpha_accept = float(config.get('min_alpha_accept', 1e-10))

        baseline_result = run_baselines(
            BaselineContext(
                config=config,
                circuit=circuit,
                x_train=x_train,
                key=key,
                sigma=sigma,
                n_ops=n_ops,
                n_samples=n_samples,
                wires=wires,
                monitor_interval=monitor_interval,
                turbo_opt=turbo_opt,
                evaluation=evaluation,
            )
        )
        if save_detailed_artifacts:
            save_baseline_artifacts(baseline_result, output.run_dir)
        key = baseline_result.key

        # 3. Initialize Ensemble
        ensemble = BoostedEnsemble(circuit, n_models=config['n_models'],
            sigma=sigma, n_ops=n_ops, n_samples=n_samples,
            lambda_dual=config.get('lambda_dual', 1.0), wires=wires,
            max_batch_ops=config.get('max_batch_ops', None),
            max_batch_samples=config.get('max_batch_samples', None)
        )

        # 4. Train Ensemble Model 0
        print(f"\nTraining ensemble Model 0 ({config['epochs_per_step']} epochs)...")
        initial = initialize_boosting_ensemble(
            ensemble=ensemble,
            x_train=x_train,
            key=key,
            config=config,
            monitor_interval=monitor_interval,
            turbo_opt=turbo_opt,
            evaluation=evaluation,
        )
        key = initial.key
        prev_training_mmd = initial.training_mmd
        m0_training_mmd = initial.training_mmd
        ensemble_metrics_history = initial.metrics_history

        # 5. Boosting Loop (Model 1, 2, ...)
        for step in range(1, config['n_models']):
            print(f"\n[Step {step}] Training Model {step}...")
            step_result = run_boosting_step(
                BoostingStepContext(
                    config=config,
                    ensemble=ensemble,
                    x_train=x_train,
                    key=key,
                    evaluation=evaluation,
                    metrics_history=ensemble_metrics_history,
                    step=step,
                    monitor_interval=monitor_interval,
                    turbo_opt=turbo_opt,
                    min_alpha_accept=min_alpha_accept,
                    previous_training_mmd=prev_training_mmd,
                    compute_snr=config.get('compute_snr', True),
                )
            )
            key = step_result.key
            prev_training_mmd = step_result.training_mmd

        reference_stats = baseline_result.reference_or_synthetic(m0_training_mmd)

        final_evaluation = run_final_evaluation(
            FinalEvaluationContext(
                config=config,
                dataset=dataset,
                output=output,
                ensemble=ensemble,
                standalone_stats=baseline_result.standalone_stats,
                ensemble_metrics_history=ensemble_metrics_history,
                evaluation=evaluation,
                shots=shots,
                rng_seed=rng_seed,
                reference_stats=reference_stats,
            ),
            save_detailed_artifacts=save_detailed_artifacts,
        )

        # Save circuit artifact for backend execution if requested
        if config.get('save_circuit_artifacts', False):
            print("\n[ARTIFACTS] Saving circuit artifact for backend execution...")
            try:
                artifact_path = save_circuit_artifact(
                    path=output.get_path('circuit_artifact.json'),
                    dataset_name=dataset.dataset_name,
                    run_name=run_name,
                    config=config,
                    dataset_spec=dataset_spec,
                    x_train=x_train,
                    sigma=sigma,
                    circuit=circuit,
                    circuit_config=circuit_config,
                    n_visible_qubits=n_qubits,
                    wires=wires,
                    ensemble=ensemble,
                    ensemble_metrics_history=ensemble_metrics_history,
                    ensemble_fcfw_weights=final_evaluation.ensemble_fcfw_weights,
                    standalone_params=baseline_result.standalone_params,
                )
                print(f"[ARTIFACTS] Circuit artifact saved to: {artifact_path}")
            except Exception as e:
                print(f"[ARTIFACTS] Failed to save circuit artifact: {e}")

        # Save final evaluation samples when available
        if save_detailed_artifacts and final_evaluation.final_ensemble_samples is not None:
            samples_path = output.get_path('samples.npz')
            kwargs = {
                'final_ensemble_samples': final_evaluation.final_ensemble_samples,
            }
            if final_evaluation.per_model_samples:
                for i, samples in enumerate(final_evaluation.per_model_samples):
                    kwargs[f'per_model_samples_{i}'] = samples
            np.savez_compressed(samples_path, **kwargs)
            print(f"  Saved samples to {samples_path}")

        return {
            'final_stats': final_evaluation.final_stats,
            'ensemble': ensemble,
            'baseline_stats': baseline_result.standalone_stats,
            'ensemble_fcfw_stats': final_evaluation.ensemble_fcfw_stats,
            'ensemble_fcfw_weights': final_evaluation.ensemble_fcfw_weights,
            'output_dir': str(output.run_dir),
            'weights': np.asarray(ensemble.weights, dtype=np.float64),
            'n_models_accepted': len(ensemble.models),
        }
