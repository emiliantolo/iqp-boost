"""Baseline lifecycle for IQP boosting experiment runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import json

import iqpopt as iqp
import jax
import numpy as np
from iqpopt.gen_qml.iqp_methods import mmd_loss_iqp

from src.core import EvaluationPolicy, get_params_init
from src.io.reporting import report_baseline


@dataclass(frozen=True)
class BaselineContext:
    config: dict
    circuit: iqp.IqpSimulator
    x_train: np.ndarray
    key: jax.Array
    sigma: float | list
    n_ops: int
    n_samples: int
    wires: list | None
    monitor_interval: int | None
    turbo_opt: int | None
    evaluation: EvaluationPolicy


@dataclass
class BaselineResult:
    key: jax.Array
    standalone_stats: dict | None = None
    standalone_samples: np.ndarray | None = None
    standalone_params: object | None = None
    standalone_train_losses: object | None = None

    def reference_or_synthetic(self, m0_training_mmd: float) -> dict:
        if self.standalone_stats is not None:
            return self.standalone_stats
        return {"mmd": m0_training_mmd}


def run_baselines(context: BaselineContext) -> BaselineResult:
    """Train the standalone baseline when ``config['baseline'] == 'standalone'``."""
    baseline = context.config["baseline"]
    if baseline not in {"standalone", "none"}:
        raise ValueError("baseline must be 'standalone' or 'none'")
    if baseline == "none":
        print("Baselines enabled: ")
        return BaselineResult(key=context.key)

    print("Baselines enabled: standalone")
    key, standalone_samples, standalone_stats, standalone_params, standalone_train_losses = _run_standalone_baseline(
        context,
        context.key,
    )
    print("Baseline used as reference: Standalone")
    return BaselineResult(
        key=key,
        standalone_stats=standalone_stats,
        standalone_samples=standalone_samples,
        standalone_params=standalone_params,
        standalone_train_losses=standalone_train_losses,
    )


def _run_standalone_baseline(
    context: BaselineContext,
    key: jax.Array,
) -> tuple[jax.Array, np.ndarray, dict, object, object]:
    baseline_epochs = context.config["epochs_per_step"] * context.config["n_models"]

    print(f"\nTraining standalone baseline model ({baseline_epochs} epochs)...")
    key, trainer, params = train_standalone_model(context, key, baseline_epochs)

    train_losses = getattr(trainer, "losses", [])
    final_loss = float(train_losses[-1]) if len(train_losses) > 0 else float("nan")

    samples, stats = context.evaluation.sample_and_evaluate_circuit(
        context.circuit,
        params,
        wires=context.wires,
    )
    stats["training_loss"] = final_loss
    print()
    report_baseline(stats["mmd"], stats)
    print(f"  (Analytical baseline MMD from training: {final_loss:.6f})")
    return key, samples, stats, params, train_losses


def train_standalone_model(
    context: BaselineContext,
    key: jax.Array,
    epochs: int,
) -> tuple[jax.Array, object, object]:
    """Train a single standalone IQP model using iqpopt's MMD loss."""
    key, init_key = jax.random.split(key, 2)
    params_init = get_params_init(context.config.get("init_baseline", "random"), context.circuit, context.x_train, init_key)

    loss_kwargs = {
        "params": params_init,
        "iqp_circuit": context.circuit,
        "ground_truth": context.x_train,
        "sigma": context.sigma,
        "n_ops": context.n_ops,
        "n_samples": context.n_samples,
        "wires": context.wires,
        "max_batch_ops": context.config.get("max_batch_ops", None),
        "max_batch_samples": context.config.get("max_batch_samples", None),
    }

    trainer = iqp.Trainer("Adam", mmd_loss_iqp, stepsize=context.config["learning_rate"])
    trainer.train(
        n_iters=epochs,
        loss_kwargs=loss_kwargs,
        monitor_interval=context.monitor_interval,
        turbo=context.turbo_opt,
    )

    return key, trainer, trainer.final_params


def save_baseline_artifacts(result: BaselineResult, output_dir: Path) -> None:
    """Save baseline training curves and parameters for post-hoc analysis."""
    stl = result.standalone_train_losses
    artifacts = {
        "standalone_train_losses": np.array(stl if stl is not None else [], dtype=np.float64),
    }
    if result.standalone_params is not None:
        artifacts["standalone_params"] = np.array(result.standalone_params)
    if result.standalone_samples is not None:
        artifacts["standalone_samples"] = result.standalone_samples
    if result.standalone_stats is not None:
        artifacts["standalone_stats"] = json.dumps(result.standalone_stats)
    np.savez_compressed(output_dir / "baseline_artifacts.npz", **artifacts)
