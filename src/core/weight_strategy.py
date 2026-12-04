"""Weight strategy selection and mutation for boosted ensembles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core.ensemble import BoostedEnsemble
from src.core.weighting import compute_optimal_weights_qp


@dataclass
class WeightStrategyContext:
    ensemble: BoostedEnsemble
    strategy: str
    trs_data: list[np.ndarray] | None = None


@dataclass
class WeightStrategyResult:
    strategy: str
    alpha: float
    weights: np.ndarray


def apply_weight_strategy(context: WeightStrategyContext) -> WeightStrategyResult:
    strategy = context.strategy

    if strategy == 'frank_wolfe':
        return _greedy_result(context, strategy)
    if strategy == 'fully_corrective':
        return _fully_corrective(context)

    raise ValueError(f"Unknown weight_strategy: {strategy}")


def _greedy_result(context: WeightStrategyContext, strategy: str) -> WeightStrategyResult:
    alpha = _current_alpha(context.ensemble)
    print(f"  Weighting: {strategy} alpha = {alpha:.4f}")
    return _result(context, alpha=alpha)


def _fully_corrective(context: WeightStrategyContext) -> WeightStrategyResult:
    weights = compute_optimal_weights_qp(
        all_trs=context.ensemble.terms.trs,
        trs_data=context.trs_data,
        all_corrs=context.ensemble.terms.corrs,
        n_samples=context.ensemble.n_samples,
    )
    context.ensemble.weights = np.asarray(weights, dtype=float).tolist()
    context.ensemble.normalize_weights()
    weights_text = ', '.join(f'{w:.4f}' for w in context.ensemble.weights)
    print(f"  Weighting: fully corrective QP weights = [{weights_text}]")
    return _result(context, alpha=_current_alpha(context.ensemble))


def _current_alpha(ensemble: BoostedEnsemble) -> float:
    if not ensemble.weights:
        return float('nan')
    return float(ensemble.weights[-1])


def _result(context: WeightStrategyContext, *, alpha: float) -> WeightStrategyResult:
    return WeightStrategyResult(
        strategy=context.strategy,
        alpha=float(alpha),
        weights=np.asarray(context.ensemble.weights, dtype=np.float64),
    )
