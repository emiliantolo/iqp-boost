"""Mixture weighting optimization helpers for boosted ensembles."""

import numpy as np


def fcfw_gram(
    all_trs: list,
    trs_data: list[np.ndarray],
    all_corrs: list = None,
    n_samples: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the component Gram matrix K_mm and data vector k_md of the FCFW QP.

    With all_corrs, the diagonal is the U-statistic estimate of each component's self-term.
    """
    M = len(all_trs)
    n_sigmas = len(trs_data)

    K_mm = np.zeros((M, M))
    k_md = np.zeros(M)

    for s_idx in range(n_sigmas):
        t_data = np.asarray(trs_data[s_idx])
        t_models = [np.asarray(all_trs[m][s_idx]) for m in range(M)]

        for i in range(M):
            k_md[i] += np.mean(t_models[i] * t_data)

            for j in range(i, M):
                if i == j:
                    if all_corrs is not None:
                        cov_i = np.mean(np.asarray(all_corrs[i][s_idx]))
                        s_ii = (np.mean(t_models[i]**2) - cov_i) * n_samples / (n_samples - 1)
                    else:
                        s_ii = np.mean(t_models[i]**2)
                    K_mm[i, i] += s_ii
                else:
                    c_ij = np.mean(t_models[i] * t_models[j])
                    K_mm[i, j] += c_ij
                    K_mm[j, i] += c_ij

    return K_mm / n_sigmas, k_md / n_sigmas


def compute_optimal_weights_qp(
    all_trs: list,
    trs_data: list[np.ndarray],
    all_corrs: list = None,
    n_samples: int = 1000,
    w0: np.ndarray | None = None,
) -> np.ndarray:
    """Fully corrective weight optimization via QP, started from w0 (default uniform)."""
    from scipy.optimize import minimize

    M = len(all_trs)
    if M == 0:
        return np.array([])
    if M == 1:
        return np.array([1.0])

    K_mm, k_md = fcfw_gram(all_trs, trs_data, all_corrs, n_samples)

    def objective(w):
        return w @ K_mm @ w - 2.0 * w @ k_md

    def gradient(w):
        return 2.0 * K_mm @ w - 2.0 * k_md

    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0, 'jac': lambda w: np.ones(M)}
    bounds = [(0.0, 1.0)] * M
    if w0 is None:
        w0 = np.ones(M) / M

    result = minimize(
        objective,
        w0,
        jac=gradient,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'ftol': 1e-12, 'maxiter': 500},
    )

    if not result.success:
        print(f"  [Warning] QP optimization did not converge: {result.message}")

    w_opt = np.maximum(result.x, 0.0)
    w_opt /= w_opt.sum()
    return w_opt
