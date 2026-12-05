"""How much of the residual after the first component is finite-sample noise?

For every saved retrain (24 studies x 5 seeds) computes, exactly over all 2^20 states,
  - MMD^2(q, p): squared MMD between a model q and the target p (the signal a later component could fit),
  - MMD^2_U(q, D): the unbiased training-data estimate the boosting objective works with,
  - the finite-sample noise of MMD^2_U(p, D) over fresh training sets of the same size,
for q = the first component, the sequentially weighted ensemble and the FCFW ensemble.

With the Gaussian kernel k(x, y) = exp(-d_H(x, y) / (2 sigma^2)) written as sum_a P_sigma(a) (-1)^{a.x} (-1)^{a.y},
MMD^2(q, p) = sum_a P_sigma(a) (q_hat(a) - p_hat(a))^2, where q_hat is the Walsh-Hadamard transform of q.
Results are averaged over the study's bandwidths, as in training.

    uv run python scripts/noise_floor.py
"""

import json
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core import setup_iqp_circuit  # noqa: E402
from src.core.ensemble import BoostedEnsemble  # noqa: E402
from src.core.importance_sampling import sigma_to_binomial_pmf  # noqa: E402
from src.datasets import build_dataset_bundle  # noqa: E402

N_RESAMPLES = 50
OUT = ROOT / "results" / "diagnostics" / "noise_floor.json"


def walsh_hadamard(p: np.ndarray, n: int) -> np.ndarray:
    """Return p_hat(a) = sum_x p(x) (-1)^{a.x} for index-encoded bitstrings."""
    h = p.astype(np.float64).reshape([2] * n)
    for axis in range(n):
        a, b = np.take(h, 0, axis=axis), np.take(h, 1, axis=axis)
        h = np.stack([a + b, a - b], axis=axis)
    return h.ravel()


def operator_weights(sigma: float, n: int) -> np.ndarray:
    weight = np.bitwise_count(np.arange(2**n, dtype=np.uint64)).astype(int)
    shell = sigma_to_binomial_pmf(sigma, n) / np.array([comb(n, k) for k in range(n + 1)])
    return shell[weight]


def check_kernel_identity(n: int = 8, sigma: float = 0.7) -> None:
    P = operator_weights(sigma, n)
    k_hat = walsh_hadamard(P, n)  # k(d) at x xor y = index
    d = np.bitwise_count(np.arange(2**n, dtype=np.uint64)).astype(float)
    assert np.allclose(k_hat, np.exp(-d / (2 * sigma**2)))


def histogram(x: np.ndarray) -> np.ndarray:
    idx = x.astype(np.int64) @ (1 << np.arange(x.shape[1], dtype=np.int64))
    return np.bincount(idx, minlength=2 ** x.shape[1]) / len(x)


def mmd2(P_list, a_hat, b_hat) -> float:
    return float(np.mean([P @ (a_hat - b_hat) ** 2 for P in P_list]))


def mmd2_u(P_list, q_hat, d_hat, N: int) -> float:
    """Unbiased in the data: drops the k(x_i, x_i) terms of the data self-term."""
    return float(np.mean([P @ q_hat**2 + (N * (P @ d_hat**2) - 1) / (N - 1) - 2 * P @ (q_hat * d_hat)
                          for P in P_list]))


def analyse_seed(study_dir: Path, seed_dir: Path, seed: int, P_cache: dict) -> dict:
    cfg = json.loads((seed_dir / "config.json").read_text())
    spec = json.loads((study_dir / "hpo_config.json").read_text())["dataset"]
    stored = json.loads((seed_dir / "final_stats.json").read_text())
    bundle = build_dataset_bundle(spec, cfg)
    n, N = bundle.n_qubits, len(bundle.x_train)
    sigmas = tuple(cfg["sigma"]) if isinstance(cfg["sigma"], list) else (cfg["sigma"],)
    if sigmas not in P_cache:
        P_cache[sigmas] = [operator_weights(s, n) for s in sigmas]
    P_list = P_cache[sigmas]

    circuit = setup_iqp_circuit(n, **cfg["circuit_config"])[0]
    ens = BoostedEnsemble.load(str(seed_dir / "ensemble.npz"), circuit, n_samples=cfg["n_samples"])
    evaluation = bundle.build_evaluation_policy(cfg["sigma"], cfg["shots"], exact_metrics=cfg)
    comp = np.stack([evaluation.exact_model_probs(circuit, m, ens.wires) for m in ens.models])
    models = {
        "component_0": comp[0],
        "ensemble": np.asarray(ens.weights) @ comp,
        "fcfw": np.asarray(stored["ensemble_fcfw_weights"]) @ comp,
    }
    p = bundle.exact_probs / bundle.exact_probs.sum()
    p_hat = walsh_hadamard(p, n)
    d_hat = walsh_hadamard(histogram(bundle.x_train), n)

    rng = np.random.default_rng(1000 + seed)
    floor = [mmd2_u(P_list, p_hat, walsh_hadamard(np.bincount(rng.choice(len(p), N, p=p), minlength=len(p)) / N, n), N)
             for _ in range(N_RESAMPLES)]
    out = {
        "target_vs_train_u": mmd2_u(P_list, p_hat, d_hat, N),
        "noise_sd": float(np.std(floor)),
        "noise_mean": float(np.mean(floor)),
    }
    for name, q in models.items():
        q_hat = walsh_hadamard(q / q.sum(), n)
        out[name] = {
            "mmd2_vs_target": mmd2(P_list, q_hat, p_hat),
            "mmd2_u_vs_train": mmd2_u(P_list, q_hat, d_hat, N),
            "tvd_exact": float(0.5 * np.abs(q / q.sum() - p).sum()),
        }
    return out


def main() -> None:
    check_kernel_identity()
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    P_cache: dict = {}
    for study_dir in sorted((ROOT / "results" / "hpo").iterdir()):
        for seed in range(5):
            key = f"{study_dir.name}/seed_{seed:03d}"
            if key in results:
                continue
            r = results[key] = analyse_seed(study_dir, study_dir / "best_retrains" / f"seed_{seed:03d}", seed, P_cache)
            c0 = r["component_0"]
            print(key, f"signal {c0['mmd2_vs_target']:.2e} noise_sd {r['noise_sd']:.2e} "
                  f"snr {c0['mmd2_vs_target'] / r['noise_sd']:.1f} tvd {c0['tvd_exact']:.3f}", flush=True)
            OUT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
