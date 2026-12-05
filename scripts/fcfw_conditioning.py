"""Conditioning of the FCFW quadratic program for every saved retrain (24 studies x 5 seeds).

For each ensemble, draws fresh operator batches from P_sigma (as at the end of training), builds the
FCFW Gram matrix with and without the U-statistic diagonal correction, and records
  - the eigenvalues of the Gram matrix restricted to the zero-sum subspace of the simplex,
  - the spread of QP weights and exact TVD over random starting points,
  - the exact TVD of the weights obtained with the uncorrected diagonal.

    uv run python scripts/fcfw_conditioning.py
"""

import json
import sys
from pathlib import Path

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core import setup_iqp_circuit  # noqa: E402
from src.core.ensemble import BoostedEnsemble  # noqa: E402
from src.core.importance_sampling import populate_traces_for_is  # noqa: E402
from src.core.weighting import compute_optimal_weights_qp, fcfw_gram  # noqa: E402
from src.datasets import build_dataset_bundle  # noqa: E402
from src.run.final_evaluation import _data_traces  # noqa: E402

N_BATCHES = 3
N_STARTS = 20
OUT = ROOT / "results" / "diagnostics" / "fcfw_conditioning.json"


def zero_sum_eigs(K: np.ndarray) -> np.ndarray:
    M = len(K)
    basis = np.linalg.qr(np.eye(M) - 1.0 / M)[0][:, : M - 1]
    return np.linalg.eigvalsh(basis.T @ K @ basis)


def analyse_seed(study_dir: Path, seed_dir: Path, seed: int) -> dict:
    cfg = json.loads((seed_dir / "config.json").read_text())
    spec = json.loads((study_dir / "hpo_config.json").read_text())["dataset"]
    stored = json.loads((seed_dir / "final_stats.json").read_text())
    bundle = build_dataset_bundle(spec, cfg)
    evaluation = bundle.build_evaluation_policy(cfg["sigma"], cfg["shots"], exact_metrics=cfg)
    circuit = setup_iqp_circuit(bundle.n_qubits, **cfg["circuit_config"])[0]
    ens = BoostedEnsemble.load(str(seed_dir / "ensemble.npz"), circuit, n_samples=cfg["n_samples"])

    comp_probs = np.stack([evaluation.exact_model_probs(circuit, p, ens.wires) for p in ens.models])

    def tvd(w):
        return float(evaluation.evaluate_exact_probs(w @ comp_probs)["tvd_exact"])

    stored_fcfw = np.asarray(stored["ensemble_fcfw_weights"])
    out = {
        "stored_fcfw_tvd": stored["ensemble_fcfw_stats"]["tvd_exact"],
        "recomputed_stored_fcfw_tvd": tvd(stored_fcfw),
        "stored_ensemble_tvd": stored["final_stats"]["tvd_exact"],
        "batches": [],
    }
    rng = np.random.default_rng(seed)
    for b in range(N_BATCHES):
        populate_traces_for_is(ens, jax.random.PRNGKey(10_000 + 100 * seed + b), cfg)
        trs, corrs = ens.terms.trs, ens.terms.corrs
        trs_data = _data_traces(ens, bundle.x_train)
        eig_c = zero_sum_eigs(fcfw_gram(trs, trs_data, corrs, ens.n_samples)[0])
        eig_u = zero_sum_eigs(fcfw_gram(trs, trs_data, None, ens.n_samples)[0])
        w_uniform = compute_optimal_weights_qp(trs, trs_data, corrs, ens.n_samples)
        starts = [compute_optimal_weights_qp(trs, trs_data, corrs, ens.n_samples, w0=rng.dirichlet(np.ones(len(trs))))
                  for _ in range(N_STARTS)]
        w_unc = compute_optimal_weights_qp(trs, trs_data, None, ens.n_samples)
        start_tvds = [tvd(w) for w in starts]
        out["batches"].append({
            "eig_corrected": eig_c.tolist(),
            "eig_uncorrected": eig_u.tolist(),
            "weights_uniform_start": w_uniform.tolist(),
            "tvd_uniform_start": tvd(w_uniform),
            "max_weight_l1_across_starts": float(max(np.abs(w - w_uniform).sum() for w in starts)),
            "tvd_starts_min": min(start_tvds),
            "tvd_starts_max": max(start_tvds),
            "weights_uncorrected": w_unc.tolist(),
            "tvd_uncorrected": tvd(w_unc),
            "n_zero_weights": int((w_uniform < 1e-6).sum()),
        })
    return out


def main() -> None:
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for study_dir in sorted((ROOT / "results" / "hpo").iterdir()):
        for seed in range(5):
            key = f"{study_dir.name}/seed_{seed:03d}"
            if key in results:
                continue
            results[key] = analyse_seed(study_dir, study_dir / "best_retrains" / f"seed_{seed:03d}", seed)
            r = results[key]
            print(key, f"stored {r['stored_fcfw_tvd']:.4f} recomputed {r['recomputed_stored_fcfw_tvd']:.4f}",
                  " ".join(f"{x['tvd_uniform_start']:.4f}" for x in r["batches"]), flush=True)
            OUT.write_text(json.dumps(results, indent=1))
    summarise(results)


def summarise(results: dict) -> None:
    """Per-study table: worst relative eigenvalue (corrected / uncorrected diagonal), spread over starts and batches."""
    by_study: dict = {}
    for key, r in results.items():
        by_study.setdefault(key.split("/")[0], []).append(r)
    print(f"{'study':40s} {'min_eig_c':>10s} {'n_neg':>6s} {'min_eig_u':>10s} {'tvd_starts':>10s} "
          f"{'w_l1':>8s} {'tvd_batch':>9s} {'unc-cor':>8s} {'zeros':>6s}")
    for study, rs in sorted(by_study.items()):
        bs = [b for r in rs for b in r["batches"]]
        rel_c = [b["eig_corrected"][0] / b["eig_corrected"][-1] for b in bs]
        rel_u = [b["eig_uncorrected"][0] / b["eig_uncorrected"][-1] for b in bs]
        print(f"{study:40s} {min(rel_c):10.2e} {sum(x < 0 for x in rel_c):6d} {min(rel_u):10.2e} "
              f"{max(b['tvd_starts_max'] - b['tvd_starts_min'] for b in bs):10.2e} "
              f"{max(b['max_weight_l1_across_starts'] for b in bs):8.2e} "
              f"{max(np.ptp([b['tvd_uniform_start'] for b in r['batches']]) for r in rs):9.4f} "
              f"{np.mean([b['tvd_uncorrected'] - b['tvd_uniform_start'] for b in bs]):+8.4f} "
              f"{np.mean([b['n_zero_weights'] for b in bs]):6.1f}")


if __name__ == "__main__":
    main()
