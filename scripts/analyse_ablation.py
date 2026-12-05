"""Summarise the residual-objective ablation from the saved runs.

Exact TVD of the FCFW and sequentially weighted ensembles per variant and seed, paired differences
against lambda_scheduled, per-step exact TVD, FCFW weights and, for the Bernoulli mixture, the exact
mean distance to the nearest centre and the smallest and largest centre fractions.

    uv run python scripts/analyse_ablation.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_ablation import RUNS, SEEDS, SPARSE_STUDIES, VARIANTS  # noqa: E402
from src.core import setup_iqp_circuit  # noqa: E402
from src.core.ensemble import BoostedEnsemble  # noqa: E402
from src.datasets import build_dataset_bundle  # noqa: E402


def mode_metrics(q: np.ndarray, dists: np.ndarray) -> dict:
    nearest = dists.argmin(axis=1)  # ties go to the lowest centre index, as in scripts/compute_distance_metrics.py
    fracs = np.bincount(nearest, weights=q, minlength=dists.shape[1])
    return {"mean_dh": float(q @ dists.min(axis=1)), "f_min": float(fracs.min()), "f_max": float(fracs.max())}


def analyse_run(study: str, run_dir: Path, published_dir: Path) -> dict:
    cfg = json.loads((run_dir / "config.json").read_text())
    stats = json.loads((run_dir / "final_stats.json").read_text())
    spec = json.loads((ROOT / "results" / "hpo" / study / "hpo_config.json").read_text())["dataset"]
    bundle = build_dataset_bundle(spec, cfg)
    p = bundle.exact_probs / bundle.exact_probs.sum()
    evaluation = bundle.build_evaluation_policy(cfg["sigma"], cfg["shots"], exact_metrics=cfg)
    circuit = setup_iqp_circuit(bundle.n_qubits, **cfg["circuit_config"])[0]
    ens = BoostedEnsemble.load(str(run_dir / "ensemble.npz"), circuit, n_samples=cfg["n_samples"])
    comp = np.stack([evaluation.exact_model_probs(circuit, m, ens.wires) for m in ens.models])
    w_seq = np.asarray(ens.weights)
    w_fcfw = np.asarray(stats["ensemble_fcfw_weights"])

    def tvd(q):
        return float(0.5 * np.abs(q - p).sum())

    out = {
        "fcfw_tvd": stats["ensemble_fcfw_stats"]["tvd_exact"],
        "ensemble_tvd": stats["final_stats"]["tvd_exact"],
        "fcfw_weights": w_fcfw.tolist(),
        "step_tvd": [tvd(w_seq[: t + 1] @ comp[: t + 1] / w_seq[: t + 1].sum()) for t in range(len(comp))],
    }
    published = json.loads((published_dir / "final_stats.json").read_text())
    out["published"] = {
        "fcfw_tvd": published["ensemble_fcfw_stats"]["tvd_exact"],
        "ensemble_tvd": published["final_stats"]["tvd_exact"],
        "baseline_tvd": published["baseline_stats"]["tvd_exact"],
    }
    if spec["name"] == "hamming_balls":
        prm = spec["params"]
        centres = np.random.default_rng(prm["pattern_seed"]).integers(0, 2, size=(prm["K"], prm["n_qubits"]), dtype=np.int8)
        n = prm["n_qubits"]
        bits = ((np.arange(2**n, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(np.int8)
        dists = np.stack([(bits != c).sum(axis=1) for c in centres], axis=1)
        out["modes"] = {"target": mode_metrics(p, dists), "fcfw": mode_metrics(w_fcfw @ comp, dists),
                        "ensemble": mode_metrics(w_seq @ comp / w_seq.sum(), dists)}
    return out


def main() -> None:
    complete = [s for s in SPARSE_STUDIES
                if all((RUNS / s / v / f"seed_{k:03d}" / "final_stats.json").exists() for v in VARIANTS for k in SEEDS)]
    results = {}
    for study in complete:
        for variant in VARIANTS:
            for seed in SEEDS:
                run_dir = RUNS / study / variant / f"seed_{seed:03d}"
                published_dir = ROOT / "results" / "hpo" / study / "best_retrains" / f"seed_{seed:03d}"
                results[f"{study}/{variant}/seed_{seed:03d}"] = analyse_run(study, run_dir, published_dir)
    (RUNS / "summary.json").write_text(json.dumps(results, indent=1))
    (RUNS / "table_rows.tex").write_text(latex_table(results, complete))

    for study in complete:
        print(f"\n## {study}")
        get = {v: [results[f"{study}/{v}/seed_{s:03d}"] for s in SEEDS] for v in VARIANTS}
        pub = [r["published"] for r in get["lambda_scheduled"]]
        print(f"published  fcfw {np.mean([r['fcfw_tvd'] for r in pub]):.4f}  "
              f"ensemble {np.mean([r['ensemble_tvd'] for r in pub]):.4f}  baseline {np.mean([r['baseline_tvd'] for r in pub]):.4f}")
        for v, rs in get.items():
            f, e = np.array([r["fcfw_tvd"] for r in rs]), np.array([r["ensemble_tvd"] for r in rs])
            line = f"{v:17s} fcfw {f.mean():.4f} ± {f.std(ddof=1):.4f}  ensemble {e.mean():.4f} ± {e.std(ddof=1):.4f}"
            if "modes" in rs[0]:
                m = [r["modes"]["fcfw"] for r in rs]
                line += "  fcfw modes " + " ".join(f"{k} {np.mean([x[k] for x in m]):.3f}" for k in ("mean_dh", "f_min", "f_max"))
            print(line)
        ours = np.array([r["fcfw_tvd"] for r in get["lambda_scheduled"]])
        ours_e = np.array([r["ensemble_tvd"] for r in get["lambda_scheduled"]])
        for v in ("lambda_0", "lambda_1"):
            d = ours - np.array([r["fcfw_tvd"] for r in get[v]])
            de = ours_e - np.array([r["ensemble_tvd"] for r in get[v]])
            print(f"scheduled - {v}: fcfw diff {d.mean():+.4f} ± {d.std(ddof=1):.4f} (wins {int((d < 0).sum())}/5), "
                  f"ensemble diff {de.mean():+.4f} ± {de.std(ddof=1):.4f} (wins {int((de < 0).sum())}/5)")
        print("mean step TVD:", {v: [round(float(np.mean([r['step_tvd'][t] for r in rs])), 4) for t in range(10)]
                                 for v, rs in get.items()})


def latex_table(results: dict, studies: list[str]) -> str:
    """One row per study: exact TVD of the FCFW ensemble (mean ± sd over seeds) per variant."""
    rows = []
    for study in studies:
        target = "Bernoulli" if study.startswith("hamming") else "Hopfield"
        parts = study.split("_")
        topology = "heavy-hex" if study.endswith("heavy_hex") else "2D grid"
        if target == "Bernoulli":
            setting = f"$R={int(parts[3][1:])}$, $p=0.{parts[4][2:]}$"
        else:
            setting = f"$P={parts[2][1:]}$, $\\beta={int(parts[3][1:]) / 10:.1f}$"
        cells = []
        means = {}
        for v in VARIANTS:
            f = np.array([results[f"{study}/{v}/seed_{s:03d}"]["fcfw_tvd"] for s in SEEDS])
            means[v] = f.mean()
            cells.append((v, f"{f.mean():.3f} $\\pm$ {f.std(ddof=1):.3f}"))
        best = min(means, key=means.get)
        wins = sum(
            all(results[f"{study}/lambda_scheduled/seed_{s:03d}"]["fcfw_tvd"] < results[f"{study}/{v}/seed_{s:03d}"]["fcfw_tvd"]
                for v in ("lambda_0", "lambda_1"))
            for s in SEEDS)
        text = " & ".join(f"\\textbf{{{c}}}" if v == best else c for v, c in cells)
        rows.append(f"{target} & {setting} & {topology} & {text} & {wins}/5 \\\\")
    return "\n".join(rows)


if __name__ == "__main__":
    main()
