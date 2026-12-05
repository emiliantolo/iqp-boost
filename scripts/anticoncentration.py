"""Are the trained circuits anticoncentrated?

Sampling-hardness arguments for IQP circuits rely on anticoncentration: the collision probability
Z = 2^n sum_x p(x)^2 stays O(1) (Z = 1 for the uniform distribution, about 2 for Porter-Thomas).
For every saved retrain (24 studies x 5 seeds) this computes Z exactly over all 2^20 states for each
of the 10 components, the sequentially weighted ensemble, the FCFW ensemble and the target.

    uv run python scripts/anticoncentration.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core import setup_iqp_circuit  # noqa: E402
from src.core.ensemble import BoostedEnsemble  # noqa: E402
from src.datasets import build_dataset_bundle  # noqa: E402

OUT = ROOT / "results" / "diagnostics" / "anticoncentration.json"


def collision(p: np.ndarray) -> float:
    p = p / p.sum()
    return float(len(p) * p @ p)


def main() -> None:
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for study_dir in sorted((ROOT / "results" / "hpo").iterdir()):
        for seed in range(5):
            key = f"{study_dir.name}/seed_{seed:03d}"
            if key in results:
                continue
            seed_dir = study_dir / "best_retrains" / f"seed_{seed:03d}"
            cfg = json.loads((seed_dir / "config.json").read_text())
            spec = json.loads((study_dir / "hpo_config.json").read_text())["dataset"]
            stored = json.loads((seed_dir / "final_stats.json").read_text())
            bundle = build_dataset_bundle(spec, cfg)
            evaluation = bundle.build_evaluation_policy(cfg["sigma"], cfg["shots"], exact_metrics=cfg)
            circuit = setup_iqp_circuit(bundle.n_qubits, **cfg["circuit_config"])[0]
            ens = BoostedEnsemble.load(str(seed_dir / "ensemble.npz"), circuit, n_samples=cfg["n_samples"])
            comp = np.stack([evaluation.exact_model_probs(circuit, m, ens.wires) for m in ens.models])
            results[key] = {
                "components": [collision(c) for c in comp],
                "ensemble": collision(np.asarray(ens.weights) @ comp),
                "fcfw": collision(np.asarray(stored["ensemble_fcfw_weights"]) @ comp),
                "target": collision(bundle.exact_probs),
            }
            r = results[key]
            print(key, f"target {r['target']:.3g} components {min(r['components']):.3g}-{max(r['components']):.3g} "
                  f"fcfw {r['fcfw']:.3g}", flush=True)
            OUT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
