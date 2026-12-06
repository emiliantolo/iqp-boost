"""Gain of boosting over a single circuit as a function of the number of qubits.

Bernoulli mixture R=4, p=0.08 (the hardware target) at several sizes. Every size reuses the hyperparameters
selected at 20 qubits for the topology (results/hpo/hamming_balls_20q_k4_p008_<topology>/best_retrains/seed_00k/
config.json); only the circuit size, the grid shape and the exact-evaluation limits change. Each run trains the
compute-matched single circuit and the boosted ensemble and reports exact TVD for both and for FCFW.

    uv run python scripts/run_scaling.py --sizes 12 16 20 24 --fp32
    uv run python scripts/run_scaling.py --sizes 28 --jobs 3 --threads 8 --fp32   # about 70 min per run
    uv run python scripts/run_scaling.py --sizes 30 --jobs 1 --fp32               # about 2.9 h and 87 GB per run
    uv run python scripts/run_scaling.py --one grid_2d 24 0 --fp32
"""

import argparse
import copy
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "scaling"
TOPOLOGIES = ["grid_2d", "heavy_hex", "local"]
SEEDS = range(5)
GRID_SHAPES = {12: (4, 3), 16: (4, 4), 20: (5, 4), 24: (6, 4), 28: (7, 4), 30: (6, 5)}


def run_one(topology: str, n: int, seed: int, fp32: bool) -> None:
    sys.path.insert(0, str(ROOT))
    from src.hpo.best_retrains import _run_single_retrain
    if fp32:  # iqpopt enables float64 on import; the published runs used it
        import jax
        jax.config.update("jax_enable_x64", False)

    study_dir = ROOT / "results" / "hpo" / f"hamming_balls_20q_k4_p008_{topology}"
    config = copy.deepcopy(json.loads((study_dir / "best_retrains" / f"seed_{seed:03d}" / "config.json").read_text()))
    dataset_spec = json.loads((study_dir / "hpo_config.json").read_text())["dataset"]
    dataset_spec["params"] = {**dataset_spec["params"], "n_qubits": n, "max_exact_states": 2**n}
    if topology == "grid_2d":
        config["circuit_config"]["height"], config["circuit_config"]["width"] = GRID_SHAPES[n]
    config["compute_snr"] = False
    config["exact_metrics"]["max_qubits"] = n
    config["exact_metrics"]["phases"]["per_model"] = False

    out = RUNS / topology / f"n{n:02d}"
    out.mkdir(parents=True, exist_ok=True)
    _run_single_retrain(
        run_config=config, seed_idx=seed, seed=seed, dataset_spec=dataset_spec,
        output_dir=str(out), hpo_dir=str(out), baseline="standalone", report_fcfw=True,
        skip_sampling=config["skip_sampling"], final_eval_sampling=config["final_eval_sampling"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--one", nargs=3, metavar=("TOPOLOGY", "N", "SEED"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[12, 16, 20, 24])
    parser.add_argument("--topologies", nargs="+", default=TOPOLOGIES, choices=TOPOLOGIES)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--fp32", action="store_true", help="train in float32 instead of iqpopt's float64")
    args = parser.parse_args()

    if args.one:
        topology, n, seed = args.one
        run_one(topology, int(n), int(seed), args.fp32)
        return

    env = {
        **os.environ,
        "XLA_FLAGS": f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={args.threads}",
        "OMP_NUM_THREADS": str(args.threads),
    }
    todo = [
        (t, n, s) for n in args.sizes for t in args.topologies for s in SEEDS
        if not (RUNS / t / f"n{n:02d}" / f"seed_{s:03d}" / "final_stats.json").exists()
    ]

    def launch(job):
        topology, n, seed = job
        log = RUNS / topology / f"n{n:02d}" / f"seed_{seed:03d}.out"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as fh:
            code = subprocess.call(
                [sys.executable, __file__, "--one", topology, str(n), str(seed)] + (["--fp32"] if args.fp32 else []),
                env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT,
            )
        print(f"{topology} n={n} seed {seed}: exit {code}", flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(launch, todo))


if __name__ == "__main__":
    main()
