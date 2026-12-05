"""Residual-objective ablation: retrain the selected configurations with a fixed lambda.

Each run (results/ablation/<study>/<variant>/seed_00k/) reuses a saved retrain config (results/hpo/<study>/best_retrains/seed_00k/config.json)
and changes only the lambda of the dual-MMD loss. The mixing weights alpha keep the study's
gamma/tau schedule, so the variants differ only in the objective each component is trained on.

    uv run python scripts/run_ablation.py --all-sparse --fp32    # all 16 heavy-hex and 2D-grid studies
    uv run python scripts/run_ablation.py                         # the two float64 studies
    uv run python scripts/run_ablation.py --one STUDY VARIANT SEED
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
RUNS = ROOT / "results" / "ablation"
STUDIES = ["hamming_balls_20q_k4_p008_grid_2d", "hopfield_20q_p1_b15_grid_2d"]
SPARSE_STUDIES = sorted(d.name for d in (ROOT / "results" / "hpo").iterdir() if not d.name.endswith("_local"))
SEEDS = range(5)
VARIANTS = {
    "lambda_scheduled": None,  # the study's own schedule, lambda_t = 1 - alpha_t
    "lambda_0": 0.0,           # each component fits the data on its own
    "lambda_1": 1.0,           # first-order Frank-Wolfe objective (no self-energy term)
}


def run_one(study: str, variant: str, seed: int, fp32: bool, runs: Path = RUNS) -> None:
    sys.path.insert(0, str(ROOT))
    from src.hpo.best_retrains import _run_single_retrain
    if fp32:  # iqpopt enables float64 on import; the published runs used it
        import jax
        jax.config.update("jax_enable_x64", False)

    study_dir = ROOT / "results" / "hpo" / study
    config = json.loads((study_dir / "best_retrains" / f"seed_{seed:03d}" / "config.json").read_text())
    dataset_spec = json.loads((study_dir / "hpo_config.json").read_text())["dataset"]
    config = copy.deepcopy(config)
    config["compute_snr"] = False
    if VARIANTS[variant] is not None:
        config["lambda_schedule"] = {**config["lambda_schedule"], "type": "constant", "value": VARIANTS[variant]}

    out = runs / study / variant
    out.mkdir(parents=True, exist_ok=True)
    _run_single_retrain(
        run_config=config, seed_idx=seed, seed=seed, dataset_spec=dataset_spec,
        output_dir=str(out), hpo_dir=str(out), baseline="none", report_fcfw=True,
        skip_sampling=config["skip_sampling"], final_eval_sampling=config["final_eval_sampling"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--one", nargs=3, metavar=("STUDY", "VARIANT", "SEED"))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--all-sparse", action="store_true", help="all 16 heavy-hex and grid 2D studies")
    parser.add_argument("--fp32", action="store_true", help="train in float32 instead of iqpopt's float64")
    parser.add_argument("--runs", type=Path, default=RUNS)
    args = parser.parse_args()

    if args.one:
        study, variant, seed = args.one
        run_one(study, variant, int(seed), args.fp32, args.runs)
        return

    env = {
        **os.environ,
        "XLA_FLAGS": f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={args.threads}",
        "OMP_NUM_THREADS": str(args.threads),
    }
    todo = [
        (s, v, seed) for s in (SPARSE_STUDIES if args.all_sparse else STUDIES) for seed in SEEDS for v in VARIANTS
        if not (args.runs / s / v / f"seed_{seed:03d}" / "final_stats.json").exists()
    ]

    def launch(job):
        study, variant, seed = job
        log = args.runs / study / variant / f"seed_{seed:03d}.out"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as fh:
            code = subprocess.call(
                [sys.executable, __file__, "--one", study, variant, str(seed), "--runs", str(args.runs)]
                + (["--fp32"] if args.fp32 else []),
                env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT,
            )
        print(f"{study} {variant} seed {seed}: exit {code}", flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(launch, todo))


if __name__ == "__main__":
    main()
