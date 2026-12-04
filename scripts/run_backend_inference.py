"""Load circuit artifacts and execute on quantum backends.

Backends:
  - simulator: native IqpSimulator (reference, no transpilation)
  - qiskit-simulator: Qiskit circuit -> transpile (grid coupling map) -> AerSimulator
  - qiskit-iqm:   Qiskit circuit -> transpile (real IQM backend) -> IQM QPU
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json
import logging
import re
from datetime import datetime

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from src.circuit_artifacts import (
    execute_circuit_native,
    restore_circuit_artifact,
)


# ---------------------------------------------------------------------------
#  Qiskit circuit construction
# ---------------------------------------------------------------------------

def _build_qiskit_circuit(n_qubits: int, gates: list, params: np.ndarray,
                          wires=None):
    """Build a Qiskit QuantumCircuit from an artifact gate list.

    Circuit structure:  H^{@n} -> prod_j MultiRZ(2*theta_j, G_j) -> H^{@n} -> measure.
    MultiRZ on 1 qubit = RZ; MultiRZ on 2 qubits = RZZ.
    """
    from qiskit import QuantumCircuit

    read_wires = wires if wires is not None else list(range(n_qubits))
    qc = QuantumCircuit(n_qubits, len(read_wires))

    for q in range(n_qubits):
        qc.h(q)

    for theta, gate_entries in zip(params, gates):
        for gen in gate_entries:
            qubits = [int(q) for q in gen]
            angle = 2.0 * float(theta)
            if len(qubits) == 1:
                qc.rz(angle, qubits[0])
            elif len(qubits) == 2:
                qc.rzz(angle, qubits[0], qubits[1])
            else:
                raise NotImplementedError(
                    f"{len(qubits)}-qubit MultiRZ not supported")

    for q in range(n_qubits):
        qc.h(q)

    qc.measure(read_wires, range(len(read_wires)))
    return qc


# ---------------------------------------------------------------------------
#  Coupling map helpers
# ---------------------------------------------------------------------------

def _make_grid_coupling_map(height: int, width: int) -> list:
    """Generate nearest-neighbour coupling map for a height x width grid."""
    coupling = []
    for r in range(height):
        for c in range(width):
            idx = r * width + c
            if c + 1 < width:
                coupling.append([idx, idx + 1])
            if r + 1 < height:
                coupling.append([idx, idx + width])
    return coupling


# ---------------------------------------------------------------------------
#  Counts-to-samples conversion
# ---------------------------------------------------------------------------

def _counts_to_samples(counts: dict, n_qubits: int, shots: int,
                        seed: int = None) -> np.ndarray:
    """Convert Qiskit counts dict to sample array (shots, n_qubits)."""
    rng = np.random.default_rng(seed)
    sample_list = []
    for bits_str, count in counts.items():
        # Qiskit convention: leftmost = highest qubit index
        bits = np.array([int(b) for b in reversed(bits_str)], dtype=np.int8)
        sample_list.append(np.tile(bits, (count, 1)))
    samples = np.vstack(sample_list) if sample_list else np.empty((0, n_qubits), dtype=np.int8)
    if len(samples) > shots:
        idx = rng.choice(len(samples), size=shots, replace=False)
        samples = samples[idx]
    elif len(samples) < shots and len(samples) > 0:
        extra = rng.integers(0, 2, size=(shots - len(samples), n_qubits), dtype=np.int8)
        samples = np.vstack([samples, extra])
    return np.asarray(samples, dtype=np.int8)


# ---------------------------------------------------------------------------
#  Transpilation helpers
# ---------------------------------------------------------------------------

def _transpile_circuit(qc, iqm_backend=None, coupling_map=None):
    """Transpile a single Qiskit circuit for the target backend."""
    from qiskit import transpile
    if iqm_backend is not None:
        return transpile(qc, backend=iqm_backend, optimization_level=1)
    if coupling_map is not None:
        return transpile(qc, coupling_map=coupling_map,
                         basis_gates=['rx', 'ry', 'rz', 'cz'],
                         optimization_level=1)
    return transpile(qc, basis_gates=['rx', 'ry', 'rz', 'cz'],
                     optimization_level=1)


def _run_qiskit_circuits(transpiled_circuits: list, iqm_backend=None,
                         shots: int = 1024) -> list:
    """Run one or more transpiled circuits in a single batch and return
    per-circuit results (list of Result objects)."""
    from qiskit_aer import AerSimulator

    if iqm_backend is not None:
        job = iqm_backend.run(transpiled_circuits, shots=shots)
    else:
        job = AerSimulator().run(transpiled_circuits, shots=shots)
    return job.result()


def _print_transpilation_report(original_qc, transpiled_qc):
    """Print a detailed comparison of the circuit before and after transpilation."""

    def _gate_counts(qc):
        counts = {}
        for instr in qc.data:
            name = instr.operation.name
            counts[name] = counts.get(name, 0) + 1
        return counts

    orig_counts = _gate_counts(original_qc)
    transp_counts = _gate_counts(transpiled_qc)

    print()
    print("=" * 64)
    print("  TRANSPILATION REPORT")
    print("=" * 64)
    print(f"  Qubits:              {original_qc.num_qubits}")
    print(f"  Original depth:      {original_qc.depth()}")
    print(f"  Transpiled depth:    {transpiled_qc.depth()}")
    print()
    print(f"  {'Gate':<20} {'Original':>10} {'Transpiled':>10}")
    print(f"  {'-'*20} {'-'*10} {'-'*10}")
    all_gates = sorted(set(list(orig_counts) + list(transp_counts)))
    for name in all_gates:
        o = orig_counts.get(name, 0)
        t = transp_counts.get(name, 0)
        print(f"  {name:<20} {o:>10} {t:>10}")
    print()
    print("  --- Transpiled circuit ---")
    print(transpiled_qc.draw(output='text', idle_wires=False, fold=120))
    print("=" * 64)
    print()


# ---------------------------------------------------------------------------
#  Sampling (single-circuit, used by native backend and standalone mode)
# ---------------------------------------------------------------------------

def sample_circuit(circuit_obj, params: np.ndarray, n_qubits: int,
                   shots: int = None, wires=None, dry_run: bool = False,
                   backend: str = "simulator", gates: list = None,
                   transpile_only: bool = False, iqm_backend=None,
                   coupling_map=None):
    """Sample from the circuit with given parameters.

    Routes to the appropriate execution path based on *backend*.
    Returns a numpy array of shape (shots, n_qubits) or None when
    *transpile_only* is True.
    """
    if dry_run:
        logger.info("[DRY RUN] Would execute circuit with %d qubits, %d shots",
                     n_qubits, shots or 1024)
        return np.random.randint(0, 2, size=(shots or 1024, n_qubits), dtype=np.int8)

    if backend == "simulator":
        return execute_circuit_native(
            circuit_obj, params, shots=shots or 1024, wires=wires)

    qc = _build_qiskit_circuit(n_qubits, gates, params, wires)
    transpiled = _transpile_circuit(qc, iqm_backend, coupling_map)

    if transpile_only:
        _print_transpilation_report(qc, transpiled)
        return None

    result = _run_qiskit_circuits([transpiled], iqm_backend, shots=shots or 1024)
    counts = result.get_counts(0)
    return _counts_to_samples(counts, n_qubits, shots or 1024)


# ---------------------------------------------------------------------------
#  Persistence helpers
# ---------------------------------------------------------------------------

def _save_samples(output_dir: Path, sample_name: str, samples: np.ndarray) -> dict:
    """Save a sample array to disk and return metadata."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shot_file = output_dir / f"{sample_name}_shots_{timestamp}.npy"
    np.save(shot_file, samples)
    logger.info("  Saved %d shots to: %s", len(samples), shot_file)
    return {
        "sample_name": sample_name,
        "shots_file": str(shot_file.relative_to(output_dir.parent)),
        "num_shots": int(len(samples)),
        "timestamp": timestamp,
    }


def make_inference_run_dir(artifact_path: Path, backend: str, mode: str) -> Path:
    """Create a dedicated subfolder for a single inference run."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_backend = re.sub(r"[^A-Za-z0-9_.-]+", "-", backend)
    safe_mode = re.sub(r"[^A-Za-z0-9_.-]+", "-", mode)
    run_name = f"run_{timestamp}_{safe_backend}_{safe_mode}"
    run_dir = artifact_path.parent / "inference_results" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


# ---------------------------------------------------------------------------
#  Batch execution for Qiskit-based backends
# ---------------------------------------------------------------------------

def _run_ensemble_batch(
    n_qubits: int, gates: list, ensemble_models: list, wires,
    subset_end: int, shots: int,
    output_dir: Path, iqm_backend=None, coupling_map=None,
) -> list[dict]:
    """Build, transpile and execute all ensemble models in a single batch job."""
    logger.info("Building and transpiling %d ensemble circuits...", subset_end)
    transpiled_list = []
    for model_idx in range(subset_end):
        params = ensemble_models[model_idx]
        qc = _build_qiskit_circuit(n_qubits, gates, params, wires)
        transpiled_list.append(_transpile_circuit(qc, iqm_backend, coupling_map))

    logger.info("Running batch of %d circuits (%d shots each)...",
                len(transpiled_list), shots)
    result = _run_qiskit_circuits(transpiled_list, iqm_backend, shots=shots)

    shot_results = []
    for model_idx in range(subset_end):
        counts = result.get_counts(model_idx)
        samples = _counts_to_samples(counts, n_qubits, shots)
        meta = _save_samples(output_dir, f"ensemble_model_{model_idx}", samples)
        shot_results.append(meta | {"model_index": int(model_idx), "kind": "ensemble"})
    return shot_results


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main(args: argparse.Namespace):
    """Load artifact and run inference / transpile-only on specified backend."""
    artifact_path = Path(args.artifact_path)
    if not artifact_path.exists():
        logger.error("Artifact file not found: %s", artifact_path)
        return

    logger.info("Loading circuit artifact from: %s", artifact_path)
    try:
        restored = restore_circuit_artifact(artifact_path)
    except Exception as e:
        logger.error("Failed to restore artifact: %s", e)
        return

    artifact = restored["artifact"]
    circuit = restored["circuit"]
    ensemble_models = restored["ensemble"]["models"]
    standalone_params = restored.get("standalone")
    wires = restored.get("wires")
    n_qubits = artifact["circuit"]["n_visible_qubits"]
    gates = artifact["circuit"]["gates"]

    logger.info("Circuit restored: %d qubits, %d ensemble models",
                n_qubits, len(ensemble_models))

    # -----------------------------------------------------------------------
    #  Backend initialisation
    # -----------------------------------------------------------------------
    iqm_backend = None
    coupling_map = None

    if args.backend == "qiskit-iqm":
        try:
            from iqm.qiskit_iqm import IQMProvider
        except ImportError:
            logger.error(
                "'iqm.qiskit_iqm' not installed. "
                "Install the IQM proprietary package: "
                "`pip install -U 'iqm-client[qiskit]>=34.0.4'`")
            if not args.transpile_only:
                return
            logger.warning("Falling back to grid coupling map for transpile-only.")
            config = artifact["circuit"].get("config", {})
            coupling_map = _make_grid_coupling_map(
                config.get("height", 5), config.get("width", 4))
        else:
            try:
                url = args.iqm_url or "https://resonance.iqm.tech/"
                target = args.iqm_target or "emerald"
                provider = IQMProvider(url, quantum_computer=target)
                iqm_backend = provider.get_backend()
                logger.info("Connected to IQM backend: %s", target)
            except Exception as e:
                logger.error("Failed to connect to IQM: %s", e)
                return

    elif args.backend == "qiskit-simulator":
        config = artifact["circuit"].get("config", {})
        if config.get("topology") == "grid2d":
            h, w = config.get("height", 5), config.get("width", 4)
            coupling_map = _make_grid_coupling_map(h, w)
            logger.info("Using %d×%d grid coupling map (approx IQM square lattice)", h, w)
        else:
            logger.info("No coupling map — transpiling to basis gates only")

    # -----------------------------------------------------------------------
    #  Transpile-only:  one shot, report, done
    # -----------------------------------------------------------------------
    if args.transpile_only:
        params = ensemble_models[0] if ensemble_models else np.zeros(len(gates))
        sample_circuit(
            circuit, params, n_qubits,
            shots=args.shots, wires=wires, dry_run=args.dry_run,
            backend=args.backend, gates=gates,
            transpile_only=True,
            iqm_backend=iqm_backend, coupling_map=coupling_map,
        )
        return

    # -----------------------------------------------------------------------
    #  Normal execution
    # -----------------------------------------------------------------------
    output_dir = make_inference_run_dir(artifact_path, args.backend, args.mode)
    shot_results = []

    is_qiskit_backend = args.backend in ("qiskit-simulator", "qiskit-iqm")

    # --- Ensemble mode ---
    if args.mode in ("ensemble", "both"):
        subset_end = len(ensemble_models)
        if args.subset is not None:
            subset_end = min(args.subset, len(ensemble_models))

        if is_qiskit_backend:
            shot_results.extend(
                _run_ensemble_batch(
                    n_qubits, gates, ensemble_models, wires,
                    subset_end, args.shots, output_dir,
                    iqm_backend, coupling_map,
                )
            )
        else:
            logger.info("Running ensemble inference on %d models (out of %d), %d shots per model",
                        subset_end, len(ensemble_models), args.shots)
            for model_idx in range(subset_end):
                model_name = f"ensemble_model_{model_idx}"
                logger.info("[%d/%d] Executing %s with %d shots...",
                            model_idx + 1, subset_end, model_name, args.shots)
                try:
                    samples = sample_circuit(
                        circuit, ensemble_models[model_idx], n_qubits,
                        shots=args.shots, wires=wires, dry_run=args.dry_run,
                        backend=args.backend, gates=gates,
                        iqm_backend=iqm_backend, coupling_map=coupling_map,
                    )
                    meta = _save_samples(output_dir, model_name, samples)
                    shot_results.append(meta | {"model_index": int(model_idx), "kind": "ensemble"})
                except Exception as e:
                    logger.error("  Failed to execute %s: %s", model_name, e)
                    if not args.dry_run:
                        raise

    # --- Standalone mode ---
    if args.mode in ("standalone", "both"):
        if standalone_params is None:
            logger.warning("Standalone execution requested, but the artifact has no standalone baseline.")
        else:
            logger.info("Running standalone inference with %d shots", args.shots)
            try:
                samples = sample_circuit(
                    circuit, standalone_params, n_qubits,
                    shots=args.shots, wires=wires, dry_run=args.dry_run,
                    backend=args.backend, gates=gates,
                    iqm_backend=iqm_backend, coupling_map=coupling_map,
                )
                meta = _save_samples(output_dir, "standalone", samples)
                shot_results.append(meta | {"kind": "standalone"})
            except Exception as e:
                logger.error("  Failed to execute standalone baseline: %s", e)
                if not args.dry_run:
                    raise

    # Save inference metadata
    metadata = {
        "artifact_path": str(artifact_path),
        "backend": args.backend,
        "mode": args.mode,
        "shots": args.shots,
        "n_qubits": n_qubits,
        "ensemble_models_run": (
            min(args.subset, len(ensemble_models))
            if args.subset is not None else len(ensemble_models)
        ),
        "standalone_run": bool(args.mode in ("standalone", "both")
                                and standalone_params is not None),
        "run_dir": str(output_dir.relative_to(artifact_path.parent)),
        "timestamp": datetime.now().isoformat(),
        "shot_results": shot_results,
    }

    metadata_file = output_dir / "inference_metadata.json"
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("")
    logger.info("Inference complete.")
    logger.info("Metadata: %s", metadata_file)
    logger.info("Shots saved to: %s", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load a circuit artifact and execute on a quantum backend."
    )
    parser.add_argument(
        "artifact_path",
        type=str,
        help="Path to the circuit_artifact.json file",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="simulator",
        choices=["simulator", "qiskit-simulator", "qiskit-iqm"],
        help="Backend to use. "
             "simulator: native IqpSimulator. "
             "qiskit-simulator: Qiskit → transpile (grid coupling map) → AerSimulator. "
             "qiskit-iqm: Qiskit → transpile (real IQM topology) → IQM QPU.",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=1024,
        help="Number of shots per model. Default: 1024",
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Run only the first N models (for testing). Default: all",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["ensemble", "standalone", "both"],
        help="Which circuit(s) to execute. Default: both",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Perform a dry run without executing the circuit.",
    )
    parser.add_argument(
        "--transpile-only",
        action="store_true",
        help="Transpile the circuit and print report, then exit without executing.",
    )
    parser.add_argument(
        "--iqm-target",
        type=str,
        default=None,
        help="IQM quantum computer name (e.g. 'emerald'). Default: 'emerald'.",
    )
    parser.add_argument(
        "--iqm-url",
        type=str,
        default=None,
        help="IQM Resonance URL. Default: https://resonance.iqm.tech/",
    )

    args = parser.parse_args()
    main(args)