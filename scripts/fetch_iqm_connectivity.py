"""Fetch IQM backend coupling map from the IQM API and print connections.

Requires IQM_SERVER_URL and optionally IQM_QUANTUM_COMPUTER env vars,
or pass via command line. IQM_TOKEN env var is optional.
"""
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Fetch IQM backend coupling map and print connectivity list."
    )
    parser.add_argument("--url", default=os.environ.get("IQM_SERVER_URL"),
                        help="IQM Server URL (default: $IQM_SERVER_URL)")
    parser.add_argument("--quantum-computer", default=os.environ.get("IQM_QUANTUM_COMPUTER"),
                        help="Quantum computer name (default: $IQM_QUANTUM_COMPUTER)")
    args = parser.parse_args()

    if not args.url:
        parser.error("IQM_SERVER_URL not set and --url not provided")

    from iqm.qiskit_iqm import IQMProvider

    provider = IQMProvider(args.url, quantum_computer=args.quantum_computer)
    backend = provider.get_backend()

    edges = list(backend.coupling_map.get_edges())
    n_qubits = backend.num_qubits
    name = backend.name

    print(f"# IQM backend: {name}")
    print(f"# Qubits: {n_qubits}")
    print(f"# Connections: {len(edges)}")
    print()

    connections = [(int(q0), int(q1)) for q0, q1 in edges]

    print("connections = [")
    for q0, q1 in connections:
        print(f"    ({q0}, {q1}),")
    print("]")


if __name__ == "__main__":
    main()
