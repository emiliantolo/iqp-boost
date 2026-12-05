"""IQP Primitive Layer: Circuit setup and parameter initialization."""

import numpy as np
import jax
import networkx as nx
import iqpopt as iqp
from iqpopt.utils import (
    nearest_neighbour_gates,
    local_gates,
    initialize_from_data,
)

def get_params_init(strategy: str, circuit, data, key_rng=None):
    """
    Initialize parameters based on strategy.
    
    Args:
        strategy: 'covariance' or 'random'
        gates: Gate structure from IQP circuit
        data: Training data for covariance-based initialization
        key_rng: JAX random key for 'random' strategy
    
    Returns:
        Parameter array
    """
    if strategy == 'covariance':
        return initialize_from_data(circuit.gates, data)
    elif strategy == 'random':
        shape = (len(circuit.gates),)
        return jax.random.uniform(key_rng, shape=shape, minval=-np.pi, maxval=np.pi)
    else:
        raise ValueError(f"Unknown init_strategy: {strategy}")


def compute_lambda_schedule(step: int, schedule: dict | None) -> float:
    """Compute lambda_dual for a given boosting step according to a schedule.

    Args:
        step: Current boosting step index (1-based; model 0 is not scheduled).
        schedule: Dict with keys:
            type  - 'frank_wolfe' (default) or 'constant'
            gamma, tau - step-size parameters, lambda = 1 - min(1, gamma / (step + tau))
            value - lambda for 'constant' (ablation); the mixing weight alpha
                    still follows gamma and tau

    Returns:
        float: lambda_dual for this step, clamped to [0, 1].
    """
    if not schedule:
        schedule = {}

    kind  = schedule.get('type', 'frank_wolfe')

    if kind == 'frank_wolfe':
        gamma = float(schedule.get('gamma', 2.0))
        tau = float(schedule.get('tau', 2.0))
        alpha = min(1.0, gamma / (step + tau))
        value = 1.0 - alpha
    elif kind == 'constant':
        value = float(schedule['value'])
    else:
        raise ValueError(f"Unknown lambda schedule type: '{kind}'. Use 'frank_wolfe' or 'constant'.")

    return float(np.clip(value, 0.0, 1.0))



def grid2d_graph(height: int, width: int) -> nx.Graph:
    """Build an open 2D rectangular lattice graph.
    
    Args:
        height: Number of rows in the grid
        width: Number of columns in the grid
    
    Returns:
        NetworkX graph with qubits 0 to height*width-1 mapped as:
        qubit q = i * width + j for position (i, j)
    """
    n_qubits = height * width
    G = nx.Graph()
    G.add_nodes_from(range(n_qubits))
    
    for i in range(height):
        for j in range(width):
            q = i * width + j
            
            # Right neighbor (within row)
            if j < width - 1:
                q_right = i * width + (j + 1)
                G.add_edge(q, q_right)
            
            # Bottom neighbor (next row)
            if i < height - 1:
                q_bottom = (i + 1) * width + j
                G.add_edge(q, q_bottom)
    
    return G


def grid2d_topology(height: int, width: int, distance: int = 1, 
                    max_weight: int = 2) -> tuple:
    """Build gate list for 2D grid topology.
    
    Returns (gates, G): gate list and NetworkX graph
    """
    G = grid2d_graph(height, width)
    gates = nearest_neighbour_gates(G, distance=distance, max_weight=max_weight)
    return gates, G


def aachen_connectivity() -> dict[int, list[int]]:
    """Return the manually specified IBM Aachen heavy-hex connectivity."""
    connectivity = {i: [] for i in range(156)}

    connections = []
    for row_start in range(0, 141, 20):
        connections.extend((row_start + i, row_start + i + 1) for i in range(15))

    connections.extend([
        (3, 16), (7, 17), (11, 18), (15, 19),
        (16, 23), (17, 27), (18, 31), (19, 35),
        (21, 36), (25, 37), (29, 38), (33, 39),
        (36, 41), (37, 45), (38, 49), (39, 53),
        (43, 56), (47, 57), (51, 58), (55, 59),
        (56, 63), (57, 67), (58, 71), (59, 75),
        (61, 76), (65, 77), (69, 78), (73, 79),
        (76, 81), (77, 85), (78, 89), (79, 93),
        (83, 96), (87, 97), (91, 98), (95, 99),
        (96, 103), (97, 107), (98, 111), (99, 115),
        (101, 116), (105, 117), (109, 118), (113, 119),
        (116, 121), (117, 125), (118, 129), (119, 133),
        (123, 136), (127, 137), (131, 138), (135, 139),
        (136, 143), (137, 147), (138, 151), (139, 155),
    ])

    for q1, q2 in connections:
        connectivity[q1].append(q2)
        connectivity[q2].append(q1)
    return connectivity


def aphrodite_connectivity() -> dict[int, list[int]]:
    """Return the IQM Emerald / Aphrodite 54-qubit square-lattice connectivity."""
    connectivity = {i: [] for i in range(54)}

    connections = [
        (0, 1), (0, 4),
        (1, 5),
        (2, 3), (2, 8),
        (3, 4), (3, 9),
        (4, 5), (4, 10),
        (5, 6), (5, 11),
        (6, 12),
        (7, 8), (7, 15),
        (8, 9), (8, 16),
        (9, 10), (9, 17),
        (10, 11), (10, 18),
        (11, 12), (11, 19),
        (12, 13), (12, 20),
        (13, 21),
        (14, 15), (14, 22),
        (15, 16), (15, 23),
        (16, 17), (16, 24),
        (17, 18), (17, 25),
        (18, 19), (18, 26),
        (19, 20), (19, 27),
        (20, 21), (20, 28),
        (21, 29),
        (22, 23),
        (23, 24), (23, 31),
        (24, 25), (24, 32),
        (25, 26), (25, 33),
        (26, 27), (26, 34),
        (27, 28), (27, 35),
        (28, 29), (28, 36),
        (29, 30), (29, 37),
        (30, 38),
        (31, 32), (31, 39),
        (32, 33), (32, 40),
        (33, 34), (33, 41),
        (34, 35), (34, 42),
        (35, 36), (35, 43),
        (36, 37), (36, 44),
        (37, 38), (37, 45),
        (39, 40),
        (40, 41), (40, 46),
        (41, 42), (41, 47),
        (42, 43), (42, 48),
        (43, 44), (43, 49),
        (44, 45), (44, 50),
        (46, 47),
        (47, 48), (47, 51),
        (48, 49), (48, 52),
        (49, 50), (49, 53),
        (51, 52),
        (52, 53),
    ]

    for q1, q2 in connections:
        connectivity[q1].append(q2)
        connectivity[q2].append(q1)
    return connectivity


def connectivity_gates(connectivity_graph: dict[int, list[int]], num_positions: int) -> list:
    """Create one-qubit gates plus two-qubit gates for connected pairs."""
    single_qubit_gates = [[[np.int64(i)]] for i in range(num_positions)]
    two_qubit_gates = []
    edges_added = set()

    for q1_key, neighbors in connectivity_graph.items():
        q1 = int(q1_key)
        if not 0 <= q1 < num_positions:
            continue
        for q2_val in neighbors:
            q2 = int(q2_val)
            if not 0 <= q2 < num_positions:
                continue
            edge = tuple(sorted((q1, q2)))
            if edge not in edges_added:
                two_qubit_gates.append([[np.int64(edge[0]), np.int64(edge[1])]])
                edges_added.add(edge)

    two_qubit_gates.sort(key=lambda gate: (gate[0][0], gate[0][1]))
    return single_qubit_gates + two_qubit_gates


def setup_iqp_circuit(n_qubits: int, topology: str, n_ancilla: int = 0, **kwargs) -> tuple:
    """Configure IQP circuit gates based on topology.
    
    Args:
        n_qubits: Number of qubits
        topology: Gate structure ('local', 'grid2d', 'aachen_heavy_hex', 'aphrodite')
        n_ancilla: Must be 0; ancilla qubits are not supported.
    
    Returns:
        (circuit, gates, description, wires):
            - circuit: IQP simulator with n_qubits qubits
            - gates: Gate structure
            - description: Text description of the circuit
            - wires: None (all qubits are visible)
    """
    if n_ancilla > 0:
        raise ValueError("n_ancilla > 0 is not supported")

    if topology == 'local':
        max_weight = kwargs.get('max_weight', 2)
        gates = local_gates(n_qubits, max_weight=max_weight)
        desc = f"Qubits: {n_qubits}\nLocal topology: {len(gates)} parameters\n(max_weight={max_weight})"
    elif topology == 'grid2d':
        height = kwargs.get('height')
        width = kwargs.get('width')
        
        if height is None or width is None:
            raise ValueError("grid2d requires 'height' and 'width' parameters")
        
        if height * width != n_qubits:
            raise ValueError(
                f"grid2d mismatch: {height}x{width}={height*width} != n_qubits={n_qubits}"
            )
        
        distance = kwargs.get('distance', 1)
        max_weight = kwargs.get('max_weight', 2)
        
        gates, G = grid2d_topology(height, width, distance=distance, 
                                   max_weight=max_weight)
        
        desc = f"Qubits: {n_qubits} ({height}x{width} open grid)\n"
        desc += f"Grid2D topology: {len(gates)} parameters\n(distance={distance}, max_weight={max_weight})"
    elif topology == 'aachen_heavy_hex':
        if n_qubits > 156:
            raise ValueError("aachen_heavy_hex supports at most 156 qubits")
        gates = connectivity_gates(aachen_connectivity(), n_qubits)
        n_one = n_qubits
        n_two = len(gates) - n_one
        desc = (
            f"Qubits: {n_qubits}\n"
            f"Aachen heavy-hex topology: {len(gates)} parameters\n"
            f"one_qubit={n_one}, two_qubit={n_two}"
        )
    elif topology == 'aphrodite':
        if n_qubits > 54:
            raise ValueError("aphrodite supports at most 54 qubits")
        gates = connectivity_gates(aphrodite_connectivity(), n_qubits)
        n_one = n_qubits
        n_two = len(gates) - n_one
        desc = (
            f"Qubits: {n_qubits}\n"
            f"IQM Emerald / Aphrodite topology: {len(gates)} parameters\n"
            f"one_qubit={n_one}, two_qubit={n_two}"
        )
    else:
        raise ValueError(f"Unknown topology: {topology}")

    circuit = iqp.IqpSimulator(n_qubits, gates)
    return circuit, gates, desc, None
