import numpy as np

from slcascore.state.node_state import NodeState
from slcascore.dynamics.jacobian_v2 import compute_jacobian
from slcascore.dynamics.operators import build_structural_operators


def make_node():
    n = NodeState("supply", 3, 0, 1, 0)
    n.base[:] = np.array([0.5, 0.1, 0.2])
    n.stress[:] = np.array([0.03])
    return n


def test_jacobian_basic_edge():
    A = make_node()
    B = make_node()

    nodes = {"A": A, "B": B}

    raw_edges = [
        {
            "from": "A",
            "to": "B",
            "weight": 1.0,
            "propagation_mode": "PM1"  # load -> latency
        }
    ]

    struct_edges = build_structural_operators(raw_edges)
    struct_dicts = [e.as_dict() for e in struct_edges]

    J = compute_jacobian(nodes, struct_dicts)

    assert J.shape[0] == J.shape[1]

    # Check partial derivative for B.latency wrt A.load ≠ 0
    # A.load = "base_0", B.latency = "base_1"
    # J[(B,base_1),(A,base_0)] should be > 0
    dim = J.shape[0]

    # We need to find indices manually
    # regenerate the same index map logic
    idx_map, rev = build_state_index_for_test(nodes)

    row = idx_map[("B", "base_1")]
    col = idx_map[("A", "base_0")]

    assert J[row, col] > 0


# Helper replicating index logic from jacobian_v2
def build_state_index_for_test(nodes):
    idx = 0
    mapping = {}
    reverse = []

    for nid, ns in nodes.items():
        for bidx in range(ns.base.size):
            bname = f"base_{bidx}"
            mapping[(nid, bname)] = idx
            reverse.append((nid, bname))
            idx += 1

        for lidx in range(ns.latent.size):
            bname = f"latent_{lidx}"
            mapping[(nid, bname)] = idx
            reverse.append((nid, bname))
            idx += 1

    return mapping, reverse
