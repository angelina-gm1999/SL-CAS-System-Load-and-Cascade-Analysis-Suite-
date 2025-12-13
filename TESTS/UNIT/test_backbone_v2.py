import numpy as np

from slcascore.state.node_state import NodeState
from slcascore.dynamics.backbone import Backbone


def make_node(name):
    # base_dim=3, derived=1, stress=1, latent=0
    n = NodeState("supply", 3, 1, 1, 0)
    n.base[:] = np.array([0.5, 0.1, 0.2])
    return n


def test_backbone_step_basic():
    A = make_node("A")
    B = make_node("B")

    nodes = {"A": A, "B": B}

    # simple edge A -> B (PM1: load → latency)
    edges = {
        "B": [
            {"from": "A", "propagation_mode": "PM1", "weight": 1.0}
        ]
    }

    derived_order = {"A": {}, "B": {}}
    stress_order = {"A": {}, "B": {}}
    history_windows = {"A": 5, "B": 5}

    bb = Backbone(
        nodes=nodes,
        edges=edges,
        derived_order=derived_order,
        stress_order=stress_order,
        history_windows=history_windows,
        dt=1.0,
    )

    new_states = bb.step()

    assert "B" in new_states
    assert new_states["B"].base[1] != 0.1  # latency changed


def test_backbone_noise():
    A = make_node("A")
    nodes = {"A": A}

    edges = {"A": []}
    derived_order = {"A": {}}
    stress_order = {"A": {}}
    history_windows = {"A": 3}

    bb = Backbone(nodes, edges, derived_order, stress_order, history_windows, noise_std=0.05)

    before = A.base.copy()
    bb.step()
    after = A.base.copy()

    assert not np.allclose(before, after)

