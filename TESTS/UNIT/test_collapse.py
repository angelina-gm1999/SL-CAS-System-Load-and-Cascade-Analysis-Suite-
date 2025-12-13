from slcascore.state.node_state import NodeState
from slcascore.dynamics.collapse import (
    get_collapse_mask,
    filter_edges_for_collapse,
)


def make_node(status="stable"):
    n = NodeState("supply", 3, 0, 1, 0)
    n.node_status = status
    return n


def test_collapse_mask():
    nodes = {
        "A": make_node("collapsed"),
        "B": make_node("stable"),
    }
    mask = get_collapse_mask(nodes)
    assert mask["A"] is True
    assert mask["B"] is False


def test_filter_edges_for_collapse():
    nodes = {
        "A": make_node("collapsed"),
        "B": make_node("stable"),
    }

    edges = {
        "B": [
            {"from": "A", "weight": 1.0},  # should be removed
            {"from": "B", "weight": 1.0},  # should remain
        ]
    }

    filtered = filter_edges_for_collapse(nodes, edges)
    assert len(filtered["B"]) == 1
    assert filtered["B"][0]["from"] == "B"
