import numpy as np
from slcascore.state.node_state import NodeState
from slcascore.filtering.state_v2 import build_index_map, FilterStateV2


def test_index_map_basic():
    A = NodeState("supply", base_dim=2, derived_dim=1, stress_dim=1, latent_dim=0)
    B = NodeState("supply", base_dim=1, derived_dim=0, stress_dim=1, latent_dim=1)

    nodes = {"A": A, "B": B}

    index_map, reverse = build_index_map(nodes)

    # total buckets:
    # A: base_0, base_1, derived_0, stress_0 (4)
    # B: base_0, stress_0, latent_0 (3)
    # total = 7
    assert len(reverse) == 7
    assert len(index_map) == 7

    # ensure deterministic ordering: A buckets first, then B
    assert reverse[0] == ("A", "base_0")
    assert reverse[1] == ("A", "base_1")
    assert reverse[2] == ("A", "derived_0")
    assert reverse[3] == ("A", "stress_0")
