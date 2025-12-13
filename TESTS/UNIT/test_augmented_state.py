# test_augmented_state.py

import numpy as np

from slcascore.state.indexing import IndexMap
from slcascore.state.vector import StateVector
from slcascore.state.lagged import AugmentedState


class DummyVar:
    def __init__(self, id):
        self.id = id


class DummyNode:
    def __init__(self, nid, vars):
        self.node_id = nid
        self.state_vars = [DummyVar(v) for v in vars]


def test_augmented_state_shift():
    nodes = [
        DummyNode("a", ["x", "y"]),
        DummyNode("b", ["z"])
    ]

    idx = IndexMap.from_nodes(nodes)
    n = idx.dim
    L = 2

    s0 = StateVector.from_array([1, 2, 3], idx)
    aug = AugmentedState.from_current(s0, L)

    # initial layout: [s0, 0, 0]
    assert np.allclose(aug.block(0).values, [1, 2, 3])
    assert np.allclose(aug.block(1).values, [0, 0, 0])
    assert np.allclose(aug.block(2).values, [0, 0, 0])

    # step 1
    s1 = StateVector.from_array([10, 20, 30], idx)
    aug2 = aug.shift_with(s1)

    assert np.allclose(aug2.block(0).values, [10, 20, 30])
    assert np.allclose(aug2.block(1).values, [1, 2, 3])
    assert np.allclose(aug2.block(2).values, [0, 0, 0])

    # step 2
    s2 = StateVector.from_array([7, 8, 9], idx)
    aug3 = aug2.shift_with(s2)

    assert np.allclose(aug3.block(0).values, [7, 8, 9])
    assert np.allclose(aug3.block(1).values, [10, 20, 30])
    assert np.allclose(aug3.block(2).values, [1, 2, 3])
