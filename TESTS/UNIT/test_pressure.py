import numpy as np
from slcascore.detection import node_pressure, network_pressure


def test_node_pressure_basic():
    # thresholds 0..10 → center = 5
    assert node_pressure(5.0, 0.0, 10.0) == 0.0     # center
    assert node_pressure(0.0, 0.0, 10.0) >= 1.0     # at edge


def test_network_pressure_simple():
    x = np.array([5.0, 5.0])
    thresholds = np.array([[0.0, 10.0], [0.0, 10.0]])

    adjacency = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
    ])

    p = network_pressure(x, thresholds, adjacency)

    # Both nodes at center → pressure 0
    assert np.allclose(p, 0.0)