import numpy as np

from slcascore.detection.cascade_chains import (
    build_cascade_edges,
    extract_cascade_chains,
)


def test_build_cascade_edges_simple():
    # 0 -> 1 -> 2, activation times increasing
    W = np.array([
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 0],
    ])

    t = np.array([1.0, 2.0, 3.0])

    edges = build_cascade_edges(W, t)
    assert (0, 1) in edges
    assert (1, 2) in edges
    assert len(edges) == 2


def test_build_cascade_edges_respects_time_order():
    # 0 -> 1 but activation times reversed → no causal edge
    W = np.array([
        [0, 1],
        [0, 0],
    ])
    t = np.array([5.0, 3.0])

    edges = build_cascade_edges(W, t)
    assert edges == []


def test_extract_cascade_chains_linear():
    # 0 -> 1 -> 2
    W = np.array([
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 0],
    ])
    t = np.array([1.0, 2.0, 3.0])

    chains = extract_cascade_chains(W, t)
    # Should have exactly one chain: [0,1,2]
    assert len(chains) == 1
    assert chains[0] == [0, 1, 2]


def test_extract_cascade_chains_branching():
    # 0 -> 1, 0 -> 2
    W = np.array([
        [0, 1, 1],
        [0, 0, 0],
        [0, 0, 0],
    ])
    t = np.array([1.0, 2.0, 3.0])

    chains = extract_cascade_chains(W, t)
    # Two chains: [0,1] and [0,2] (order doesn't matter)
    assert len(chains) == 2
    assert sorted(chains) == sorted([[0, 1], [0, 2]])
