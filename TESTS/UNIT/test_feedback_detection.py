import numpy as np

from slcascore.detection.feedback import (
    find_cycles,
    compute_loop_gain,
    detect_feedback_loops,
)


def test_find_cycles_simple():
    # 0 -> 1 -> 2 -> 0
    W = np.array([
        [0,1,0],
        [0,0,1],
        [1,0,0],
    ])

    cycles = find_cycles((W != 0).astype(int))
    # Should detect one cycle
    assert any(len(c) == 3 for c in cycles)


def test_compute_loop_gain():
    W = np.array([
        [0,2,0],
        [0,0,3],
        [5,0,0],
    ])  # cycle 0->1->2->0 → gain = 2 * 3 * 5 = 30
    cyc = [0,1,2]
    g = compute_loop_gain(W, cyc)
    assert abs(g - 30) < 1e-9


def test_detect_feedback_loops_amplifying():
    W = np.array([
        [0,2,0],
        [0,0,3],
        [5,0,0],
    ])
    loops = detect_feedback_loops(W)
    assert len(loops) == 1
    assert loops[0]["type"] == "amplifying"


def test_detect_feedback_loops_damping():
    W = np.array([
        [0,0.5,0],
        [0,0,0.4],
        [0.1,0,0],
    ])
    loops = detect_feedback_loops(W)
    assert len(loops) == 1
    assert loops[0]["type"] == "damping"
