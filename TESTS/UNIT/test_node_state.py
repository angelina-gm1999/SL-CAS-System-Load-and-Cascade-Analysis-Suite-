import numpy as np
from slcascore.state.node_state import NodeState, THRESHOLDS
from slcascore.state.history import RollingHistory


def test_node_state_transitions_basic():
    s = NodeState("supply", 2, 2, 2, 1)

    # Below soft threshold → stable
    s.set_stress_index(0.10)
    s.update_status()
    assert s.node_status == "stable"

    # Between soft and hard → strained
    s.set_stress_index(0.60)
    s.update_status()
    assert s.node_status == "strained"

    # Between hard and collapse → unstable
    s.set_stress_index(0.80)
    s.update_status()
    assert s.node_status == "unstable"

    # Collapse
    s.set_stress_index(0.95)
    s.update_status()
    assert s.node_status == "collapsed"


def test_node_state_recovery_hysteresis():
    s = NodeState("production", 2, 2, 2, 1)
    th = THRESHOLDS["production"]

    # Collapse
    s.set_stress_index(1.0)
    s.update_status()
    assert s.node_status == "collapsed"

    # Move below hard - hysteresis → recovering
    s.set_stress_index(th["hard"] - th["hysteresis"] - 0.01)
    s.update_status()
    assert s.node_status == "recovering"

    # Move below recovery → stable
    s.set_stress_index(th["recovery"] - 0.01)
    s.update_status()
    assert s.node_status == "stable"


def test_failure_memory():
    s = NodeState("sales", 2, 2, 2, 1)

    # collapsed → memory grows
    s.node_status = "collapsed"
    s.set_stress_index(0.9)
    m1 = s.update_failure_memory(alpha=0.1)
    assert m1 > 0.0

    # recover → memory decays
    s.node_status = "stable"
    m2 = s.update_failure_memory(beta=0.1)
    assert m2 < m1


def test_rolling_history_basic():
    h = RollingHistory(dim=2, window=3)

    h.push(np.array([1.0, 2.0]))
    h.push(np.array([3.0, 4.0]))

    buf = h.get()
    assert buf.shape == (2, 2)

    h.push(np.array([5.0, 6.0]))
    h.push(np.array([7.0, 8.0]))  # overwrites oldest

    buf = h.get()
    assert buf.shape == (3, 2)
    # last entry must match
    assert np.allclose(h.last(), np.array([7.0, 8.0]))
