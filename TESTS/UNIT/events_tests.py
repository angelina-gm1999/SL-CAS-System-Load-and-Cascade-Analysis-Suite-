import numpy as np

from slcascore.events.poisson import sample_poisson_jump
from slcascore.events.collapse import LogisticFatigueProfile
from slcascore.events.node_event_process import NodeEventProcess


def test_poisson_jump_deterministic_zero():
    rng = np.random.default_rng(1)
    assert sample_poisson_jump(0.0, 1.0, rng) == 0


def test_collapse_profile_monotonic():
    prof = LogisticFatigueProfile(k=5, x0=0)
    assert prof.value(-10) < prof.value(0)
    assert prof.value(0) < prof.value(10)


def test_node_event_process_no_jumps():
    collapse = LogisticFatigueProfile()
    nep = NodeEventProcess(lmbda=0.0, collapse=collapse)

    x = np.array([1.0, 2.0])
    jump_delta, info = nep.step(x, dt=1.0, rng=np.random.default_rng(123))

    assert jump_delta == 0.0
    assert info["jumps"] == 0


def test_node_event_process_jumps_with_severity():
    collapse = LogisticFatigueProfile(k=1.0, x0=0.0)
    nep = NodeEventProcess(lmbda=100.0, collapse=collapse)  # extremely likely jump

    x = np.array([5.0, 5.0])
    rng = np.random.default_rng(42)

    jump_delta, info = nep.step(x, dt=1.0, rng=rng)

    assert info["jumps"] == 1
    # severity should be > 0.5 for x=5
    assert info["severity"] > 0.5
    assert jump_delta > 0.5
