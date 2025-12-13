import numpy as np

from slcascore.control.cost import (
    quadratic_state_cost,
    quadratic_control_cost,
    combined_cost,
)
from slcascore.control.mpc_linear import LinearMPC
from slcascore.control.scoring import (
    risk_reduction_score,
    intervention_score,
)
from slcascore.control.planner import StabilizationPlanner


def test_cost_functions():
    s = np.array([1.0, 2.0])
    u = np.array([0.5])
    Q = np.eye(2)
    R = np.eye(1)

    assert np.isclose(quadratic_state_cost(s, Q), 5.0)
    assert np.isclose(quadratic_control_cost(u, R), 0.25)
    assert np.isclose(combined_cost(s, u, Q, R), 5.25)


def test_linear_mpc_basic():
    A = np.eye(2)
    B = np.eye(2)
    Q = np.eye(2)
    R = np.eye(2)
    mpc = LinearMPC(A, B, Q, R, horizon=3)

    state = np.array([1.0, -1.0])
    sol = mpc.solve(state)

    assert "u0" in sol
    assert sol["u0"].shape == (2,)


def test_risk_scoring():
    before = np.array([0.5, 0.3])
    after = np.array([0.2, 0.1])
    u = np.array([0.1, -0.1])

    score = intervention_score(before, after, u, alpha=0.1)
    # Should be positive: risk decreased
    assert score > 0.0


def test_stabilization_planner():
    A = np.eye(2)
    B = np.eye(2)
    Q = np.eye(2)
    R = np.eye(2)

    planner = StabilizationPlanner(A, B, Q, R, horizon=3)

    state = np.array([1.0, 0.5])
    risk_before = np.array([0.6, 0.4])

    # Fake simulate_fn: risk reduced slightly by scale of control norm
    def simulate_fn(u):
        return risk_before - 0.1 * np.linalg.norm(u)

    results = planner.propose(state, risk_before, simulate_fn)

    assert len(results) >= 1
    assert "control" in results[0]
    assert "score" in results[0]
