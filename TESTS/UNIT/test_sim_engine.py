import numpy as np

from slcascore.state.node_state import NodeState
from slcascore.simulation.engine import SimulationEngine


def make_node():
    # base_dim=3, derived_dim=1, stress_dim=1, latent_dim=0
    n = NodeState("supply", 3, 1, 1, 0)
    n.base[:] = np.array([0.4, 0.1, 0.2])  # load, latency, variance
    return n


def test_sim_engine_runs_one_path():
    A = make_node()
    B = make_node()

    nodes = {"A": A, "B": B}

    # Simple propagation: PM1 = load → latency
    raw_edges = [
        {"from": "A", "to": "B", "propagation_mode": "PM1", "weight": 1.0}
    ]

    derived = {"A": {}, "B": {}}      # no derived KPIs for test
    stress = {"A": {}, "B": {}}       # no stress KPIs for test
    history = {"A": 3, "B": 3}        # history window

    engine = SimulationEngine(
        nodes=nodes,
        raw_edges=raw_edges,
        derived_order=derived,
        stress_order=stress,
        history_windows=history,
        dt=1.0,
        noise_std=0.0,  # zero noise so propagation is clean
    )

    traj = engine.run_once(steps=5)

    # We should get 5 snapshots
    assert len(traj) == 5

    # latency for B = base[1]
    first_latency = traj[0]["B"].base[1]
    last_latency = traj[-1]["B"].base[1]

    # Propagation over time must change B.latency
    assert first_latency != last_latency


def test_sim_engine_many_paths():
    A = make_node()
    B = make_node()

    nodes = {"A": A, "B": B}

    raw_edges = [
        {"from": "A", "to": "B", "propagation_mode": "PM1", "weight": 1.0}
    ]

    engine = SimulationEngine(
        nodes=nodes,
        raw_edges=raw_edges,
        derived_order={"A": {}, "B": {}},
        stress_order={"A": {}, "B": {}},
        history_windows={"A": 3, "B": 3},
        dt=1.0,
        noise_std=0.0,
    )

    results = engine.run_many(steps=3, n_paths=3)

    # Should produce 3 trajectories
    assert len(results) == 3
    for traj in results:
        assert len(traj) == 3
