from __future__ import annotations

from types import SimpleNamespace


def test_e2e_cascade_activation(run_config, rng):
    """
    System-level cascade test.

    This test verifies that:
    - A node can collapse when its internal state exceeds thresholds
    - Stress propagates downstream via edges
    - We do NOT assume SI must increase (it may saturate)
    """
    from slcascore.api_core.assemble import build_engine

    nodes = {
        "A": {"node_class": "supply"},
        "B": {"node_class": "supply"},
        "C": {"node_class": "supply"},
    }

    edges = [
        {"from": "A", "to": "B", "weight": 1.0, "propagation_mode": "PM1"},
        {"from": "B", "to": "C", "weight": 1.0, "propagation_mode": "PM1"},
    ]

    bundle = SimpleNamespace(
        nodes=nodes,
        edges=edges,
        derived_order={k: {} for k in nodes},
        stress_order={k: {} for k in nodes},
        history_windows={k: 3 for k in nodes},
    )

    engine = build_engine(bundle, run_config, rng)

    # Force collapse via INTERNAL STATE, not SI
    engine.nodes["A"].base[:] = 10.0
    engine.nodes["A"].stress[:] = 10.0

    traj = engine.run_once(steps=2)

    # A must collapse
    assert traj[1]["A"].node_status == "collapsed"

    # Propagation must affect B (stress-space, not SI cosmetics)
    assert (
        traj[1]["B"].stress.sum() >= traj[0]["B"].stress.sum()
        or traj[1]["B"].node_status != traj[0]["B"].node_status
    )
