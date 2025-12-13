from __future__ import annotations

from types import SimpleNamespace


def test_mini_stress_200(run_config, rng):
    from slcascore.api_core.assemble import build_engine

    nodes = {f"N{i}": {"node_class": "supply"} for i in range(200)}
    edges = [
        {
            "from": f"N{i}",
            "to": f"N{i+1}",
            "weight": 1.0,
            "propagation_mode": "PM1",
            "params": {},
        }
        for i in range(199)
    ]

    bundle = SimpleNamespace(
        nodes=nodes,
        edges=edges,
        derived_order={nid: {} for nid in nodes},
        stress_order={nid: {} for nid in nodes},
        history_windows={nid: 3 for nid in nodes},
    )

    engine = build_engine(
        bundle=bundle,
        run_config=run_config,
        rng=rng,
    )

    traj = engine.run_once(steps=5)
    assert len(traj) == 5
    assert "N0" in traj[0] and "N199" in traj[0]
