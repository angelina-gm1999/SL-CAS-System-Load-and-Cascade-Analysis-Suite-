from __future__ import annotations

def test_e2e_smoke_runs(ontology_bundle, run_config, rng):
    from slcascore.api_core.assemble import build_engine

    engine = build_engine(
        bundle=ontology_bundle,
        run_config=run_config,
        rng=rng,
    )

    traj = engine.run_once(steps=run_config.horizon_steps)

    assert isinstance(traj, list)
    assert len(traj) == run_config.horizon_steps

    # snapshots are dict[node_id -> NodeState]
    snap0 = traj[0]
    assert "A" in snap0 and "B" in snap0

    nsA = snap0["A"]
    assert hasattr(nsA, "base")
    assert hasattr(nsA, "stress")
    assert hasattr(nsA, "SI")
    assert hasattr(nsA, "node_status")
