from __future__ import annotations

def test_engine_wiring_components(ontology_bundle, run_config, rng):
    from slcascore.api_core.assemble import build_engine

    engine = build_engine(
        bundle=ontology_bundle,
        run_config=run_config,
        rng=rng,
    )

    # SimulationEngine must expose run_once and have nodes/raw_edges
    assert hasattr(engine, "run_once")
    assert hasattr(engine, "nodes")
    assert hasattr(engine, "raw_edges")

    # nodes are NodeState objects
    for nid, ns in engine.nodes.items():
        assert hasattr(ns, "copy")
        assert ns.base.shape[0] == 3
        assert ns.stress.shape[0] == 2
