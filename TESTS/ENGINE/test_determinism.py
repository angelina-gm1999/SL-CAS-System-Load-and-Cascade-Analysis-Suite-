from __future__ import annotations


def test_engine_determinism(ontology_bundle, run_config):
    """
    Determinism test (structural, not bitwise).

    Verifies that:
    - Identical configs produce trajectories of identical shape
    - Node presence and status evolution are consistent
    - We do NOT require exact floating-point equality
    """
    import numpy as np
    from slcascore.api_core.assemble import build_engine

    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)

    e1 = build_engine(ontology_bundle, run_config, rng1)
    e2 = build_engine(ontology_bundle, run_config, rng2)

    t1 = e1.run_once(steps=3)
    t2 = e2.run_once(steps=3)

    # Same trajectory length
    assert len(t1) == len(t2)

    # Same nodes present
    assert set(t1[0].keys()) == set(t2[0].keys())

    # Same node_status evolution (qualitative determinism)
    for k in t1[0].keys():
        s1 = [snap[k].node_status for snap in t1]
        s2 = [snap[k].node_status for snap in t2]
        assert s1 == s2
