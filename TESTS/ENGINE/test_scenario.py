from __future__ import annotations


def test_simple_time_scenario(ontology_bundle, run_config, rng):
    """
    Minimal time-evolution scenario test.

    Verifies that:
    - The engine responds to a time-local perturbation
    - SI evolves over time (not flat)
    """
    from slcascore.api_core.assemble import build_engine

    engine = build_engine(ontology_bundle, run_config, rng)

    # Run initial segment
    traj1 = engine.run_once(steps=3)

    # Inject a step shock AFTER some evolution
    engine.nodes["A"].base[:] += 1.0

    # Continue simulation
    traj2 = engine.run_once(steps=3)

    traj = traj1 + traj2

    si_vals = [snap["A"].SI for snap in traj]

    assert max(si_vals) != min(si_vals)
